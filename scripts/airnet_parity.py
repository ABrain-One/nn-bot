"""Compare AirNet outputs against its PyTorch checkpoint on fixed images."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import onnxruntime as ort

from ab.bot.dataset_pipeline import infer_shapes
from ab.bot.inference import InferenceEngine, model_preprocessing, prepare_onnx_providers
from ab.bot.replay_benchmark import fingerprint, inference_environments
from ab.bot.runtime import ONNX_PROVIDER_BY_MODE, preprocess_image


PROVIDERS = ("cpu", "openvino", "cuda", "tensorrt")
ATOL = 1e-4
RTOL = 1e-3
IMAGES_PER_CLASS = 10
VIDEO_INDICES = tuple(range(0, 480, 20))
THREADS = 4


def fixed_images(cifar, video):
    groups = {"cifar10": [], "video": []}
    targets = np.asarray(cifar.targets)
    for label in sorted(set(cifar.targets)):
        indices = np.flatnonzero(targets == label)[:IMAGES_PER_CLASS]
        groups["cifar10"].extend((int(index), cifar.data[index]) for index in indices)

    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(VIDEO_INDICES[-1] + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode frame {index} of {video}")
            if index in VIDEO_INDICES:
                groups["video"].append((index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    return groups


def run_backend(mode, model_path, input_path, output_path):
    engine = InferenceEngine(
        Path(model_path), onnx_execution_mode=mode, providers=prepare_onnx_providers(mode),
        onnx_num_threads=THREADS,
    )
    tensors = np.load(input_path)
    outputs = np.concatenate([engine.run_tensor(tensor)[0][0] for tensor in tensors])
    np.savez(
        output_path, outputs=outputs, provider=engine.session.get_providers()[0],
        version=ort.__version__,
    )


def compare_outputs(outputs, reference):
    if outputs.shape != reference.shape or not np.isfinite(outputs).all():
        raise ValueError("Backend returned non-finite logits or an unexpected output shape")
    difference = np.abs(outputs - reference)
    within_tolerance = np.isclose(outputs, reference, rtol=RTOL, atol=ATOL).all(axis=1)
    top1_match = outputs.argmax(axis=1) == reference.argmax(axis=1)
    return {
        "images": len(reference),
        "images_within_tolerance": int(within_tolerance.sum()),
        "top1_matches": int(top1_match.sum()),
        "max_abs_logit_error": float(difference.max()),
    }


def main():
    import torch
    import torchvision
    from ab.nn.nn import AirNet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--cifar-root", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider-python", nargs=2, action="append", default=[])
    args = parser.parse_args()
    environments = inference_environments(parser, PROVIDERS, args.provider_python)
    manifest, manifest_path = model_preprocessing(args.model)
    if manifest_path is None:
        parser.error("The AirNet ONNX model needs its preprocessing manifest")
    metadata_path = args.checkpoint_dir / "all_models.json"
    checkpoint_path = args.checkpoint_dir / "AirNet.pth"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))["AirNet"]
    params = metadata["prm"]
    input_shape, class_count = infer_shapes(metadata["dataset"], params["transform"])
    device = torch.device("cpu")
    torch.set_num_threads(THREADS)
    reference_model = AirNet.Net(input_shape, class_count, params, device).eval()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    reference_model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)

    cifar = torchvision.datasets.CIFAR10(str(args.cifar_root), train=False, download=False)
    groups = fixed_images(cifar, args.video)
    tensors = np.stack([
        preprocess_image(image, input_shape, 1 / 255, None, None, operations=manifest["operations"])
        for samples in groups.values() for _, image in samples
    ])
    with torch.inference_mode():
        reference = np.concatenate([reference_model(torch.from_numpy(tensor)).numpy() for tensor in tensors])
    if not np.isfinite(reference).all():
        raise ValueError("PyTorch reference contains non-finite logits")

    args.output.mkdir(parents=True)
    input_path = args.output / "inputs.npy"
    np.save(input_path, tensors)
    np.save(args.output / "pytorch.npy", reference)
    report = {
        "protocol": {
            "atol": ATOL, "rtol": RTOL, "threads": THREADS, "batch_size": 1,
            "sample_indices_zero_based": {name: [index for index, _ in rows] for name, rows in groups.items()},
            "pytorch_version": torch.__version__, "torchvision_version": torchvision.__version__,
            "opencv_version": cv2.__version__, "numpy_version": np.__version__,
        },
        "inputs": {
            name: {"file": path.name, "sha256": fingerprint(path)["sha256"]}
            for name, path in {
                "model": args.model, "preprocessing": manifest_path, "checkpoint": checkpoint_path,
                "checkpoint_metadata": metadata_path, "architecture": Path(AirNet.__file__),
                "cifar10": args.cifar_root / "cifar-10-batches-py" / "test_batch",
                "video": args.video, "input_tensors": input_path, "script": Path(__file__),
            }.items()
        },
        "backends": {},
    }
    for mode, environment in environments.items():
        output_path = args.output / f"{mode}.npz"
        subprocess.run([
            environment["python"], "-m", "scripts.airnet_parity", "--worker",
            mode, str(args.model), str(input_path), str(output_path),
        ], check=True)
        with np.load(output_path) as outputs:
            provider = str(outputs["provider"])
            if provider != ONNX_PROVIDER_BY_MODE[mode]:
                raise ValueError(f"{mode} activated {provider}")
            logits = outputs["outputs"]
            if logits.shape != reference.shape:
                raise ValueError(f"{mode} returned {logits.shape}; expected {reference.shape}")
            offset = 0
            metrics = {}
            for name, samples in groups.items():
                span = slice(offset, offset + len(samples))
                metrics[name] = compare_outputs(logits[span], reference[span])
                offset += len(samples)
            passed = all(
                row["images"] == row["images_within_tolerance"] == row["top1_matches"]
                for row in metrics.values()
            )
            report["backends"][mode] = {
                "provider": provider, "onnxruntime_version": str(outputs["version"]),
                "passed": passed, "groups": metrics,
            }
            print(f"{mode}: {'pass' if passed else 'fail'}", flush=True)

    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(not all(item["passed"] for item in report["backends"].values()))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run_backend(*sys.argv[2:])
    else:
        raise SystemExit(main())
