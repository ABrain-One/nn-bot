"""Compare AirNet or BagNet outputs against its PyTorch checkpoint on fixed images."""

import argparse
from importlib import import_module
import json
import os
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
ARCHITECTURE_PROVIDERS = {
    "AirNet": PROVIDERS,
    "BagNet": ("cpu", "openvino", "tensorrt"),
}
ATOL = 1e-4
RTOL = 1e-3
CIFAR10_CLASSES = 10
IMAGES_PER_CLASS = 10
VIDEO_INDICES = tuple(range(0, 480, 20))
THREADS = 4


def fixed_video_images(video):
    images = []
    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(VIDEO_INDICES[-1] + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode frame {index} of {video}")
            if index in VIDEO_INDICES:
                images.append((index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    return images


def fixed_images(cifar, videos):
    groups = {"cifar10": []}
    targets = np.asarray(cifar.targets)
    for label in range(CIFAR10_CLASSES):
        indices = np.flatnonzero(targets == label)[:IMAGES_PER_CLASS]
        if len(indices) != IMAGES_PER_CLASS:
            raise ValueError(f"CIFAR-10 class {label} has fewer than {IMAGES_PER_CLASS} test images")
        groups["cifar10"].extend((int(index), cifar.data[index]) for index in indices)
    groups.update({name: fixed_video_images(video) for name, video in videos.items()})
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


def prepare_reference(args, manifest, manifest_path, input_path, videos):
    import torch
    import torchvision

    architecture = import_module(f"ab.nn.nn.{args.architecture}")
    metadata_path = args.checkpoint_dir / "all_models.json"
    checkpoint_path = args.checkpoint_dir / f"{args.architecture}.pth"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))[args.architecture]
    params = metadata["prm"]
    if metadata["dataset"] != "cifar-10":
        raise ValueError("Fixed-image parity requires a CIFAR-10 checkpoint")
    expected_manifest = {
        "model": args.architecture, "dataset": metadata["dataset"], "transform": params["transform"],
    }
    for field, expected in expected_manifest.items():
        if manifest.get(field) not in (None, expected):
            raise ValueError(f"Preprocessing manifest {field} does not match the checkpoint")
    input_shape, class_count = infer_shapes(metadata["dataset"], params["transform"])
    device = torch.device("cpu")
    torch.set_num_threads(THREADS)
    reference_model = architecture.Net(input_shape, class_count, params, device).eval()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    reference_model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)

    cifar = torchvision.datasets.CIFAR10(str(args.cifar_root), train=False, download=False)
    groups = fixed_images(cifar, videos)
    tensors = np.stack([
        preprocess_image(image, input_shape, 1 / 255, None, None, operations=manifest["operations"])
        for samples in groups.values() for _, image in samples
    ])
    with torch.inference_mode():
        reference = np.concatenate([reference_model(torch.from_numpy(tensor)).numpy() for tensor in tensors])
    if reference.shape != (len(tensors), *class_count) or not np.isfinite(reference).all():
        raise ValueError("PyTorch reference returned non-finite logits or an unexpected output shape")

    args.output.mkdir(parents=True)
    np.save(input_path, tensors)
    np.save(args.output / "pytorch.npy", reference)
    report = {
        "protocol": {
            "architecture": args.architecture,
            "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "atol": ATOL, "rtol": RTOL, "threads": THREADS, "batch_size": 1,
            "sample_indices_zero_based": {name: [index for index, _ in rows] for name, rows in groups.items()},
            "pytorch_version": torch.__version__, "torchvision_version": torchvision.__version__,
            "opencv_version": cv2.__version__, "numpy_version": np.__version__,
        },
        "inputs": {
            name: {"file": path.name, "sha256": fingerprint(path)["sha256"]}
            for name, path in {
                "model": args.model, "preprocessing": manifest_path, "checkpoint": checkpoint_path,
                "checkpoint_metadata": metadata_path, "architecture": Path(architecture.__file__),
                "cifar10": args.cifar_root / "cifar-10-batches-py" / "test_batch",
                **videos, "input_tensors": input_path, "script": Path(__file__),
            }.items()
        },
        "backends": {},
    }
    return reference, report


def compare_backend(mode, output_path, reference, sample_indices):
    with np.load(output_path) as outputs:
        provider = str(outputs["provider"])
        if provider != ONNX_PROVIDER_BY_MODE[mode]:
            raise ValueError(f"{mode} activated {provider}")
        version = str(outputs["version"])
        logits = outputs["outputs"]
    if logits.shape != reference.shape:
        raise ValueError(f"{mode} returned {logits.shape}; expected {reference.shape}")

    start = 0
    metrics = {}
    for group, indices in sample_indices.items():
        end = start + len(indices)
        metrics[group] = compare_outputs(logits[start:end], reference[start:end])
        start = end
    passed = all(
        row["images"] == row["images_within_tolerance"] == row["top1_matches"]
        for row in metrics.values()
    )
    return {"provider": provider, "onnxruntime_version": version, "passed": passed, "groups": metrics}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    if argv and argv[0] == "--worker":
        parser.prog += " --worker"
        parser.add_argument("provider", choices=PROVIDERS)
        parser.add_argument("model", type=Path)
        parser.add_argument("inputs", type=Path)
        parser.add_argument("output", type=Path)
        args = parser.parse_args(argv[1:])
        run_backend(args.provider, args.model, args.inputs, args.output)
        return 0

    parser.add_argument("--architecture", choices=ARCHITECTURE_PROVIDERS, default="AirNet")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--cifar-root", type=Path, required=True)
    parser.add_argument("--video", type=Path, action="append", required=True, help="Replay clip (repeatable)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider-python", nargs=2, action="append", default=[])
    args = parser.parse_args(argv)
    videos = {"video": args.video[0]} if len(args.video) == 1 else {
        f"video_{path.stem}": path for path in args.video
    }
    if len(videos) != len(args.video):
        parser.error("--video clips must have distinct filename stems")
    environments = inference_environments(parser, ARCHITECTURE_PROVIDERS[args.architecture], args.provider_python)
    manifest, manifest_path = model_preprocessing(args.model)
    if manifest_path is None:
        parser.error(f"The {args.architecture} ONNX model needs its preprocessing manifest")

    input_path = args.output / "inputs.npy"
    reference, report = prepare_reference(args, manifest, manifest_path, input_path, videos)
    sample_indices = report["protocol"]["sample_indices_zero_based"]
    for mode, environment in environments.items():
        output_path = args.output / f"{mode}.npz"
        subprocess.run([
            environment["python"], "-m", "scripts.airnet_parity", "--worker",
            mode, str(args.model), str(input_path), str(output_path),
        ], check=True)
        result = compare_backend(mode, output_path, reference, sample_indices)
        report["backends"][mode] = result
        print(f"{mode}: {'pass' if result['passed'] else 'fail'}", flush=True)

    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(not all(item["passed"] for item in report["backends"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
