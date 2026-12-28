import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def parity():
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from scripts import airnet_parity

    return airnet_parity


def test_fixed_samples_keep_cifar_class_order_and_clip_alignment(parity, monkeypatch):
    targets = list(range(10)) * 11
    cifar = SimpleNamespace(targets=targets, data=list(range(len(targets))))
    clip_markers = {"vtest.avi": 1, "street.avi": 2}

    class Capture:
        def __init__(self, path):
            self.marker = clip_markers[path]
            self.indices = iter(range(480))

        def read(self):
            index = next(self.indices)
            return True, np.array([[[self.marker, index // 256, index % 256]]], dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(parity.cv2, "VideoCapture", Capture)
    groups = parity.fixed_images(cifar, {"vtest": "vtest.avi", "street": "street.avi"})

    assert list(groups) == ["cifar10", "vtest", "street"]
    assert groups["cifar10"] == [(index, index) for label in range(10) for index in range(label, 100, 10)]
    for group, marker in (("vtest", 1), ("street", 2)):
        assert [(index, rgb[0, 0].tolist()) for index, rgb in groups[group]] == [
            (index, [index % 256, index // 256, marker]) for index in range(0, 480, 20)
        ]


@pytest.mark.parametrize("architecture, clips, groups, providers", [
    ("AirNet", ["vtest.avi"], ["video"], ("cpu", "openvino", "cuda", "tensorrt")),
    ("BagNet", ["vtest.avi", "street.avi"], ["video_vtest", "video_street"], ("cpu", "openvino", "tensorrt")),
])
def test_parity_cli_dispatch_and_numerical_pass_gate(parity, monkeypatch, tmp_path, architecture, clips, groups, providers):
    output = tmp_path / "parity"
    model = tmp_path / f"{architecture}.onnx"
    argv = ["--model", str(model), "--checkpoint-dir", str(tmp_path), "--cifar-root", str(tmp_path),
            "--output", str(output)]
    for clip in clips:
        argv.extend(("--video", clip))
    if architecture == "BagNet":
        argv.extend(("--architecture", "BagNet"))

    sample_indices = {"cifar10": [0, 1], **dict.fromkeys(groups, [0, 20])}
    reference = np.tile([2.0, 1.0], (2 * len(sample_indices), 1))

    def environments(_parser, selected, _overrides):
        assert selected == providers
        return {mode: {"python": "python"} for mode in selected}

    def prepare(args, _manifest, _manifest_path, _input_path, videos):
        assert args.architecture == architecture
        assert list(videos) == groups
        assert [path.name for path in videos.values()] == clips
        args.output.mkdir()
        return reference, {"protocol": {"sample_indices_zero_based": sample_indices}, "backends": {}}

    def worker(command, *, check):
        assert check
        mode, _, _, output_path = command[-4:]
        logits = reference.copy()
        if architecture == "BagNet" and mode == "tensorrt":
            logits[-1, 1] += 0.01
        np.savez(output_path, outputs=logits, provider=parity.ONNX_PROVIDER_BY_MODE[mode], version="1.23.2")

    monkeypatch.setattr(parity, "inference_environments", environments)
    monkeypatch.setattr(parity, "model_preprocessing", lambda _: ({}, model.with_suffix(".preprocess.json")))
    monkeypatch.setattr(parity, "prepare_reference", prepare)
    monkeypatch.setattr(parity.subprocess, "run", worker)

    assert parity.main(argv) == (1 if architecture == "BagNet" else 0)
    backends = json.loads((output / "report.json").read_text())["backends"]
    assert tuple(backends) == providers
    if architecture == "BagNet":
        assert not backends["tensorrt"]["passed"]
        street = backends["tensorrt"]["groups"]["video_street"]
        assert street["images"] == street["top1_matches"] == 2
        assert street["images_within_tolerance"] == 1


def test_parity_rejects_an_unexpected_provider(parity, tmp_path):
    reference = np.array([[2.0, 1.0]])
    output = tmp_path / "openvino.npz"
    np.savez(output, outputs=reference, provider="CPUExecutionProvider", version="1.23.2")

    with pytest.raises(ValueError, match="openvino activated CPUExecutionProvider"):
        parity.compare_backend("openvino", output, reference, {"cifar10": [0]})


@pytest.mark.parametrize("architecture, filename, scores, tensorrt_column", [
    ("BagNet", "report.json", "logits.csv", "tensorrt_default"),
    ("BagNet", "tf32-disabled.json", "logits.csv", "tensorrt_tf32_disabled"),
    ("AirNet", "tf32-disabled.json", "tf32-disabled-logits.csv", "tensorrt"),
])
def test_archived_logits_reproduce_each_group(parity, architecture, filename, scores, tensorrt_column):
    archive = Path(__file__).resolve().parents[1] / "stats" / architecture / "backend-parity"
    report = json.loads((archive / filename).read_text())
    with (archive / scores).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    samples = report["protocol"]["sample_indices_zero_based"]
    assert [(r["group"], int(r["sample_index"]), int(r["class_index"])) for r in rows] == [
        (name, sample, label) for name, indices in samples.items() for sample in indices for label in range(10)
    ]
    for mode, backend in report["backends"].items():
        column = tensorrt_column if mode == "tensorrt" else mode
        passed = True
        for name in samples:
            group = [r for r in rows if r["group"] == name]
            reference = np.array([r["pytorch"] for r in group], dtype=np.float32).reshape(-1, 10)
            outputs = np.array([r[column] for r in group], dtype=np.float32).reshape(-1, 10)
            metrics = parity.compare_outputs(outputs, reference)
            assert metrics == backend["groups"][name]
            passed &= metrics["images"] == metrics["images_within_tolerance"] == metrics["top1_matches"]
        assert passed == backend["passed"]
