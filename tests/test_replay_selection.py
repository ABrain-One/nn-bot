import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from ab.bot.replay_selection import compare_selectors


def test_selection_uses_only_calibration_and_counts_missing_and_late_on_holdout():
    def run(variant, round_number, host_p99, missing, late):
        return {
            "variant": variant, "threads": 1, "round": round_number, "condition": "baseline",
            "frames": 100, "deadline_misses": missing + late, "missing": missing, "late": late,
            "host_p99_ms": host_p99, "consumer_p99_ms": host_p99 + 2,
        }

    runs = [
        run("fast", 1, 1, 3, 0), run("steady", 1, 5, 0, 0),
        run("fast", 2, 6, 0, 0), run("steady", 2, 2, 5, 1),
    ]
    report = compare_selectors(runs, [1], [2])
    assert report["lowest_host_p99"]["variant"] == "fast"
    assert report["fewest_deadline_misses"]["variant"] == "steady"
    assert report["fewest_deadline_misses"]["holdout"]["misses"] == 6
    with pytest.raises(ValueError, match="disjoint"):
        compare_selectors(runs, [1], [1, 2])
    with pytest.raises(ValueError, match="one replay"):
        compare_selectors(runs[:-1], [1], [2])


def test_replay_report_includes_the_backends_that_ran():
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from ab.bot.replay_benchmark import compare

    runs = [
        {
            "variant": provider, "threads": 1, "round": round_number, "condition": condition,
            "frames": 10, "missing": misses, "late": 0, "duplicates": 0,
            "deadline_misses": misses, "host_p99_ms": host_p99,
            "consumer_p99_ms": host_p99 + 1, "consumer_max_ms": host_p99 + 2,
        }
        for round_number in range(1, 7)
        for condition in ("idle", "tracking")
        for provider, misses, host_p99 in (
            ("cpu", 3, 5), ("openvino", 1, 4), ("cuda", 2, 2), ("tensorrt", 2, 1),
        )
    ]
    report = compare(runs)
    assert report["lowest_host_p99"]["variant"] == "tensorrt"
    assert report["fewest_deadline_misses"]["variant"] == "openvino"
    assert [
        (row["condition"], row["variant"], row["deadline_misses"])
        for row in report["all_candidates_on_holdout"]
    ] == [
        ("idle", "cpu", 9), ("idle", "cuda", 6), ("idle", "openvino", 3), ("idle", "tensorrt", 6),
        ("tracking", "cpu", 9), ("tracking", "cuda", 6),
        ("tracking", "openvino", 3), ("tracking", "tensorrt", 6),
    ]


def test_replay_probes_the_selected_virtual_environment(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from ab.bot import replay_benchmark

    python = tmp_path / "python"
    python.symlink_to(sys.executable)

    def probe(command, *, text, timeout):
        assert command[0] == str(python)
        return json.dumps(["1.23.0", ["OpenVINOExecutionProvider", "CPUExecutionProvider"]])

    monkeypatch.setattr(replay_benchmark.subprocess, "check_output", probe)
    environments = replay_benchmark.inference_environments(
        argparse.ArgumentParser(), ("cpu", "openvino"), [("openvino", str(python))],
    )
    assert environments["cpu"]["python"] == sys.executable
    assert environments["openvino"] == {"python": str(python), "onnxruntime_version": "1.23.0"}


@pytest.mark.parametrize("paired", [False, True])
def test_replay_records_cuda_tf32_configuration(tmp_path, monkeypatch, paired):
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from ab.bot import replay_benchmark as benchmark

    video = tmp_path / "source.avi"
    model = tmp_path / "model.onnx"
    manifest = tmp_path / "model.preprocess.json"
    for path in (video, model, manifest):
        path.touch()
    output = tmp_path / "results"
    precision_args = (
        ["--compare-cuda-tf32"] if paired
        else ["--pilot", "--providers", "cpu", "cuda", "--cuda-tf32", "off"]
    )
    monkeypatch.setattr(sys, "argv", [
        "replay_benchmark", "--video", str(video), "--model", str(model), "--output", str(output),
        *precision_args,
    ])
    monkeypatch.setenv("ROS_DOMAIN_ID", "70")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "ros-log"))
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    monkeypatch.setattr(benchmark, "model_preprocessing", lambda *_: ({}, manifest))
    monkeypatch.setattr(benchmark, "inference_environments", lambda _, providers, __: {
        provider: {"python": sys.executable} for provider in providers
    })
    monkeypatch.setattr(benchmark.subprocess, "check_output", lambda *_, **__: "commit\n")
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout="GPU\n"))
    monkeypatch.setattr(benchmark, "sleep", lambda _: None)

    trials = []

    def replay(root, video, model, manifest, round_number, condition, provider, threads, **options):
        trials.append((condition, provider, options["variant"], options["cuda_tf32"]))
        return {
            "condition": condition, "onnxruntime_cuda_tf32": options["cuda_tf32"],
            "frames": 240, "deadline_misses": 6, "host_p99_ms": 2.4, "consumer_p99_ms": 3.2,
            "directory": f"round-{round_number}-{condition}-{options['variant']}",
        }

    monkeypatch.setattr(benchmark, "run_replay", replay)
    benchmark.main()
    protocol = json.loads((output / "protocol.json").read_text())

    if paired:
        assert trials == [
            ("idle", "cuda", "cuda-tf32-on", True),
            ("idle", "cuda", "cuda-tf32-off", False),
            ("tracking", "cuda", "cuda-tf32-off", False),
            ("tracking", "cuda", "cuda-tf32-on", True),
        ]
        comparison = json.loads((output / "comparison.json").read_text())
        assert [(trial["onnxruntime_cuda_tf32"], trial["deadline_miss_rate"]) for trial in comparison["trials"]] == [
            (True, 6 / 240), (False, 6 / 240), (False, 6 / 240), (True, 6 / 240),
        ]
    else:
        assert trials == [
            ("idle", "cpu", "cpu", None), ("idle", "cuda", "cuda", False),
            ("tracking", "cpu", "cpu", None), ("tracking", "cuda", "cuda", False),
        ]
        assert not (output / "comparison.json").exists()
    assert protocol["holdout_rounds"] == protocol["calibration_rounds"] == []
    for condition, provider, variant, tf32 in trials:
        assert [1, condition, variant] in protocol["schedule"]
        assert protocol["configurations"][variant] == {"provider": provider, "cuda_tf32": tf32}


def test_replay_rejects_tf32_comparison_with_override(monkeypatch, capsys):
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from ab.bot import replay_benchmark as benchmark

    monkeypatch.setattr(sys, "argv", [
        "replay_benchmark", "--video", "clip.avi", "--model", "model.onnx", "--output", "results",
        "--compare-cuda-tf32",
    ])
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2
    assert "Unset NVIDIA_TF32_OVERRIDE=0" in capsys.readouterr().err


def test_replay_rejects_mismatched_cuda_tf32_report(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from ab.bot import replay_benchmark as benchmark

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "robot_report.json").write_text(json.dumps({
        "onnxruntime_execution_mode": "cuda",
        "onnxruntime_active_providers": ["CUDAExecutionProvider"],
        "onnxruntime_cuda_tf32": True,
    }))
    monkeypatch.setattr(benchmark, "read_observations", lambda path: (
        ({"frame_number": index} for index in range(1, benchmark.REPLAY_FRAMES + 1))
        if path.name == "source.jsonl" else ()
    ))
    monkeypatch.setattr(benchmark, "summarize_frames", lambda *_, **__: {
        "observed_source_rate_hz": benchmark.CAMERA_RATE,
    })
    with pytest.raises(ValueError, match="requested CUDA TF32 False, node reported True"):
        benchmark.score_run(tmp_path, 1, "idle", "cuda", threads=4, cuda_tf32=False)
