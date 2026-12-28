import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from ab.bot.replay_selection import compare_selectors


@pytest.mark.parametrize("field, value", [
    ("consumer_p99_ms", None), ("host_p99_ms", float("nan")), ("consumer_p99_ms", -1),
])
def test_missing_timings_prevent_ranking(field, value):
    row = {
        "variant": "cpu", "threads": 4, "round": 1, "condition": "tracking",
        "frames": 240, "missing": 1, "host_p99_ms": 3.2, "consumer_p99_ms": 4,
    }
    with pytest.raises(ValueError, match="Report delivery separately"):
        compare_selectors([{**row, field: value}], [1], [2])
    with pytest.raises(ValueError, match="No receipts"):
        compare_selectors([{**row, "missing": 240, "consumer_p99_ms": 0}], [1], [2])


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


@pytest.fixture
def replay_cli(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from ab.bot import replay_benchmark as benchmark

    video = tmp_path / "source.avi"
    model = tmp_path / "model.onnx"
    manifest = tmp_path / "model.preprocess.json"
    for path in (video, model, manifest):
        path.touch()
    output = tmp_path / "results"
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
    argv = ["replay_benchmark", "--video", str(video), "--model", str(model), "--output", str(output)]
    return benchmark, output, argv


def test_replay_campaign_schedules_six_holdout_rounds(replay_cli, monkeypatch):
    benchmark, output, argv = replay_cli
    monkeypatch.setattr(sys, "argv", [*argv, "--holdout-rounds", "6"])
    trials = []

    def replay(root, video, model, manifest, round_number, condition, provider, threads, **options):
        trials.append([round_number, condition, provider])
        misses = round_number if provider == "cpu" else 0
        return {
            "variant": options["variant"], "threads": threads, "round": round_number, "condition": condition,
            "frames": 240, "missing": misses, "late": 0, "duplicates": 0, "deadline_misses": misses,
            "host_p99_ms": 1 if provider == "cpu" else 2, "consumer_p99_ms": 3, "consumer_max_ms": 4,
        }

    monkeypatch.setattr(benchmark, "run_replay", replay)

    assert benchmark.main() == 0
    forward = [["idle", "cpu"], ["idle", "cuda"], ["tracking", "cpu"], ["tracking", "cuda"]]
    assert trials == [
        [round_number, *trial]
        for round_number in range(1, 10)
        for trial in (forward if round_number % 2 else reversed(forward))
    ]
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["schedule"] == trials
    comparison = json.loads((output / "comparison.json").read_text())
    assert protocol["calibration_rounds"] == comparison["calibration_rounds"] == [1, 2, 3]
    assert protocol["holdout_rounds"] == comparison["holdout_rounds"] == [4, 5, 6, 7, 8, 9]
    assert comparison["lowest_host_p99"]["holdout"]["misses"] == 78
    assert comparison["fewest_deadline_misses"]["holdout"]["misses"] == 0
    assert all(row["runs"] == 6 for row in comparison["all_candidates_on_holdout"])


def test_paired_replay_runs_both_tf32_settings_under_both_workloads(replay_cli, monkeypatch):
    benchmark, output, argv = replay_cli
    monkeypatch.setattr(sys, "argv", [*argv, "--compare-cuda-tf32"])
    trials = []

    def replay(root, video, model, manifest, round_number, condition, provider, threads, **options):
        assert provider == "cuda"
        trials.append((condition, options["cuda_tf32"]))
        return {
            "condition": condition, "onnxruntime_cuda_tf32": options["cuda_tf32"],
            "frames": 240, "deadline_misses": 6, "host_p99_ms": 2.4, "consumer_p99_ms": 3.2,
            "directory": f"round-{round_number}-{condition}-{options['variant']}",
        }

    monkeypatch.setattr(benchmark, "run_replay", replay)
    benchmark.main()
    assert trials == [("idle", True), ("idle", False), ("tracking", False), ("tracking", True)]
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["configurations"] == {
        "cuda-tf32-on": {"provider": "cuda", "cuda_tf32": True},
        "cuda-tf32-off": {"provider": "cuda", "cuda_tf32": False},
    }
    comparison = json.loads((output / "comparison.json").read_text())
    assert [(row["condition"], row["onnxruntime_cuda_tf32"]) for row in comparison["trials"]] == trials
    assert all(row["deadline_miss_rate"] == 6 / 240 for row in comparison["trials"])


def test_replay_applies_tf32_only_to_cuda_trials(replay_cli, monkeypatch):
    benchmark, output, argv = replay_cli
    monkeypatch.setattr(sys, "argv", [*argv, "--pilot", "--cuda-tf32", "off"])
    trials = []

    def replay(root, video, model, manifest, round_number, condition, provider, threads, **options):
        trials.append((condition, provider, options["cuda_tf32"]))

    monkeypatch.setattr(benchmark, "run_replay", replay)
    benchmark.main()
    assert trials == [
        ("idle", "cpu", None), ("idle", "cuda", False),
        ("tracking", "cpu", None), ("tracking", "cuda", False),
    ]
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["holdout_rounds"] == protocol["calibration_rounds"] == []
    assert protocol["configurations"]["cuda"]["cuda_tf32"] is False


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


def test_replay_keeps_delivery_counts_and_continues_after_failed_trials(replay_cli, monkeypatch):
    from ab.bot.frame_trace import write_observation

    benchmark, output, argv = replay_cli
    monkeypatch.setattr(sys, "argv", [*argv, "--compare-cuda-tf32"])
    attempted = []

    def replay(root, video, model, manifest, round_number, condition, provider, threads, **options):
        variant = options["variant"]
        attempted.append((condition, variant))
        run = root / f"round-{round_number}-{condition}-{variant}"
        run.mkdir()
        if len(attempted) == 1:
            source_keys = [
                ("camera", index * 33_333_333) for index in range(1, benchmark.REPLAY_FRAMES + 1)
            ]
            with (run / "source.jsonl").open("w") as stream:
                for index, key in enumerate(source_keys, start=1):
                    write_observation(stream, key, frame_number=index)
            first = benchmark.FIRST_SCORED_FRAME - 1
            scored_keys = source_keys[first:first + 2]
            with (
                (run / "inference.jsonl").open("w") as inference,
                (run / "subscriber.jsonl").open("w") as subscriber,
            ):
                for key, latency in zip(scored_keys, (1_000_000, 40_000_000), strict=True):
                    write_observation(inference, key, stage="arrival")
                    write_observation(inference, key, stage="publish")
                    write_observation(subscriber, key, received_ns=key[1] + latency)
            return benchmark.score_run(run, round_number, condition, provider, threads, variant=variant)
        if len(attempted) == 2:
            raise RuntimeError("Camera did not start")
        benchmark.write_json(run / "result.json", {"directory": run.name})
        return {"directory": run.name}

    monkeypatch.setattr(benchmark, "run_replay", replay)
    assert benchmark.main() == 1
    assert len(attempted) == 4
    failures = json.loads((output / "failures.json").read_text())["failed_trials"]
    assert len(failures) == 2
    traced, startup = failures
    assert traced["variant"] == "cuda-tf32-on"
    assert "expected one timing report" in traced["error"]
    assert traced["delivery"] == {
        "source_frames": 240, "received_frames": 2, "missing_frames": 238,
        "late_received_frames": 1, "deadline_missed_frames": 239,
    }
    assert (output / traced["directory"] / "replay-to-subscriber.json").is_file()
    assert startup["error"] == "Camera did not start"
    assert startup["delivery"] is None
    assert (output / "round-1-tracking-cuda-tf32-on" / "result.json").is_file()
    assert not (output / "comparison.json").exists()
