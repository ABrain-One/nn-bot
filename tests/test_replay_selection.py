import argparse
import json
import sys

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
