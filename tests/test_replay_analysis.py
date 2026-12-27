import csv
import json
import shutil
import sys

import pytest

from ab.bot.replay_analysis import analyze_campaign, compare_independent_sessions, main


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    protocol = {
        "calibration_rounds": [1], "holdout_rounds": [2], "onnx_threads": 4,
        "deadline_ms": 33, "total_source_frames": 4, "scored_source_frames": [2, 4],
    }
    (root / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    trials = []
    for round_number, variant, host_p99, missing, late in (
        (1, "fast", 1, 1, 0), (1, "steady", 2, 0, 0),
        (2, "fast", 3, 1, 1), (2, "steady", 1, 0, 0),
    ):
        trial = {
            "round": round_number, "condition": "tracking", "variant": variant,
            "threads": 4, "host_p99_ms": host_p99, "consumer_p99_ms": 10,
            "frames": 3, "received": 3 - missing, "missing": missing, "late": late,
            "deadline_misses": missing + late,
        }
        directory = root / f"round-{round_number}-tracking-{variant}"
        directory.mkdir()
        (directory / "result.json").write_text(json.dumps(trial), encoding="utf-8")
        trials.append(trial)

    def write_jsonl(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    for variant, receipts in (
        ("fast", [(1, 1), (2, 34), (2, 33), (3, 40)]),
        ("steady", [(2, 2), (3, 3), (4, 4)]),
    ):
        directory = root / f"round-2-tracking-{variant}"
        write_jsonl(directory / "source.jsonl", [
            {"frame_number": index, "frame_key": ["camera", index * 100_000_000]}
            for index in range(1, 5)
        ])
        write_jsonl(directory / "subscriber.jsonl", [
            {"frame_key": ["camera", index * 100_000_000],
             "received_ns": index * 100_000_000 + latency_ms * 1_000_000}
            for index, latency_ms in receipts
        ])
    return root, trials


def test_raw_campaign_curve_keeps_missing_frames_and_uses_holdout_only(campaign, tmp_path):
    root, _ = campaign
    output = tmp_path / "analysis"
    analyze_campaign(root, output)
    with (output / "delivery-curve.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fast = [row for row in rows if row["variant"] == "fast"]
    assert [
        (int(row["threshold_ns"]), int(row["delivered_frames"]), int(row["source_frames"]))
        for row in fast
    ] == [(0, 0, 3), (33_000_000, 1, 3), (40_000_000, 2, 3)]
    assert rows[-1]["delivered_frames"] == rows[-1]["source_frames"] == "3"

    report = json.loads((output / "paired-effects.json").read_text(encoding="utf-8"))
    assert report["inference_choice"]["variant"] == "fast"
    assert report["deadline_choice"]["variant"] == "steady"
    assert report["by_condition"]["tracking"]["pooled_deadline_miss_difference_pp"] == pytest.approx(200 / 3)
    interval = report["by_condition"]["tracking"]["pooled_deadline_miss_difference_ci_pp"]
    assert interval["status"] == "independence_not_declared"
    assert "lower" not in interval and "upper" not in interval


def test_campaign_uses_only_declared_holdout_blocks_for_pooled_interval(campaign, tmp_path):
    root, _ = campaign
    protocol = json.loads((root / "protocol.json").read_text())
    protocol["independent_holdout_blocks"] = [[2]]
    (root / "protocol.json").write_text(json.dumps(protocol))
    output = tmp_path / "analysis"
    analyze_campaign(root, output)
    report = json.loads((output / "paired-effects.json").read_text())
    assert report["independent_holdout_blocks"] == [[2]]
    interval = report["by_condition"]["tracking"]["pooled_deadline_miss_difference_ci_pp"]
    assert interval["status"] == "uninformative"
    assert interval["independent_blocks"] == 1


@pytest.fixture
def sessions(campaign, tmp_path):
    root, trials = campaign
    protocol = json.loads((root / "protocol.json").read_text())
    protocol.update({
        "model": {"sha256": "model"}, "preprocessing_manifest": {"sha256": "manifest"},
        "video": {"sha256": "recording"}, "rate_hz": 30, "warmup_inferences": 0, "affinity": [0],
        "schedule": [[r["round"], r["condition"], r["variant"]] for r in trials],
    })
    (root / "protocol.json").write_text(json.dumps(protocol))
    other = shutil.copytree(root, tmp_path / "second")
    return root, other


def test_session_cli_recalibrates_and_retains_agreement_sessions(sessions, tmp_path, monkeypatch):
    first, second = sessions
    # In the second session both rules choose steady. Its zero difference
    # contributes the same number of frames as the first session's 2/3.
    path = second / "round-1-tracking-steady" / "result.json"
    trial = json.loads(path.read_text())
    trial["host_p99_ms"] = 0.5
    path.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="duplicate holdout observations"):
        compare_independent_sessions(sessions)
    held_out = second / "round-2-tracking-steady" / "result.json"
    trial = json.loads(held_out.read_text())
    trial["host_p99_ms"] = 0.75
    held_out.write_text(json.dumps(trial))
    output = tmp_path / "repeated"
    monkeypatch.setattr(sys, "argv", [
        "replay_analysis", str(first), "--independent-session", str(second), "--output", str(output),
    ])
    main()
    report = json.loads((output / "session-effects.json").read_text())
    assert [s["same_configuration"] for s in report["sessions"]] == [False, True]
    tracking = report["by_condition"]["tracking"]
    assert tracking["pooled_deadline_miss_difference_pp"] == pytest.approx(100 / 3)
    assert tracking["pooled_deadline_miss_difference_ci_pp"]["independent_blocks"] == 2
    assert tracking["pooled_deadline_miss_difference_ci_pp"]["status"] == "uninformative"


def test_session_analysis_rejects_reuse_and_incompatible_precision(sessions):
    first, second = sessions
    with pytest.raises(ValueError, match="duplicate calibration observations"):
        compare_independent_sessions(sessions)
    protocol = json.loads((second / "protocol.json").read_text())
    protocol["nvidia_tf32_override"] = "0"
    (second / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="incompatible session settings: nvidia_tf32_override"):
        compare_independent_sessions([first, second])


@pytest.mark.parametrize("change", ["model", "video", "preprocessing_manifest", "schedule", "code"])
def test_session_analysis_rejects_changed_design(sessions, change):
    _, second = sessions
    path = second / "protocol.json"
    protocol = json.loads(path.read_text())
    if change == "schedule":
        protocol[change].reverse()
    elif change == "code":
        protocol[change] = {"runtime.py": {"sha256": "new-version"}}
    else:
        protocol[change]["sha256"] = "different"
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match=f"incompatible session settings: {change}"):
        compare_independent_sessions(sessions)


def test_session_analysis_rejects_unscored_or_inconsistent_trials(sessions):
    first, _ = sessions
    trial = first / "round-1-tracking-fast" / "result.json"
    row = json.loads(trial.read_text())
    row["missing"] += 1
    trial.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="trial counts"):
        compare_independent_sessions(sessions)
    trial.unlink()
    with pytest.raises(ValueError, match="complete replay session"):
        compare_independent_sessions(sessions)


def test_analysis_checks_the_actual_provider_and_precision_in_archived_trials(campaign, tmp_path):
    root, trials = campaign
    protocol = json.loads((root / "protocol.json").read_text())
    protocol["schedule"] = [[r["round"], r["condition"], r["variant"]] for r in trials]
    protocol["configurations"] = {
        "fast": {"provider": "cuda", "cuda_tf32": False},
        "steady": {"provider": "cpu", "cuda_tf32": None},
    }
    (root / "protocol.json").write_text(json.dumps(protocol))
    for row in trials:
        cuda = row["variant"] == "fast"
        row["onnxruntime_provider"] = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        row["onnxruntime_cuda_tf32"] = False if cuda else None

    def write_archive():
        with (root / "trials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
            writer.writeheader()
            writer.writerows(trials)

    write_archive()
    analyze_campaign(root, tmp_path / "correct")
    trials[0]["onnxruntime_cuda_tf32"] = True
    write_archive()
    with pytest.raises(ValueError, match="CUDA TF32"):
        analyze_campaign(root, tmp_path / "bad-precision")
    trials[0]["onnxruntime_provider"] = "CPUExecutionProvider"
    write_archive()
    with pytest.raises(ValueError, match="unexpected provider"):
        analyze_campaign(root, tmp_path / "bad-provider")


def test_archive_only_supports_legacy_tables_and_rejects_mismatched_traces(campaign, tmp_path):
    root, trials = campaign
    fields = [field for field in trials[0] if field != "threads"]
    with (root / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    output = tmp_path / "paired-only"
    analyze_campaign(root, output)
    assert sorted(path.name for path in output.iterdir()) == ["paired-effects.json"]
    report = json.loads((output / "paired-effects.json").read_text(encoding="utf-8"))
    assert report["inference_choice"]["threads"] == 4
    with pytest.raises(ValueError, match="already exists"):
        analyze_campaign(root, output)

    subscriber = root / "round-2-tracking-fast" / "subscriber.jsonl"
    subscriber.write_text("", encoding="utf-8")
    bad_output = tmp_path / "mismatched"
    with pytest.raises(ValueError, match="trace counts differ"):
        analyze_campaign(root, bad_output, traces=root)
    assert not bad_output.exists()
