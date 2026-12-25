import csv
import json

import pytest

from ab.bot.replay_analysis import analyze_campaign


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
