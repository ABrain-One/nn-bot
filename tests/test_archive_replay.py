import csv
import json

import pytest

pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

from ab.bot.replay_benchmark import compare, replay_plan, score_run, write_json
from ab.bot.runtime import ONNX_PROVIDER_BY_MODE
from scripts.archive_replay import archive_crossover, archive_replay, main
from scripts.reproduce_replays import STATS, main as reproduce
from scripts.run_crossover import PAIRS, PROVIDERS, parity_inputs


def _csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _jsonl(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def _protocol(pilot, pair):
    providers = list(PROVIDERS) if pair else ["cpu", "openvino"]
    rounds = [1] if pilot else [1, 2, 3, 4]
    if pair:
        rounds.extend([5, 6])
    configs, schedule = replay_plan(providers, None, rounds, compare_cuda_tf32=False)
    protocol = dict(
        providers=providers, configurations=configs, schedule=schedule,
        rate_hz=30, deadline_ms=33, onnx_threads=4, total_source_frames=480,
        scored_source_frames=[121, 360], calibration_rounds=[] if pilot else [1, 2, 3], holdout_rounds=rounds[3:],
    )
    if pair:
        protocol.update(
            nvidia_tf32_override="0", warmup_inferences=30, affinity=[0, 1, 2, 3], ros_domain_id="130",
            platform="test", gpu_driver="test", opencv_version="test", onnxruntime_version="test",
            code={}, inference_environments={},
        )
        protocol.update({key: {"sha256": value} for key, value in parity_inputs(*pair).items()})
    return protocol


def _campaign(folder, *, pilot=False, pair=None, second_latency_ns=40_000_000):
    """Only frames 121 and 122 arrive. The tracker sees half the scoring window."""
    root = folder / "replay"
    root.mkdir(parents=True)
    protocol = _protocol(pilot, pair)
    write_json(root / "protocol.json", protocol)
    keys = [("camera", i * 33_333_333) for i in range(1, 481)]
    received = keys[120:122]
    source = _jsonl(
        dict(frame_key=key, frame_number=i, scheduled_lateness_ns=2_000_000 if i == 1 else 500_000)
        for i, key in enumerate(keys, 1)
    )
    inference = _jsonl(dict(frame_key=k, stage=stage) for k in received for stage in ("arrival", "publish"))
    subscriber = _jsonl(
        dict(frame_key=k, received_ns=k[1] + ns) for k, ns in zip(received, (1_000_000, second_latency_ns))
    )
    load = _jsonl(dict(frame_key=k, work_ns=200_000) for k in keys[120:240])
    records = []
    for number, condition, provider in protocol["schedule"]:
        run = root / f"round-{number}-{condition}-{provider}"
        (run / "model").mkdir(parents=True)
        (run / "source.jsonl").write_text(source)
        (run / "inference.jsonl").write_text(inference)
        (run / "subscriber.jsonl").write_text(subscriber)
        if condition == "tracking":
            (run / "load.jsonl").write_text(load)
        write_json(run / "model/robot_report.json", {
            "run_complete": True, "onnxruntime_active_providers": [ONNX_PROVIDER_BY_MODE[provider]],
            "onnxruntime_execution_mode": provider, "onnxruntime_inference_time_scope": "session_run_only",
            "clock_inconsistency_frames": 0, "failed_frames": 0, "measurement_quality_errors": ["drops"],
            "onnxruntime_latency_ns": {"samples": [10_000, 20_000, 30_000]},
            "frame_observations": [{"source_ros_ns": keys[i][1]} for i in (120, 121, 360)],
        })
        record = score_run(run, number, condition, provider, 4, first_scored_frame=121)
        write_json(run / "result.json", record)
        records.append(record)
    if not pilot:
        write_json(root / "comparison.json", compare(records, holdout_rounds=protocol["holdout_rounds"]))
        samples = _jsonl(
            {"utc": f"1970-01-01T00:00:{s:02d}+00:00", "gpu": ["test"],
             "compute_processes": [{"campaign_process": True}] if s else []}
            for s in (0, 5, 10, 15)
        )
        (folder / "gpu-state.jsonl").write_text(samples)
    return root


def test_archive_recomputes_complete_replay_and_keeps_warnings(tmp_path):
    replay, output = _campaign(tmp_path), tmp_path / "archive"
    before = {p: p.stat().st_mtime_ns for p in replay.rglob("*")}
    assert archive_replay(replay, output) == (16, 4)
    assert {p: p.stat().st_mtime_ns for p in replay.rglob("*")} == before
    for path in (replay / "protocol.json", replay / "comparison.json", tmp_path / "gpu-state.jsonl"):
        assert path.read_bytes() == (output / path.name).read_bytes()

    rows = _csv(output / "trials.csv")
    assert len(rows) == 16
    assert rows[0]["missing_before_inference"] == "238"
    assert rows[0]["deadline_misses"] == "239"
    assert json.loads(rows[0]["node_quality_errors"]) == ["drops"]
    assert rows[0]["replay_max_scheduling_lateness_ms"] == "2.0"
    assert rows[0]["scored_max_scheduling_lateness_ms"] == "0.5"
    assert rows[0]["tracking_fraction"] == ""
    assert rows[2]["tracking_fraction"] == "0.5"
    assert json.loads((output / "analysis/paired-effects.json").read_bytes())["holdout_rounds"] == [4]
    assert (output / "analysis/delivery-curve.csv").is_file()
    with pytest.raises(ValueError, match="new archive"):
        archive_replay(replay, output)
    with pytest.raises(ValueError, match="outside"):
        archive_replay(replay, replay / "nested/archive")
    assert not (replay / "nested").exists()


def test_unmonitored_pilot_has_no_selection_analysis(tmp_path, capsys):
    replay, output = _campaign(tmp_path, pilot=True), tmp_path / "archive"
    main([str(replay), "--output", str(output)])
    assert "no GPU monitor log supplied" in capsys.readouterr().out
    assert {p.name for p in output.iterdir()} == {"protocol.json", "trials.csv"}


@pytest.mark.parametrize("path, content, error", [
    ("gpu-state.jsonl", "", "GPU"),
    ("gpu-state.jsonl", '{"error":"monitor failed"}', "GPU"),
    ("gpu-state.jsonl", '{"gpu":["sample"]}', "GPU"),
    ("gpu-state.jsonl", '{"gpu":["sample"],"compute_processes":[{"campaign_process":null}]}', "GPU"),
    ("gpu-state.jsonl", '{"gpu":["sample"],"compute_processes":[{"campaign_process":false}]}', "GPU"),
    ("gpu-state.jsonl", '{"utc":"1970-01-01T00:00:00+00:00","gpu":["sample"],"compute_processes":[]}', "GPU"),
    ("replay/failures.json", "{}", "failed trials"),
    ("replay/round-1-idle-cpu/model/robot_report.json", '{"run_complete":false}', "incomplete timing report"),
    ("replay/round-1-idle-cpu/result.json", "{}", "recomputed score"),
    ("replay/round-1-idle-cpu/replay-to-subscriber.json", "{}", "delivery summary"),
    ("replay/comparison.json", "{}", "comparison differs"),
    ("replay/round-1-idle-cpu/subscriber.jsonl", None, "delivery summary differs"),
])
def test_archive_rejects_invalid_evidence(tmp_path, path, content, error):
    replay = _campaign(tmp_path, pilot=not path.endswith(("comparison.json", "subscriber.jsonl")))
    file = tmp_path / path
    if content is None:  # Remove a receipt from the calibration data.
        content = file.read_text().splitlines()[0] + "\n"
    file.write_text(content)
    with pytest.raises(ValueError, match=error):
        archive_replay(replay, tmp_path / "archive")
    assert file.read_text() == content
    assert not (tmp_path / "archive").exists()


def test_archive_rejects_missing_trial_even_if_removed_from_schedule(tmp_path):
    replay, output = _campaign(tmp_path, pilot=True), tmp_path / "archive"
    (replay / "round-1-idle-cpu").rename(tmp_path / "omitted")
    with pytest.raises(ValueError, match="trial directories"):
        archive_replay(replay, output)
    protocol = json.loads((replay / "protocol.json").read_bytes())
    protocol["schedule"].pop(0)
    write_json(replay / "protocol.json", protocol)
    with pytest.raises(ValueError, match="native replay schedule"):
        archive_replay(replay, output)


def test_offline_rebuild_checks_integrity_and_reproduces_high_loss(tmp_path, capsys):
    archive, output = tmp_path / "study", tmp_path / "rebuilt"
    archive_replay(_campaign(tmp_path, second_latency_ns=2_000_000), archive, include_traces=True)
    reproduce([str(archive), "--output", str(output)])
    header, row, *_ = capsys.readouterr().out.splitlines()
    assert header == "Trials  Held out  GPU samples  Verified campaign"
    assert row.split() == ["16", "4", "4", "study"]
    summary, = _csv(output / "summary.csv")
    assert summary["held_out_trials"] == summary["both_p99_within_deadline"] == "4"
    assert summary["of_these_below_99_percent_on_time"] == "4"
    assert summary["min_tracking_fraction"] == "0.5"
    assert (output / "study/trials.csv").read_bytes() == (archive / "trials.csv").read_bytes()

    failed = tmp_path / "failed"
    for filename, error in [("trials.csv", "regenerated trials.csv differs"), ("traces.zip", "checksum mismatch")]:
        (archive / filename).write_bytes(b"edited")
        with pytest.raises(SystemExit):
            reproduce([str(archive), "--output", str(failed)])
        assert error in capsys.readouterr().err
        assert not failed.exists()


def test_bundled_studies_reproduce_the_held_out_summary(tmp_path):
    output = tmp_path / "rebuilt"
    reproduce(["--output", str(output)])
    assert (output / "summary.csv").read_bytes() == (STATS / "held-out-replay/summary.csv").read_bytes()


def test_crossover_requires_all_four_matched_campaigns_and_reports_signed_changes(tmp_path):
    session, output = tmp_path / "session", tmp_path / "archive"
    session.mkdir()
    order = [f"{model.lower()}-{clip}" for model, clip in PAIRS]
    manifest = {"domain": 130, "pair_order": order, "completed": [], "pilot": False}
    write_json(session / "session.json", manifest)
    with pytest.raises(ValueError, match="complete four-pair"):
        archive_crossover(session, output)

    for pair, name in zip(PAIRS, order, strict=True):
        latency = 1_000_000 if name == "bagnet-street" else 40_000_000
        _campaign(session / name, pair=pair, second_latency_ns=latency)
        manifest["completed"].append(name)
    write_json(session / "session.json", manifest)
    main([str(session), "--output", str(output), "--crossover"])
    rows = _csv(output / "contrasts.csv")
    assert len(rows) == 24
    for row in rows:
        expected = -100 * 3 / 720 if row["to_pair"] == "bagnet-street" else 0
        assert float(row["change_pp"]) == pytest.approx(expected)

    protocol = session / order[0] / "replay/protocol.json"
    write_json(protocol, {**json.loads(protocol.read_bytes()), "nvidia_tf32_override": None})
    with pytest.raises(ValueError, match="settings differ"):
        archive_crossover(session, tmp_path / "mixed-precision")
    assert not (tmp_path / "mixed-precision").exists()
