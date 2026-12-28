import csv
import json

import pytest

pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

from ab.bot import replay_benchmark as benchmark
from ab.bot.frame_trace import write_observation
from scripts.archive_replay import archive_crossover, archive_replay, main
from scripts.reproduce_replays import STATS, main as reproduce
from scripts.run_crossover import PAIRS, PROVIDERS, parity_inputs


def _monitor(path):
    with path.open("x") as stream:
        for second in (0, 5, 10, 15):
            sample = {
                "utc": f"1970-01-01T00:00:{second:02d}+00:00", "gpu": ["test"],
                "compute_processes": [{"campaign_process": True}] if second else [],
            }
            print(json.dumps(sample), file=stream)


def _raw_replay(root, *, pilot=False, second_latency_ns=40_000_000, pair=None):
    root.mkdir()
    providers = list(PROVIDERS) if pair else ["cpu", "openvino"]
    rounds = [1] if pilot else [1, 2, 3, 4]
    settings = {}
    if pair:
        rounds.extend([5, 6])
        settings = {key: {"sha256": value} for key, value in parity_inputs(*pair).items()}
        settings.update(nvidia_tf32_override="0", warmup_inferences=30, affinity=[0, 1, 2, 3], ros_domain_id="130")
        settings.update(platform="test", gpu_driver="test", opencv_version="test", onnxruntime_version="test",
                        code={}, inference_environments={})
    configs, schedule = benchmark.replay_plan(providers, None, rounds, compare_cuda_tf32=False)
    benchmark.write_json(root / "protocol.json", {
        **settings,
        "providers": providers, "configurations": configs, "schedule": schedule,
        "rate_hz": 30, "deadline_ms": 33, "onnx_threads": 4,
        "total_source_frames": 480, "scored_source_frames": [121, 360],
        "calibration_rounds": [] if pilot else [1, 2, 3], "holdout_rounds": rounds[3:],
    })
    keys = [("camera", i * 33_333_333) for i in range(1, 481)]
    records = []
    for number, condition, provider in schedule:
        run = root / f"round-{number}-{condition}-{provider}"
        (run / "model").mkdir(parents=True)
        with (run / "source.jsonl").open("w") as stream:
            for frame, key in enumerate(keys, start=1):
                lateness = 2_000_000 if frame == 1 else 500_000
                write_observation(stream, key, frame_number=frame, scheduled_lateness_ns=lateness)
        with (
            (run / "inference.jsonl").open("w") as inference,
            (run / "subscriber.jsonl").open("w") as subscriber,
        ):
            for key, latency in zip(keys[120:122], (1_000_000, second_latency_ns), strict=True):
                write_observation(inference, key, stage="arrival")
                write_observation(inference, key, stage="publish")
                write_observation(subscriber, key, received_ns=key[1] + latency)
        if condition == "tracking":
            with (run / "load.jsonl").open("w") as load:
                for key in keys[120:240]:
                    write_observation(load, key, work_ns=200_000)
        benchmark.write_json(run / "model" / "robot_report.json", {
            "run_complete": True,
            "onnxruntime_active_providers": [benchmark.ONNX_PROVIDER_BY_MODE[provider]],
            "onnxruntime_execution_mode": provider, "onnxruntime_inference_time_scope": "session_run_only",
            "clock_inconsistency_frames": 0, "failed_frames": 0, "measurement_quality_errors": ["drops"],
            "onnxruntime_latency_ns": {"samples": [10_000, 20_000, 30_000]},
            "frame_observations": [{"source_ros_ns": keys[i][1]} for i in (120, 121, 360)],
        })
        record = benchmark.score_run(run, number, condition, provider, 4, first_scored_frame=121)
        benchmark.write_json(run / "result.json", record)
        records.append(record)
    if not pilot:
        benchmark.write_json(root / "comparison.json", benchmark.compare(records, holdout_rounds=rounds[3:]))
    return root


def test_archive_recomputes_complete_replay_and_keeps_warnings(tmp_path):
    replay = _raw_replay(tmp_path / "replay")
    monitor = tmp_path / "gpu-state.jsonl"
    _monitor(monitor)
    output = tmp_path / "archive"
    before = {p: p.stat().st_mtime_ns for p in replay.rglob("*")}
    assert archive_replay(replay, output) == (16, 4)
    assert {p: p.stat().st_mtime_ns for p in replay.rglob("*")} == before
    for path in (replay / "protocol.json", replay / "comparison.json", monitor):
        assert path.read_bytes() == (output / path.name).read_bytes()
    with (output / "trials.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    assert rows[0]["missing_before_inference"] == "238"
    assert rows[0]["deadline_misses"] == "239"
    assert json.loads(rows[0]["node_quality_errors"]) == ["drops"]
    assert rows[0]["replay_max_scheduling_lateness_ms"] == "2.0"
    assert rows[0]["scored_max_scheduling_lateness_ms"] == "0.5"
    assert rows[0]["tracking_fraction"] == ""
    assert rows[2]["tracking_fraction"] == "0.5"
    analysis = output / "analysis"
    assert json.loads((analysis / "paired-effects.json").read_text())["holdout_rounds"] == [4]
    assert (analysis / "delivery-curve.csv").is_file()
    with pytest.raises(ValueError, match="new archive"):
        archive_replay(replay, output)


def test_unmonitored_pilot_has_no_selection_analysis(tmp_path, capsys):
    replay = _raw_replay(tmp_path / "replay", pilot=True)
    output = tmp_path / "archive"
    main([str(replay), "--output", str(output)])
    assert "no GPU monitor log supplied" in capsys.readouterr().out
    assert {p.name for p in output.iterdir()} == {"protocol.json", "trials.csv"}


@pytest.mark.parametrize("line", [
    "", '{"error":"monitor failed"}', '{"gpu":["sample"]}',
    '{"gpu":["sample"],"compute_processes":[{"campaign_process":null}]}',
    '{"gpu":["sample"],"compute_processes":[{"campaign_process":false}]}',
    '{"utc":"1970-01-01T00:00:00+00:00","gpu":["sample"],"compute_processes":[]}',
])
def test_archive_rejects_bad_monitor_data(tmp_path, line):
    replay = _raw_replay(tmp_path / "replay", pilot=True)
    (tmp_path / "gpu-state.jsonl").write_text(line)
    output = tmp_path / "archive"
    with pytest.raises(ValueError, match="GPU"):
        archive_replay(replay, output)
    assert not output.exists()


@pytest.mark.parametrize("path, error", [
    ("failures.json", "failed trials"),
    ("round-1-idle-cpu/result.json", "recomputed score"),
    ("round-1-idle-cpu/replay-to-subscriber.json", "delivery summary"),
    ("comparison.json", "comparison differs"),
])
def test_archive_rejects_incomplete_or_inconsistent_results(tmp_path, path, error):
    replay = _raw_replay(tmp_path / "replay", pilot=path != "comparison.json")
    (replay / path).write_text("{}")
    output = tmp_path / "archive"
    with pytest.raises(ValueError, match=error):
        archive_replay(replay, output)
    assert (replay / path).read_text() == "{}"
    assert not output.exists()


def test_archive_rechecks_calibration_traces_before_selection(tmp_path):
    replay = _raw_replay(tmp_path / "replay")
    subscriber = replay / "round-1-idle-cpu" / "subscriber.jsonl"
    subscriber.write_text(subscriber.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="delivery summary differs"):
        archive_replay(replay, tmp_path / "archive")


def test_archive_rejects_missing_trial_even_if_removed_from_schedule(tmp_path):
    replay = _raw_replay(tmp_path / "replay", pilot=True)
    trial = replay / "round-1-idle-cpu"
    trial.rename(tmp_path / "omitted")
    with pytest.raises(ValueError, match="trial directories"):
        archive_replay(replay, tmp_path / "archive")
    protocol = json.loads((replay / "protocol.json").read_text())
    protocol["schedule"].pop(0)
    benchmark.write_json(replay / "protocol.json", protocol)
    with pytest.raises(ValueError, match="native replay schedule"):
        archive_replay(replay, tmp_path / "archive")


def test_offline_rebuild_checks_integrity_and_reproduces_high_loss(tmp_path, capsys):
    replay = _raw_replay(tmp_path / "replay", second_latency_ns=2_000_000)
    _monitor(tmp_path / "gpu-state.jsonl")
    archive = tmp_path / "study"
    archive_replay(replay, archive, include_traces=True)
    output = tmp_path / "rebuilt"
    reproduce([str(archive), "--output", str(output)])
    with (output / "summary.csv").open() as stream:
        summary, = csv.DictReader(stream)
    assert summary["held_out_trials"] == summary["both_p99_within_deadline"] == "4"
    assert summary["of_these_below_99_percent_on_time"] == "4"
    assert summary["min_tracking_fraction"] == "0.5"
    assert (output / "study/trials.csv").read_bytes() == (archive / "trials.csv").read_bytes()

    failed = tmp_path / "failed"
    (archive / "trials.csv").write_text("edited")
    with pytest.raises(SystemExit):
        reproduce([str(archive), "--output", str(failed)])
    assert "regenerated trials.csv differs" in capsys.readouterr().err
    assert not failed.exists()
    (archive / "traces.zip").write_bytes(b"damaged")
    with pytest.raises(SystemExit):
        reproduce([str(archive), "--output", str(failed)])
    assert "checksum mismatch" in capsys.readouterr().err
    assert not failed.exists()


def test_bundled_studies_reproduce_the_held_out_summary(tmp_path):
    output = tmp_path / "rebuilt"
    reproduce(["--output", str(output)])
    assert (output / "summary.csv").read_bytes() == (STATS / "held-out-replay/summary.csv").read_bytes()


def test_crossover_requires_all_four_matched_campaigns_and_reports_signed_changes(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    order = [f"{model.lower()}-{clip}" for model, clip in PAIRS]
    manifest = {"domain": 130, "pair_order": order, "completed": [], "pilot": False}
    benchmark.write_json(session / "session.json", manifest)
    output = tmp_path / "archive"
    with pytest.raises(ValueError, match="complete four-pair"):
        archive_crossover(session, output)
    for pair, name in zip(PAIRS, order, strict=True):
        trial = session / name
        trial.mkdir()
        _monitor(trial / "gpu-state.jsonl")
        latency_ns = 1_000_000 if name == "bagnet-street" else 40_000_000
        _raw_replay(trial / "replay", pair=pair, second_latency_ns=latency_ns)
        manifest["completed"].append(name)
    benchmark.write_json(session / "session.json", manifest)
    main([str(session), "--output", str(output), "--crossover"])
    with (output / "contrasts.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    for row in rows:
        expected = -100 * 3 / 720 if row["to_pair"] == "bagnet-street" else 0
        assert float(row["change_pp"]) == pytest.approx(expected)

    protocol = session / order[0] / "replay/protocol.json"
    data = json.loads(protocol.read_bytes())
    data["nvidia_tf32_override"] = None
    benchmark.write_json(protocol, data)
    with pytest.raises(ValueError, match="settings differ"):
        archive_crossover(session, tmp_path / "mixed-precision")
    assert not (tmp_path / "mixed-precision").exists()
