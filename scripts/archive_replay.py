"""Verify and archive one raw replay_benchmark campaign or pilot without rerunning inference."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ab.bot import replay_benchmark as benchmark
from ab.bot.frame_trace import read_observations
from ab.bot.replay_analysis import analyze_campaign
from scripts.replay_traces import pack_traces
from scripts.run_crossover import PAIRS, PROVIDERS, parity_inputs


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_plan(replay, protocol):
    if (replay / "failures.json").exists():
        raise ValueError(f"{replay}: campaign contains failed trials")
    first, last = protocol["scored_source_frames"]
    if (
        protocol["rate_hz"] != benchmark.CAMERA_RATE
        or protocol["deadline_ms"] != benchmark.DEADLINE_MS
        or protocol["total_source_frames"] != benchmark.REPLAY_FRAMES
        or not 1 <= first <= last <= benchmark.REPLAY_FRAMES
        or last - first + 1 != benchmark.SCORED_FRAME_COUNT
    ):
        raise ValueError("Protocol differs from the native replay scoring settings")
    calibration, holdout = protocol["calibration_rounds"], protocol["holdout_rounds"]
    providers = protocol["providers"]
    precision_pilot = providers == ["cuda"]
    if not precision_pilot and (
        len(set(providers)) < 2 or not set(providers).issubset(benchmark.ONNX_PROVIDER_BY_MODE)
    ):
        raise ValueError("Expected at least two native providers")
    if calibration or holdout:
        start = benchmark.CALIBRATION[-1] + 1
        if (
            precision_pilot or tuple(calibration) != benchmark.CALIBRATION or not holdout
            or holdout != list(range(start, start + len(holdout)))
        ):
            raise ValueError("Expected the native calibration rounds and a nonempty consecutive holdout")
    configs, schedule = benchmark.replay_plan(
        providers, protocol["configurations"].get("cuda", {}).get("cuda_tf32"),
        calibration + holdout or [1], compare_cuda_tf32=precision_pilot,
    )
    if configs != protocol["configurations"] or [list(item) for item in schedule] != protocol["schedule"]:
        raise ValueError("Protocol does not match the native replay schedule")
    expected = {f"round-{number}-{condition}-{variant}" for number, condition, variant in schedule}
    if len(expected) != len(schedule) or expected != {p.name for p in replay.glob("round-*")}:
        raise ValueError(f"{replay}: trial directories differ from the schedule")


def _verify_trial(run, protocol, number, condition, variant):
    first = protocol["scored_source_frames"][0]
    config = protocol["configurations"][variant]
    # score_run writes a delivery summary. Isolate that write from the raw evidence.
    with TemporaryDirectory() as temp:
        scratch = Path(temp) / run.name
        scratch.mkdir()
        for path in run.glob("*.jsonl"):
            shutil.copyfile(path, scratch / path.name)
        for report in run.glob("*/robot_*.json"):
            if _read_json(report)["run_complete"] is not True:
                raise ValueError(f"{report}: incomplete timing report")
            model = scratch / report.parent.name
            model.mkdir(exist_ok=True)
            shutil.copyfile(report, model / report.name)
        record = benchmark.score_run(
            scratch, number, condition, config["provider"], protocol["onnx_threads"],
            first_scored_frame=first, cuda_tf32=config["cuda_tf32"], variant=variant,
        )
        summary = "replay-to-subscriber.json"
        if _read_json(scratch / summary) != _read_json(run / summary):
            raise ValueError(f"{run}: delivery summary differs from traces")
    if record != _read_json(run / "result.json"):
        raise ValueError(f"{run}: result differs from recomputed score")
    return record, trial_row(run, record, protocol)


def trial_row(run, record, protocol):
    """Flatten a result with its publisher timing and scored tracker coverage for trials.csv."""
    first, last = protocol["scored_source_frames"]
    row = record.copy()
    row.update(row.pop("stages"))
    row["node_quality_errors"] = json.dumps(row["node_quality_errors"])
    source = list(read_observations(run / "source.jsonl"))
    stamps = [s["frame_key"][1] for s in source]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError(f"{run}: source stamps must increase")
    if row["condition"] == "tracking":
        tracked = [tuple(s["frame_key"]) for s in read_observations(run / "load.jsonl")]
        if len(set(tracked)) != len(tracked):
            raise ValueError(f"{run}: duplicate tracker observations")
    lateness = [s["scheduled_lateness_ns"] for s in source]
    row["replay_max_scheduling_lateness_ms"] = max(lateness) / 1e6
    row["scored_max_scheduling_lateness_ms"] = max(lateness[first - 1:last]) / 1e6
    row["tracking_fraction"] = row["tracking_frames"] / row["frames"] if row["condition"] == "tracking" else None
    return row


def _check_monitor(path, replay, rows):
    count = 0
    times = []
    for count, sample in enumerate(read_observations(path), start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"{path}: invalid GPU sample {count}")
        gpu = sample.get("gpu")
        processes = sample.get("compute_processes")
        if "error" in sample or not isinstance(gpu, list) or not gpu or not isinstance(processes, list):
            raise ValueError(f"{path}: invalid GPU sample {count}")
        if any(not isinstance(p, dict) or p.get("campaign_process") is not True for p in processes):
            raise ValueError(f"{path}: outside or unidentified GPU process at sample {count}")
        try:
            stamp = datetime.fromisoformat(sample["utc"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: invalid GPU sample time at sample {count}") from error
        if stamp.tzinfo is None:
            raise ValueError(f"{path}: GPU sample lacks a time zone")
        times.append(stamp.timestamp())
    if not count:
        raise ValueError(f"{path}: empty GPU monitor log")
    # The monitor polls every five seconds. Reject gaps longer than two periods.
    first = next(read_observations(replay / rows[0]["directory"] / "source.jsonl"))
    last = list(read_observations(replay / rows[-1]["directory"] / "source.jsonl"))[-1]
    if (
        times[0] > first["frame_key"][1] / 1e9 or times[-1] < last["frame_key"][1] / 1e9 - 10
        or any(not 0 <= b - a <= 10 for a, b in zip(times, times[1:]))
    ):
        raise ValueError(f"{path}: GPU samples do not cover the replay")
    return count


def archive_replay(replay, output, *, plot=False, include_traces=False):
    """Create a new archive only after validating every trial and the optional GPU log."""
    replay, output = replay.resolve(), output.resolve()
    if output.exists() or replay in output.parents:
        raise ValueError("Choose a new archive directory outside the raw campaign")
    protocol = _read_json(replay / "protocol.json")
    _validate_plan(replay, protocol)
    monitor = replay.parent / "gpu-state.jsonl"
    records, rows = [], []
    for number, condition, variant in protocol["schedule"]:
        run = replay / f"round-{number}-{condition}-{variant}"
        record, row = _verify_trial(run, protocol, number, condition, variant)
        records.append(record)
        rows.append(row)

    holdout = protocol["holdout_rounds"]
    comparison = None
    if holdout:
        comparison = benchmark.compare(records, holdout_rounds=holdout)
    elif protocol["providers"] == ["cuda"]:
        comparison = benchmark.compare_cuda_tf32(records)
    if comparison is not None and comparison != _read_json(replay / "comparison.json"):
        raise ValueError(f"{replay}: comparison differs from recomputed scores")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "archive"
        staged.mkdir()
        shutil.copyfile(replay / "protocol.json", staged / "protocol.json")
        if comparison is not None:
            benchmark.write_json(staged / "comparison.json", comparison)
        samples = None
        if monitor.exists():
            shutil.copyfile(monitor, staged / monitor.name)
            samples = _check_monitor(staged / monitor.name, replay, rows)
        with (staged / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        if holdout:
            analyze_campaign(staged, staged / "analysis", traces=replay, plot=plot)
        if include_traces:
            pack_traces(replay, staged)
        staged.rename(output)
    return len(rows), samples


def _contrasts(results):
    """Keep backend and workload fixed, varying only the clip or the model."""
    for left, right in (
        ("airnet-vtest", "airnet-street"), ("bagnet-vtest", "bagnet-street"),
        ("airnet-vtest", "bagnet-vtest"), ("airnet-street", "bagnet-street"),
    ):
        for condition in ("idle", "tracking"):
            for backend in PROVIDERS:
                a = results[left, condition, backend]
                b = results[right, condition, backend]
                if a["frames"] != 720 or b["frames"] != 720:
                    raise ValueError("Expected 720 held-out source frames per workload and backend")
                yield {
                    "condition": condition, "backend": backend, "from_pair": left, "to_pair": right,
                    "frames_per_pair": a["frames"], "from_misses": a["deadline_misses"],
                    "to_misses": b["deadline_misses"],
                    "change_pp": 100 * (b["deadline_misses"] - a["deadline_misses"]) / a["frames"],
                }


def archive_crossover(session, output, *, plot=False, include_traces=False):
    """Require one complete monitored four-pair session before reporting contrasts."""
    if output.exists() or session.resolve() in output.resolve().parents:
        raise ValueError("Choose a new archive directory outside the raw session")
    manifest = _read_json(session / "session.json")
    pairs = {f"{model.lower()}-{clip}": (model, clip) for model, clip in PAIRS}
    order = manifest["pair_order"]
    if manifest["pilot"] or order not in (list(pairs), list(reversed(pairs))) or order != manifest["completed"]:
        raise ValueError("Expected one complete four-pair crossover without pilots")
    results = {}
    settings = None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "session"
        staged.mkdir()
        shutil.copyfile(session / "session.json", staged / "session.json")
        for name in order:
            replay = session / name / "replay"
            protocol = _read_json(replay / "protocol.json")
            inputs = parity_inputs(*pairs[name])
            # Keep the platform and runtime environments fixed across all pairs.
            current = {key: protocol[key] for key in (
                "platform", "gpu_driver", "opencv_version", "onnxruntime_version", "code", "inference_environments",
            )}
            if settings is None:
                settings = current
            if (
                current != settings or any(protocol[key]["sha256"] != digest for key, digest in inputs.items())
                or protocol["nvidia_tf32_override"] != "0"
                or protocol["providers"] != list(PROVIDERS) or protocol["onnx_threads"] != 4
                or protocol["scored_source_frames"] != [121, 360] or protocol["holdout_rounds"] != [4, 5, 6]
                or protocol["affinity"] != [0, 1, 2, 3] or protocol["warmup_inferences"] != 30
                or protocol["ros_domain_id"] != str(manifest["domain"])
            ):
                raise ValueError(f"{name}: settings differ from crossover protocol")
            _, samples = archive_replay(replay, staged / name, plot=plot, include_traces=include_traces)
            if not samples:
                raise ValueError(f"{name}: missing GPU monitor log")
            for row in _read_json(staged / name / "comparison.json")["all_candidates_on_holdout"]:
                results[name, row["condition"], row["variant"]] = row
        rows = list(_contrasts(results))
        with (staged / "contrasts.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        staged.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Raw directory with protocol.json and round-* trials")
    parser.add_argument("--output", type=Path, required=True, help="New archive directory")
    parser.add_argument("--plot", action="store_true", help="Render the delivery curve for campaigns with a holdout")
    parser.add_argument("--include-traces", action="store_true", help="Include the inputs needed for offline rescoring")
    parser.add_argument("--crossover", action="store_true", help="Archive the full run_crossover session directory")
    args = parser.parse_args(argv)
    try:
        if args.crossover:
            archive_crossover(args.replay, args.output, plot=args.plot, include_traces=args.include_traces)
            print(f"Archived four verified campaigns and their contrasts in {args.output}")
            return
        trials, samples = archive_replay(args.replay, args.output, plot=args.plot, include_traces=args.include_traces)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    monitor = f"{samples} GPU samples" if samples is not None else "no GPU monitor log supplied"
    print(f"Archived {trials} verified trials in {args.output} ({monitor})")


if __name__ == "__main__":
    main()
