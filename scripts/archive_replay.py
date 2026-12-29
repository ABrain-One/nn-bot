"""Verify and archive one raw replay_benchmark campaign or pilot without rerunning inference."""

import argparse
from datetime import datetime
from itertools import pairwise, product
import json
from pathlib import Path
import shutil

from ab.bot import replay_benchmark as benchmark
from ab.bot.frame_trace import read_observations
from ab.bot.replay_analysis import analyze_campaign
from ab.bot.replay_io import read_json, staged_directory, write_csv, write_json
from scripts.replay_traces import pack_traces
from scripts.run_crossover import PAIRS, PROVIDERS, parity_inputs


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


def trial_row(run, record, protocol):
    """Flatten a result with its publisher timing and scored tracker coverage for trials.csv."""
    first, last = protocol["scored_source_frames"]
    row = record.copy()
    row.update(row.pop("stages"))
    row["node_quality_errors"] = json.dumps(row["node_quality_errors"])
    source = list(read_observations(run / "source.jsonl"))
    stamps = [s["frame_key"][1] for s in source]
    if any(b <= a for a, b in pairwise(stamps)):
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
    if not times:
        raise ValueError(f"{path}: empty GPU monitor log")
    # The monitor polls every five seconds. Reject gaps longer than two periods.
    first = next(read_observations(replay / rows[0]["directory"] / "source.jsonl"))
    last = list(read_observations(replay / rows[-1]["directory"] / "source.jsonl"))[-1]
    if (
        times[0] > first["frame_key"][1] / 1e9 or times[-1] < last["frame_key"][1] / 1e9 - 10
        or any(not 0 <= b - a <= 10 for a, b in pairwise(times))
    ):
        raise ValueError(f"{path}: GPU samples do not cover the replay")
    return len(times)


def archive_replay(replay, output, *, plot=False, include_traces=False):
    """Create a new archive only after validating every trial and the optional GPU log."""
    replay = replay.resolve()
    protocol = read_json(replay / "protocol.json")
    _validate_plan(replay, protocol)
    monitor = replay.parent / "gpu-state.jsonl"
    holdout = protocol["holdout_rounds"]
    with staged_directory(output, source=replay) as staged:
        records, rows = [], []
        for number, condition, variant in protocol["schedule"]:
            run = replay / f"round-{number}-{condition}-{variant}"
            record = benchmark.score_run(
                run, number, condition, threads=protocol["onnx_threads"], variant=variant,
                first_scored_frame=protocol["scored_source_frames"][0], verify_only=True,
                **protocol["configurations"][variant],
            )
            if record != read_json(run / "result.json"):
                raise ValueError(f"{run}: result differs from recomputed score")
            records.append(record)
            rows.append(trial_row(run, record, protocol))

        shutil.copyfile(replay / "protocol.json", staged / "protocol.json")
        if holdout or protocol["providers"] == ["cuda"]:
            comparison = (
                benchmark.compare(records, holdout_rounds=holdout) if holdout
                else benchmark.compare_cuda_tf32(records)
            )
            if comparison != read_json(replay / "comparison.json"):
                raise ValueError(f"{replay}: comparison differs from recomputed scores")
            write_json(staged / "comparison.json", comparison)
        samples = None
        if monitor.exists():
            shutil.copyfile(monitor, staged / monitor.name)
            samples = _check_monitor(staged / monitor.name, replay, rows)
        write_csv(staged / "trials.csv", rows)
        if holdout:
            analyze_campaign(staged, staged / "analysis", traces=replay, plot=plot)
        if include_traces:
            pack_traces(replay, staged)
    return len(rows), samples


def _contrasts(results):
    """Keep backend and workload fixed, varying only the clip or the model."""
    contrasts = (
        ("airnet-vtest", "airnet-street"), ("bagnet-vtest", "bagnet-street"),
        ("airnet-vtest", "bagnet-vtest"), ("airnet-street", "bagnet-street"),
    )
    for (left, right), condition, backend in product(contrasts, benchmark.CONDITIONS, PROVIDERS):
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
    manifest = read_json(session / "session.json")
    pairs = {f"{model.lower()}-{clip}": (model, clip) for model, clip in PAIRS}
    order = manifest["pair_order"]
    if manifest["pilot"] or order not in (list(pairs), list(reversed(pairs))) or order != manifest["completed"]:
        raise ValueError("Expected one complete four-pair crossover without pilots")
    fixed = {
        "nvidia_tf32_override": "0", "providers": list(PROVIDERS), "onnx_threads": 4,
        "scored_source_frames": [121, 360], "holdout_rounds": [4, 5, 6], "affinity": [0, 1, 2, 3],
        "warmup_inferences": 30, "ros_domain_id": str(manifest["domain"]),
    }
    environment = (
        "platform", "gpu_driver", "opencv_version", "onnxruntime_version", "code", "inference_environments",
    )
    results = {}
    with staged_directory(output, source=session) as staged:
        shutil.copyfile(session / "session.json", staged / "session.json")
        for name in order:
            replay = session / name / "replay"
            protocol = read_json(replay / "protocol.json")
            inputs = parity_inputs(*pairs[name])
            if name == order[0]:
                fixed.update({key: protocol[key] for key in environment})
            changed = [key for key, value in fixed.items() if protocol[key] != value]
            changed.extend(key for key, digest in inputs.items() if protocol[key]["sha256"] != digest)
            if changed:
                raise ValueError(f"{name}: settings differ from crossover protocol for {', '.join(changed)}")
            _, samples = archive_replay(replay, staged / name, plot=plot, include_traces=include_traces)
            if not samples:
                raise ValueError(f"{name}: missing GPU monitor log")
            for row in read_json(staged / name / "comparison.json")["all_candidates_on_holdout"]:
                results[name, row["condition"], row["variant"]] = row
        write_csv(staged / "contrasts.csv", list(_contrasts(results)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Raw directory with protocol.json and round-* trials")
    parser.add_argument("--output", type=Path, required=True, help="New archive directory")
    parser.add_argument("--plot", action="store_true", help="Plot held-out delivery curves")
    parser.add_argument("--include-traces", action="store_true", help="Include inputs for offline rescoring")
    parser.add_argument("--crossover", action="store_true", help="Archive an entire crossover session")
    args = parser.parse_args(argv)
    options = {"plot": args.plot, "include_traces": args.include_traces}
    try:
        if args.crossover:
            archive_crossover(args.replay, args.output, **options)
            print(f"Archived four verified campaigns and their contrasts in {args.output}")
            return
        trials, samples = archive_replay(args.replay, args.output, **options)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    monitor = f"{samples} GPU samples" if samples is not None else "no GPU monitor log supplied"
    print(f"Verified {trials} trials, {monitor}\nArchive saved to {args.output}")


if __name__ == "__main__":
    main()
