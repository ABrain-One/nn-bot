"""Replay one video and count which ROS 2 results reach the subscriber on time."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import sleep

import cv2
import onnxruntime as ort

from ab.bot.demo import ros_command, start_process, wait_for
from ab.bot.frame_trace import read_observations, summarize_frames
from ab.bot.inference import model_preprocessing
from ab.bot.replay_selection import compare_selectors
from ab.bot.runtime import ONNX_PROVIDER_BY_MODE, TENSORRT_STARTUP_TIMEOUT_SECONDS, timing_stats


CAMERA_TOPIC = "/nn_bot_delivery/camera"
RESULT_TOPIC = "/nn_bot_delivery/results"
CAMERA_RATE = 30.0
DEADLINE_MS = 33.0
WARMUP_INFERENCES = 30
REPORT_PADDING_FRAMES = 10
FIRST_SCORED_FRAME = 61
LAST_SCORED_FRAME = 300
SCORED_FRAME_COUNT = LAST_SCORED_FRAME - FIRST_SCORED_FRAME + 1
REPLAY_FRAMES = 480
CALIBRATION = (1, 2, 3)
HOLDOUT = (4, 5, 6)
CONDITIONS = ("idle", "tracking")
DEFAULT_PROVIDERS = ("cpu", "cuda")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def score_run(
    run, round_number, condition, provider, threads, replay_frames=REPLAY_FRAMES,
    *, first_scored_frame=FIRST_SCORED_FRAME, cuda_tf32=None, variant=None,
):
    source = list(read_observations(run / "source.jsonl"))
    if [row["frame_number"] for row in source] != list(range(1, replay_frames + 1)):
        raise ValueError(f"{run}: source log must contain all {replay_frames} frames in order")
    offset = first_scored_frame - 1
    window = source[offset:offset + SCORED_FRAME_COUNT]
    inference = list(read_observations(run / "inference.jsonl"))
    subscriber = list(read_observations(run / "subscriber.jsonl"))
    summary = summarize_frames(
        window, subscriber, round(DEADLINE_MS * 1_000_000), inference_rows=inference,
    )
    write_json(run / "replay-to-subscriber.json", summary)
    if not 0.99 * CAMERA_RATE <= summary["observed_source_rate_hz"] <= 1.01 * CAMERA_RATE:
        raise ValueError(f"{run}: expected a replay rate within 1% of {CAMERA_RATE} Hz")
    ros_reports = list(run.glob("*/robot_*.json"))
    if len(ros_reports) != 1:
        raise ValueError(f"{run}: expected one timing report after replay")
    ros_report, = ros_reports
    report = json.loads(ros_report.read_text(encoding="utf-8"))
    active = report["onnxruntime_active_providers"]
    expected = ONNX_PROVIDER_BY_MODE[provider]
    if report["onnxruntime_execution_mode"] != provider or active[:1] != [expected]:
        raise ValueError(f"{run}: unexpected runtime providers {active}")
    reported_tf32 = report.get("onnxruntime_cuda_tf32")
    if cuda_tf32 is not None and reported_tf32 is not cuda_tf32:
        raise ValueError(f"{run}: requested CUDA TF32 {cuda_tf32}, node reported {reported_tf32}")
    if report["onnxruntime_inference_time_scope"] != "session_run_only":
        raise ValueError(f"{run}: expected host timing around session.run()")
    if report["clock_inconsistency_frames"] or report["failed_frames"]:
        raise ValueError(f"{run}: inference error or inconsistent source and node clocks")

    keys = {tuple(row["frame_key"]) for row in window}
    window_stamps = {key[1] for key in keys}
    publish_stamps = {
        row["frame_key"][1] for row in inference
        if row["stage"] == "publish"
    }
    observed = report["frame_observations"]
    host_samples = report["onnxruntime_latency_ns"]["samples"]
    if len(host_samples) != len(observed) or not observed:
        raise ValueError(f"{run}: could not match host timings to measured frames")
    window_publications = window_stamps & publish_stamps
    if any(stamp < observed[0]["source_ros_ns"] for stamp in window_publications):
        raise ValueError(f"{run}: warm-up overlapped the scoring window")
    if observed[-1]["source_ros_ns"] <= max(window_stamps):
        raise ValueError(f"{run}: node saved its timing report during the scoring window")
    scored_samples = [
        ns for row, ns in zip(observed, host_samples, strict=True)
        if row["source_ros_ns"] in window_stamps
    ]
    if len(scored_samples) != len(window_publications):
        raise ValueError(f"{run}: scored publications and host timings do not match")
    receipts = Counter(tuple(row["frame_key"]) for row in subscriber)
    consumer = summary["camera_to_consumer_latency_ns"]
    if consumer is None:
        raise ValueError(f"{run}: no results reached the subscriber in the scoring window")
    load_rows = list(read_observations(run / "load.jsonl")) if condition == "tracking" else []
    load_samples = [row["work_ns"] for row in load_rows if tuple(row["frame_key"]) in keys]
    if condition == "tracking" and not load_samples:
        raise ValueError(f"{run}: tracking workload did not process any scored frames")

    return {
        "round": round_number,
        "condition": condition,
        "variant": variant or provider,
        "onnxruntime_provider": expected,
        "onnxruntime_cuda_tf32": reported_tf32,
        "threads": threads,
        "frames": summary["source_frames"],
        "received": summary["received_frames"],
        "missing": summary["missing_frames"],
        "late": summary["late_received_frames"],
        "duplicates": sum(max(0, receipts[key] - 1) for key in keys),
        "deadline_misses": summary["deadline_missed_frames"],
        "miss_streak": summary["max_consecutive_missed_frames"],
        "source_rate_hz": summary["observed_source_rate_hz"],
        "host_samples": len(scored_samples),
        "host_p99_ms": timing_stats(scored_samples)["p99"] / 1e6,
        "consumer_p99_ms": consumer["p99"] / 1e6,
        "consumer_max_ms": consumer["max"] / 1e6,
        "stages": summary["inference_stages"],
        "tracking_frames": len(load_samples),
        "tracking_median_work_ms": median(load_samples) / 1e6 if load_samples else None,
        "node_quality_errors": report["measurement_quality_errors"],
        "directory": run.name,
    }


def run_replay(
    root, video, model, manifest, round_number, condition, provider, threads,
    *, image_subscription_queue_depth=0, inference_python=None,
    first_scored_frame=FIRST_SCORED_FRAME, cuda_tf32=None, variant=None,
):
    run = root / f"round-{round_number}-{condition}-{variant or provider}"
    run.mkdir()
    precision_parameters = {}
    if cuda_tf32 is not None:
        precision_parameters["onnx_cuda_tf32"] = str(cuda_tf32).lower()
    commands = {
        "subscriber": [
            sys.executable, "-m", "ab.bot.frame_trace", "listen",
            RESULT_TOPIC, str(run / "subscriber.jsonl"),
        ],
        "inference": ros_command(
            "ab.bot.port", python=inference_python, model_path=model, preprocessing_manifest=manifest,
            dataset="cifar-10", results_dir=run, onnx_execution_mode=provider,
            onnx_num_threads=threads, input_topic=CAMERA_TOPIC, output_topic=RESULT_TOPIC,
            ready_topic="/nn_bot_delivery/ready", trace_output_frames="true",
            inference_trace_path=run / "inference.jsonl", camera_rate_hz=CAMERA_RATE,
            image_subscription_queue_depth=image_subscription_queue_depth,
            # Use elapsed time because dropped source frames reduce the callback count.
            startup_drop_frames=0, warmup_runs=WARMUP_INFERENCES, iterations=1,
            min_measurement_seconds=measurement_frames(first_scored_frame) / CAMERA_RATE,
            deadline_ms=DEADLINE_MS, exit_after_benchmark="false", **precision_parameters,
        ),
    }
    if condition == "tracking":
        commands["load"] = [
            sys.executable, "-m", "ab.bot.replay_worker", "load", "--topic",
            CAMERA_TOPIC, "--log", str(run / "load.jsonl"),
        ]
    commands["replay"] = [
        sys.executable, "-m", "ab.bot.replay_worker", "play", str(video),
        str(run / "source.jsonl"), "--topic", CAMERA_TOPIC,
        "--frames", str(REPLAY_FRAMES), "--rate", str(CAMERA_RATE),
        "--subscribers", "2" if condition == "tracking" else "1",
    ]
    write_json(run / "commands.json", commands)
    with ExitStack() as stack:
        processes = {}
        for role, command in commands.items():
            log = run / f"{role}.log"
            process = start_process(stack, command, log)
            processes[process] = log
            if role in ("inference", "load"):
                marker = "[NN_BOT_READY]" if role == "inference" else "READY"
                timeout = (
                    TENSORRT_STARTUP_TIMEOUT_SECONDS
                    if role == "inference" and provider == "tensorrt" else 45
                )
                wait_for(lambda: marker in log.read_text(), timeout, f"{role} readiness", processes)
            if role == "replay":
                processes.pop(process)
                if process.wait(timeout=REPLAY_FRAMES / CAMERA_RATE + 45):
                    raise RuntimeError(f"Replay failed. See {log}")
        for process, log in processes.items():
            if process.poll() is not None:
                raise RuntimeError(f"{log.stem} exited early. See {log}")
        sleep(0.5)

    record = score_run(
        run, round_number, condition, provider, threads, first_scored_frame=first_scored_frame,
        cuda_tf32=cuda_tf32, variant=variant,
    )
    write_json(run / "result.json", record)
    print(
        f"{run.name}: inference p99 {record['host_p99_ms']:.3f} ms, "
        f"{record['deadline_misses']}/{record['frames']} deadline misses",
        flush=True,
    )
    return record


def compare(runs, *, holdout_rounds=HOLDOUT):
    report = compare_selectors(runs, CALIBRATION, holdout_rounds)
    holdout = set(report["holdout_rounds"])
    held_out = [row for row in runs if row["round"] in holdout]
    matches = sorted({(row["condition"], row["variant"]) for row in held_out})
    report["all_candidates_on_holdout"] = []
    for condition, provider in matches:
        rows = [r for r in held_out if r["condition"] == condition and r["variant"] == provider]
        report["all_candidates_on_holdout"].append({
            "variant": provider,
            "condition": condition,
            "onnxruntime_cuda_tf32": rows[0].get("onnxruntime_cuda_tf32"),
            "runs": len(rows),
            "frames": sum(r["frames"] for r in rows),
            "missing": sum(r["missing"] for r in rows),
            "late": sum(r["late"] for r in rows),
            "duplicates": sum(r["duplicates"] for r in rows),
            "deadline_misses": sum(r["deadline_misses"] for r in rows),
            "median_host_p99_ms": median(r["host_p99_ms"] for r in rows),
            "median_consumer_p99_ms": median(r["consumer_p99_ms"] for r in rows),
            "max_consumer_ms": max(r["consumer_max_ms"] for r in rows),
        })
    return report


def compare_cuda_tf32(runs):
    results = []
    for run in runs:
        results.append({
            "condition": run["condition"],
            "onnxruntime_cuda_tf32": run["onnxruntime_cuda_tf32"],
            "frames": run["frames"],
            "deadline_misses": run["deadline_misses"],
            "deadline_miss_rate": run["deadline_misses"] / run["frames"],
            "host_p99_ms": run["host_p99_ms"],
            "consumer_p99_ms": run["consumer_p99_ms"],
            "directory": run["directory"],
        })
    return {"deadline_ms": DEADLINE_MS, "trials": results}


def describe_failed_trial(run, round_number, condition, variant, error):
    failure = {
        "round": round_number, "condition": condition, "variant": variant,
        "directory": run.name, "error": str(error), "delivery": None,
    }
    trace_path = run / "replay-to-subscriber.json"
    if trace_path.is_file():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        failure["delivery"] = {
            key: trace[key] for key in (
                "source_frames", "received_frames", "missing_frames", "late_received_frames",
                "deadline_missed_frames",
            )
        }
    return failure


def inference_environments(parser, providers, overrides):
    interpreters = dict.fromkeys(providers, sys.executable)
    configured = set()
    for provider, python in overrides:
        if provider not in interpreters or provider in configured:
            parser.error(f"--provider-python expects one interpreter per selected backend: {provider}")
        # A venv may use a symlink to system Python. Retain the venv path.
        interpreters[provider] = str(Path(python).expanduser().absolute())
        configured.add(provider)

    environments = {}
    for provider, python in interpreters.items():
        if provider in configured:
            try:
                version, available = json.loads(subprocess.check_output(
                    [python, "-c", "import json, onnxruntime as ort; "
                     "print(json.dumps([ort.__version__, ort.get_available_providers()]))"],
                    text=True, timeout=15,
                ))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                parser.error(f"Could not inspect ONNX Runtime for {provider} in {python}: {error}")
        else:
            version, available = ort.__version__, ort.get_available_providers()
        expected = ONNX_PROVIDER_BY_MODE[provider]
        if expected not in available:
            parser.error(f"{provider} requires {expected}. Available providers: {', '.join(available)}")
        environments[provider] = {"python": python, "onnxruntime_version": version}
    return environments


def measurement_frames(first_scored_frame):
    last_scored_frame = first_scored_frame + SCORED_FRAME_COUNT - 1
    # The measurement timer starts after warm-up, at frame 31 or later.
    return last_scored_frame - WARMUP_INFERENCES + REPORT_PADDING_FRAMES


def replay_plan(providers, cuda_tf32, rounds, *, compare_cuda_tf32):
    if compare_cuda_tf32:
        configurations = {
            "cuda-tf32-on": {"provider": "cuda", "cuda_tf32": True},
            "cuda-tf32-off": {"provider": "cuda", "cuda_tf32": False},
        }
        trials = (
            ("idle", "cuda-tf32-on"), ("idle", "cuda-tf32-off"),
            ("tracking", "cuda-tf32-off"), ("tracking", "cuda-tf32-on"),
        )
    else:
        configurations = {
            provider: {"provider": provider, "cuda_tf32": cuda_tf32 if provider == "cuda" else None}
            for provider in providers
        }
        trials = tuple((condition, provider) for condition in CONDITIONS for provider in providers)

    schedule = [
        (round_number, condition, variant)
        for round_number in rounds
        for condition, variant in (trials if round_number % 2 else reversed(trials))
    ]
    return configurations, schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--preprocessing-manifest", type=Path)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for the run reports and traces",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--first-scored-frame", type=int, default=FIRST_SCORED_FRAME,
        help="First source frame in the 240-frame scoring window (default: 61)",
    )
    parser.add_argument(
        "--pilot", action="store_true", help="Run one round without calibration or holdout analysis",
    )
    parser.add_argument(
        "--holdout-rounds", type=int, metavar="N",
        help=f"Number of holdout rounds after calibration (default: {len(HOLDOUT)})",
    )
    parser.add_argument(
        "--providers", nargs="+", choices=tuple(ONNX_PROVIDER_BY_MODE),
        help="Two or more strict backends to compare (default: cpu cuda)",
    )
    parser.add_argument(
        "--provider-python", nargs=2, action="append", default=[], metavar=("BACKEND", "PYTHON"),
        help="Run a backend's inference node with the Python executable from its virtual environment",
    )
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument(
        "--cuda-tf32", choices=("on", "off"),
        help="Set TF32 for all CUDA trials",
    )
    precision.add_argument(
        "--compare-cuda-tf32", action="store_true",
        help="Run one CUDA round with TF32 on and off, both at idle and under tracking load",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    single_round = args.pilot or args.compare_cuda_tf32
    holdout_rounds = () if single_round else HOLDOUT
    if args.holdout_rounds is not None:
        if args.holdout_rounds < 1:
            parser.error("--holdout-rounds must be positive")
        if single_round:
            parser.error("--holdout-rounds requires a full campaign without --pilot or --compare-cuda-tf32")
        first_holdout = CALIBRATION[-1] + 1
        holdout_rounds = tuple(range(first_holdout, first_holdout + args.holdout_rounds))
    last_scored_frame = args.first_scored_frame + SCORED_FRAME_COUNT - 1
    report_frames = measurement_frames(args.first_scored_frame)
    remaining_frames = REPLAY_FRAMES - args.first_scored_frame - REPORT_PADDING_FRAMES
    if args.first_scored_frame <= WARMUP_INFERENCES or report_frames > remaining_frames:
        parser.error("The scoring window must leave room for warm-up and post-window timing")
    providers = args.providers or DEFAULT_PROVIDERS
    if args.compare_cuda_tf32:
        if args.providers is not None and args.providers != ["cuda"]:
            parser.error("--compare-cuda-tf32 runs only the CUDA backend")
        providers = ("cuda",)
    elif len(providers) < 2 or len(set(providers)) != len(providers):
        parser.error("--providers requires at least two distinct backends without duplicates")
    if args.cuda_tf32 is not None and "cuda" not in providers:
        parser.error("--cuda-tf32 requires the CUDA backend")
    tf32_override = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if tf32_override == "0" and (args.cuda_tf32 == "on" or args.compare_cuda_tf32):
        parser.error("Unset NVIDIA_TF32_OVERRIDE=0 to run a trial with CUDA TF32 enabled")
    environments = inference_environments(parser, providers, args.provider_python)
    video, model, root = args.video.resolve(), args.model.resolve(), args.output.resolve()
    _, manifest = model_preprocessing(model, args.preprocessing_manifest)
    if manifest is None:
        parser.error("Supply the model's preprocessing manifest")
    manifest = manifest.resolve()
    root.mkdir(parents=True)
    os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")
    os.environ.setdefault("ROS_LOG_DIR", str(root / "ros-log"))
    ros_domain = os.environ.get("ROS_DOMAIN_ID")
    if ros_domain is None:
        parser.error("Set ROS_DOMAIN_ID to an unused local domain")
    rounds = (1,) if single_round else (*CALIBRATION, *holdout_rounds)
    requested_tf32 = {"on": True, "off": False}.get(args.cuda_tf32)
    configurations, schedule = replay_plan(
        providers, requested_tf32, rounds, compare_cuda_tf32=args.compare_cuda_tf32,
    )
    gpu = None
    if {"cuda", "tensorrt"}.intersection(providers):
        try:
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                text=True, capture_output=True, check=True, timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    write_json(root / "protocol.json", {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "command": sys.argv,
        "model": fingerprint(model), "preprocessing_manifest": fingerprint(manifest),
        "video": fingerprint(video),
        "code": {
            name: fingerprint(Path(__file__).with_name(name))
            for name in ("inference.py", "port.py", "replay_benchmark.py", "replay_worker.py", "runtime.py")
        },
        "platform": platform.platform(),
        "gpu_driver": gpu,
        "affinity": sorted(os.sched_getaffinity(0)),
        "ros_domain_id": ros_domain,
        "onnxruntime_version": ort.__version__,
        "opencv_version": cv2.__version__,
        "providers": providers,
        "configurations": configurations,
        "nvidia_tf32_override": tf32_override,
        "inference_environments": environments,
        "onnx_threads": args.threads,
        "rate_hz": CAMERA_RATE, "deadline_ms": DEADLINE_MS,
        "warmup_inferences": WARMUP_INFERENCES,
        "measurement_minimum_seconds": report_frames / CAMERA_RATE,
        "scored_source_frames": [args.first_scored_frame, last_scored_frame],
        "total_source_frames": REPLAY_FRAMES,
        "calibration_rounds": [] if single_round else CALIBRATION,
        "holdout_rounds": holdout_rounds,
        "schedule": schedule,
    })
    runs = []
    failures = []
    failure_report = root / "failures.json"
    for round_number, condition, variant in schedule:
        configuration = configurations[variant]
        provider = configuration["provider"]
        try:
            record = run_replay(
                root, video, model, manifest, round_number, condition, provider, args.threads,
                inference_python=environments[provider]["python"],
                first_scored_frame=args.first_scored_frame, cuda_tf32=configuration["cuda_tf32"],
                variant=variant,
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            run = root / f"round-{round_number}-{condition}-{variant}"
            failures.append(describe_failed_trial(run, round_number, condition, variant, error))
            temporary_report = failure_report.with_suffix(".tmp")
            write_json(temporary_report, {"failed_trials": failures})
            temporary_report.replace(failure_report)
            print(f"{run.name} failed: {error}", file=sys.stderr, flush=True)
        else:
            runs.append(record)
        sleep(1)
    if failures:
        print(f"{len(failures)} of {len(schedule)} trials failed. See {failure_report}", file=sys.stderr)
        return 1
    if args.compare_cuda_tf32:
        write_json(root / "comparison.json", compare_cuda_tf32(runs))
    elif not args.pilot:
        write_json(root / "comparison.json", compare(runs, holdout_rounds=holdout_rounds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
