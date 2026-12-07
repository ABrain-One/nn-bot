"""Benchmark ONNX inference on synthetic RGB frames without ROS 2."""

import argparse
import json
import math
import platform
import socket
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np
import onnxruntime as ort

from ab.bot.inference import InferenceEngine, model_preprocessing, prepare_onnx_providers
from ab.bot.runtime import (
    ONNX_EXECUTION_MODES,
    assess_gpu_load,
    get_cpu_affinity,
    measurement_condition_warnings,
    sample_cpu_frequencies,
    sample_gpus,
    sample_temperatures,
    synthetic_rgb_frame,
    timing_stats,
)


def run_replay(args):
    model_path = args.model.expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    manifest_path = args.preprocessing_manifest
    manifest, manifest_path = model_preprocessing(
        model_path, manifest_path.expanduser() if manifest_path else None
    )
    providers = prepare_onnx_providers(args.onnx_provider)
    cpu_frequencies = sample_cpu_frequencies()
    gpu_preflight = assess_gpu_load(sample_gpus())
    condition_warnings = measurement_condition_warnings(cpu_frequencies, sample_temperatures())
    engine = InferenceEngine(
        model_path,
        onnx_execution_mode=args.onnx_provider,
        providers=providers,
        onnx_num_threads=args.onnx_num_threads,
        preprocessing_manifest=manifest,
        output_normalization=args.output_normalization,
    )
    deadline_ns = round(args.deadline_ms * 1_000_000)
    inference_samples = []
    frame_latencies = []
    scheduled_latencies = []
    source_times = []
    nonfinite_outputs = 0
    start_ns = perf_counter_ns()
    for frame_index in range(args.warmup_runs + args.iterations):
        target_ns = start_ns + round(frame_index * 1_000_000_000 / args.frame_rate_hz)
        remaining_ns = target_ns - perf_counter_ns()
        if remaining_ns > 0:
            sleep(remaining_ns / 1_000_000_000)
        image = synthetic_rgb_frame(args.width, args.height, frame_index)
        frame_ready_ns = perf_counter_ns()
        output, input_shape, inference_ns, _ = engine.run_image(image)
        result_ns = perf_counter_ns()
        if frame_index < args.warmup_runs:
            continue

        inference_samples.append(inference_ns)
        # Measure latency from both the generated frame and its scheduled arrival.
        frame_latencies.append(result_ns - frame_ready_ns)
        scheduled_latencies.append(result_ns - target_ns)
        source_times.append(frame_ready_ns)
        nonfinite_outputs += int(not np.isfinite(output).all())

    observed_rate = None
    if len(source_times) > 1:
        observed_rate = (len(source_times) - 1) * 1_000_000_000 / (
            source_times[-1] - source_times[0]
        )
    frame_timing = timing_stats(frame_latencies, deadline_ns)
    scheduled_timing = timing_stats(scheduled_latencies, deadline_ns)
    return {
        "measurement_mode": "standalone",
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_affinity": get_cpu_affinity(),
        "cpu_scaling_governor": (cpu_frequencies or {}).get("scaling_governor"),
        "measurement_condition_warnings": condition_warnings,
        "gpu_preflight": gpu_preflight,
        "model_path": str(model_path.absolute()),
        "preprocessing_manifest": str(manifest_path.absolute()) if manifest_path else None,
        "preprocessing": manifest,
        "output_normalization": args.output_normalization,
        "onnxruntime_version": ort.__version__,
        "onnxruntime_execution_mode": args.onnx_provider,
        "onnxruntime_active_providers": engine.session.get_providers(),
        "onnxruntime_provider_options": engine.session.get_provider_options(),
        "onnx_num_threads": args.onnx_num_threads,
        "input_shape": input_shape,
        "output_shape": output.shape,
        "source": "synthetic_rgb_frame",
        "width": args.width,
        "height": args.height,
        "requested_source_rate_hz": args.frame_rate_hz,
        "observed_source_rate_hz": observed_rate,
        "warmup_runs": args.warmup_runs,
        "iterations": args.iterations,
        "first_frame": args.warmup_runs + 1,
        "last_frame": args.warmup_runs + args.iterations,
        "deadline_ms": args.deadline_ms,
        "nonfinite_outputs": nonfinite_outputs,
        "onnxruntime_latency_ns": timing_stats(inference_samples),
        "frame_to_result_latency_ns": frame_timing,
        "scheduled_to_result_latency_ns": scheduled_timing,
        "frame_deadline_misses": frame_timing["deadline_misses"],
        "scheduled_deadline_misses": scheduled_timing["deadline_misses"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to an ONNX model")
    parser.add_argument("--preprocessing-manifest", type=Path)
    parser.add_argument("--output-normalization", choices=("none", "l2"), default="none")
    parser.add_argument("--onnx-provider", choices=ONNX_EXECUTION_MODES, default="cpu")
    parser.add_argument("--onnx-num-threads", type=int, default=1)
    parser.add_argument("--frame-rate-hz", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--deadline-ms", type=float, default=33.0)
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.iterations) < 1:
        parser.error("width, height, and iterations must be positive")
    if min(args.warmup_runs, args.onnx_num_threads) < 0:
        parser.error("warmup-runs and onnx-num-threads must be non-negative")
    if not math.isfinite(args.frame_rate_hz) or args.frame_rate_hz <= 0:
        parser.error("frame-rate-hz must be finite and positive")
    if not math.isfinite(args.deadline_ms) or args.deadline_ms <= 0:
        parser.error("deadline-ms must be finite and positive")
    try:
        report = run_replay(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if report["nonfinite_outputs"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
