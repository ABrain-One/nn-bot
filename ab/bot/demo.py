"""Run the ROS demo and measure delivery from camera to subscriber."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic, sleep

from ab.bot.frame_trace import read_observations, summarize_frames
from ab.bot.runtime import ONNX_PROVIDER_BY_MODE, TENSORRT_STARTUP_TIMEOUT_SECONDS


CAMERA_TOPIC = "/nn_bot_demo/camera"
RESULT_TOPIC = "/nn_bot_demo/results"
CAMERA_RATE_HZ = 30.0
DEADLINE_MS = 33.0
ITERATIONS = 120


def ros_command(module, *, python=None, **parameters):
    command = [str(python or sys.executable), "-m", module, "--ros-args"]
    for name, value in parameters.items():
        command.extend(("-p", f"{name}:={value}"))
    return command


def stop_process(process):
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_process(stack, command, log):
    with log.open("w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
    stack.callback(stop_process, process)
    return process


def wait_for(predicate, timeout, description, processes):
    deadline = monotonic() + timeout
    while not predicate():
        for process, log in processes.items():
            if process.poll() is not None:
                raise RuntimeError(f"{log.stem} exited early. See {log}")
        if monotonic() >= deadline:
            logs = ", ".join(map(str, processes.values()))
            raise RuntimeError(f"Timed out waiting for {description}. See {logs}")
        sleep(0.05)


def run_demo(model, dataset, results_dir, *, onnx_provider="cpu"):
    results_dir.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=results_dir))
    os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")
    os.environ.setdefault("ROS_DOMAIN_ID", "116")
    os.environ.setdefault("ROS_LOG_DIR", str(run / "ros-log"))
    print(f"Starting the {CAMERA_RATE_HZ:g} Hz ROS demo. Writing results to {run}", flush=True)

    report_path = run / model.stem / f"robot_{dataset}_{socket.gethostname()}.json"
    source_trace = run / "source.jsonl"
    inference_trace = run / "inference.jsonl"
    subscriber_trace = run / "subscriber.jsonl"
    inference_log = run / "inference.log"
    subscriber_log = run / "subscriber.log"
    camera_log = run / "camera.log"
    echo_log = run / "ros2-echo.log"

    with ExitStack() as stack:
        # Match the synthetic camera's best-effort QoS.
        inference_command = ros_command(
            "ab.bot.port",
            model_path=model,
            dataset=dataset,
            results_dir=run,
            onnx_execution_mode=onnx_provider,
            onnx_num_threads=2,
            input_topic=CAMERA_TOPIC,
            output_topic=RESULT_TOPIC,
            ready_topic="/nn_bot_demo/ready",
            emulator="true",
            camera_rate_hz=CAMERA_RATE_HZ,
            startup_drop_frames=5,
            warmup_runs=10,
            iterations=ITERATIONS,
            deadline_ms=DEADLINE_MS,
            camera_data_timeout=15.0,
            trace_output_frames="true",
            inference_trace_path=inference_trace,
            exit_after_benchmark="true",
        )
        inference = start_process(stack, inference_command, inference_log)
        startup_timeout = TENSORRT_STARTUP_TIMEOUT_SECONDS if onnx_provider == "tensorrt" else 25
        wait_for(
            lambda: "[NN_BOT_READY]" in inference_log.read_text(),
            startup_timeout, "the inference node to start", {inference: inference_log},
        )
        subscriber = start_process(stack, [
            sys.executable, "-m", "ab.bot.frame_trace", "listen", RESULT_TOPIC, str(subscriber_trace),
        ], subscriber_log)
        wait_for(
            subscriber_trace.exists, 10, "the subscriber trace",
            {subscriber: subscriber_log, inference: inference_log},
        )
        echo = start_process(stack, [
            "ros2", "topic", "echo", "--no-daemon", "--once",
            RESULT_TOPIC, "std_msgs/msg/Float32MultiArray",
        ], echo_log)

        camera_command = ros_command(
            "ab.bot.synthetic_camera",
            image_topic=CAMERA_TOPIC,
            publish_rate_hz=CAMERA_RATE_HZ,
            width=160,
            height=120,
            source_trace_path=source_trace,
        )
        camera = start_process(stack, camera_command, camera_log)
        wait_for(
            report_path.exists, 35, "the benchmark report",
            {inference: inference_log, camera: camera_log, subscriber: subscriber_log},
        )
        if inference.wait(timeout=5) != 0:
            raise RuntimeError(f"The inference node exited with an error. See {inference_log}")
        if echo.wait(timeout=5) != 0:
            raise RuntimeError(f"Could not receive a sample result. See {echo_log}")
        stop_process(camera)
        # Let the subscriber record any results still in transit.
        sleep(0.25)

    record = json.loads(report_path.read_text())
    measured = record["frame_observations"]
    start_stamp = measured[0]["source_ros_ns"]
    end_stamp = measured[-1]["source_ros_ns"]
    # Use the camera log so a frame with no result still counts as a miss.
    source_rows = [
        row for row in read_observations(source_trace)
        if start_stamp <= row["frame_key"][1] <= end_stamp
    ]
    trace = summarize_frames(
        source_rows, read_observations(subscriber_trace), round(DEADLINE_MS * 1_000_000),
        inference_rows=read_observations(inference_trace),
    )
    (run / "camera-to-subscriber.json").write_text(json.dumps(trace, indent=2) + "\n")

    echo_output = echo_log.read_text()
    start_message = echo_output.find("layout:\n")
    if start_message == -1:
        raise RuntimeError(f"Sample result was missing from {echo_log}")
    sample = echo_output[start_message:]
    (run / "sample-message.yaml").write_text(sample)
    print(f"\nSample result from {RESULT_TOPIC}:\n{sample.rstrip()}\n")
    print(f"ONNX Runtime provider: {record['onnxruntime_provider']}")
    for label, timing in (
        ("ONNX Runtime", record["onnxruntime_latency_ns"]),
        ("Preprocess to publish", record["latency_ns"]),
        ("Image stamp to subscriber", trace["camera_to_consumer_latency_ns"]),
    ):
        if timing:
            print(f"{label} p99: {timing['p99'] / 1e6:.3f} ms")
    print(f"{DEADLINE_MS:g} ms deadline: {trace['deadline_missed_frames']} of {trace['source_frames']} source frames missed")
    print(f"Performance conditions valid: {record['performance_measurement_valid']}")
    for error in record["performance_quality_errors"]:
        print(f"  - {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", default="cifar-10")
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--onnx-provider", choices=tuple(ONNX_PROVIDER_BY_MODE), default="cpu")
    args = parser.parse_args()
    model = args.model.resolve()
    for path in (model, model.with_suffix(".preprocess.json")):
        if not path.is_file():
            parser.error(f"Demo input is missing: {path}")
    try:
        run_demo(model, args.dataset, args.results_dir.resolve(), onnx_provider=args.onnx_provider)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Demo stopped. {error}")


if __name__ == "__main__":
    main()
