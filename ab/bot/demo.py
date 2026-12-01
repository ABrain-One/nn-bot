"""Run the NN-Bot CPU demo with a synthetic ROS camera and a traced subscriber."""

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


CAMERA_TOPIC = "/nn_bot_demo/camera"
RESULT_TOPIC = "/nn_bot_demo/results"
DEADLINE_MS = 33.0
ITERATIONS = 120


def ros_node(module, **parameters):
    command = [sys.executable, "-m", module, "--ros-args"]
    for name, value in parameters.items():
        command.extend(("-p", f"{name}:={value}"))
    return command


def stop(process):
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start(stack, command, log):
    with log.open("w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
    stack.callback(stop, process)
    return process, log


def wait_for(predicate, timeout, *children):
    deadline = monotonic() + timeout
    while not predicate():
        for process, log in children:
            if process.poll() is not None:
                raise RuntimeError(f"Process exited before the demo step finished. See {log}")
        if monotonic() >= deadline:
            raise RuntimeError(f"Demo step timed out. See {children[0][1]}")
        sleep(0.05)


def run_demo(model, dataset, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=results_dir))
    os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")
    os.environ.setdefault("ROS_DOMAIN_ID", "116")
    os.environ.setdefault("ROS_LOG_DIR", str(run / "ros-log"))
    print(f"Starting the 30 Hz ROS demo. Reports and logs will be saved in {run}", flush=True)

    report_path = run / model.stem / f"robot_{dataset}_{socket.gethostname()}.json"
    source_log = run / "source.jsonl"
    inference_log = run / "inference.jsonl"
    subscriber_log = run / "subscriber.jsonl"
    with ExitStack() as stack:
        inference = start(stack, ros_node(
            "ab.bot.port", model_path=model, dataset=dataset, results_dir=run,
            onnx_execution_mode="cpu", onnx_num_threads=2, input_topic=CAMERA_TOPIC,
            output_topic=RESULT_TOPIC, ready_topic="/nn_bot_demo/ready", emulator="true",
            camera_rate_hz=30.0, startup_drop_frames=5, warmup_runs=10,
            iterations=ITERATIONS, deadline_ms=DEADLINE_MS, camera_data_timeout=15.0,
            trace_output_frames="true", inference_trace_path=inference_log,
            exit_after_benchmark="true",
        ), run / "inference.log")
        wait_for(lambda: "[NN_BOT_READY]" in inference[1].read_text(), 25, inference)
        subscriber = start(stack, [
            sys.executable, "-m", "ab.bot.frame_trace", "listen", RESULT_TOPIC, str(subscriber_log),
        ], run / "subscriber.log")
        wait_for(subscriber_log.exists, 10, subscriber, inference)
        echo, echo_log = start(stack, [
            "ros2", "topic", "echo", "--no-daemon", "--once", RESULT_TOPIC, "std_msgs/msg/Float32MultiArray",
        ], run / "ros2-echo.log")
        # The trace camera offers the same best-effort QoS as the sensor subscription.
        camera = start(stack, ros_node(
            "ab.bot.synthetic_camera", image_topic=CAMERA_TOPIC, publish_rate_hz=30.0,
            width=160, height=120, source_trace_path=source_log,
        ), run / "camera.log")
        wait_for(report_path.exists, 35, inference, camera, subscriber)
        if inference[0].wait(timeout=5) != 0:
            raise RuntimeError(f"The inference node failed to shut down. See {inference[1]}")
        if echo.wait(timeout=5) != 0:
            raise RuntimeError(f"Could not receive a sample result. See {echo_log}")
        stop(camera[0])
        sleep(0.25)

    record = json.loads(report_path.read_text())
    measured = record["frame_observations"]
    start_stamp = measured[0]["source_ros_ns"]
    end_stamp = measured[-1]["source_ros_ns"]
    # Score the source rows in the measurement window, including frames that never arrived.
    source_rows = [row for row in read_observations(source_log) if start_stamp <= row["frame_key"][1] <= end_stamp]
    trace = summarize_frames(
        source_rows, read_observations(subscriber_log), round(DEADLINE_MS * 1_000_000),
        inference_rows=read_observations(inference_log),
    )
    (run / "camera-to-subscriber.json").write_text(json.dumps(trace, indent=2) + "\n")

    echo_output = echo_log.read_text()
    start_message = echo_output.find("layout:\n")
    if start_message == -1:
        raise RuntimeError(f"Sample result was missing from {echo_log}")
    sample = echo_output[start_message:]
    (run / "sample-message.yaml").write_text(sample)
    print(f"\nSample result from {RESULT_TOPIC}:\n{sample.rstrip()}\n")
    for label, timing in (
        ("ONNX Runtime", record["onnxruntime_latency_ns"]),
        ("Preprocess to publish", record["latency_ns"]),
        ("Camera to subscriber", trace["camera_to_consumer_latency_ns"]),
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
    args = parser.parse_args()
    model = args.model.resolve()
    for path in (model, model.with_suffix(".preprocess.json")):
        if not path.is_file():
            parser.error(f"Demo input is missing: {path}")
    try:
        run_demo(model, args.dataset, args.results_dir.resolve())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Demo stopped. {error}")


if __name__ == "__main__":
    main()
