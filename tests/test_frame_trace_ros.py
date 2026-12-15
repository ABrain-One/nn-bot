"""Opt-in ROS integration test. Run on an isolated ROS domain."""

import io
import json
import os
import time

import numpy as np
import pytest

from ab.bot.frame_trace import (
    frame_key,
    output_frame_key,
    read_observations,
    record_receipt,
    summarize_frames,
    write_observation,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("NN_BOT_RUN_ROS_TESTS") != "1",
    reason="Set NN_BOT_RUN_ROS_TESTS=1 in a sourced ROS 2 environment",
)


def _write_test_model(path):
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["image"], ["result"])],
        "frame_trace_test",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 3, 1, 1])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.save(model, path)


def _spin_until(executor, condition, description):
    deadline = time.monotonic() + 5.0
    while not condition() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.05)
    assert condition(), f"Timed out waiting for {description}"


def test_saturated_report_completes_after_exceeding_sample_target(tmp_path):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    from ab.bot.port import InferenceNode

    model = tmp_path / "duration.onnx"
    report_path = tmp_path / "raw" / "report.json"
    _write_test_model(model)
    rclpy.init(args=[
        "--ros-args",
        "-p", f"model_path:={model}",
        "-p", f"benchmark_report_path:={report_path}",
        "-p", "onnx_execution_mode:=cpu",
        "-p", "onnx_num_threads:=1",
        "-p", "measurement_mode:=saturated",
        "-p", "warmup_runs:=1",
        "-p", "iterations:=1",
        "-p", "min_measurement_seconds:=0.1",
    ])
    executor = SingleThreadedExecutor()
    inference = None
    try:
        inference = InferenceNode()
        executor.add_node(inference)
        _spin_until(executor, lambda: report_path.is_file(), "duration benchmark report")
        report = json.loads(report_path.read_text())
        assert report["measured_iterations"] > report["iterations"]
        assert report["measurement_elapsed_seconds"] >= 0.1
        assert report["run_complete"] is True
    finally:
        executor.shutdown()
        if inference is not None:
            inference.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.skipif(
    not os.environ.get("NN_BOT_SMOKE_PROVIDER"),
    reason="Set NN_BOT_SMOKE_PROVIDER to select an inference provider",
)
def test_ros_provider_smoke(tmp_path):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float32MultiArray

    from ab.bot.port import InferenceNode
    from ab.bot.runtime import ONNX_PROVIDER_BY_MODE

    provider = os.environ["NN_BOT_SMOKE_PROVIDER"]
    expected_provider = ONNX_PROVIDER_BY_MODE[provider]
    model = tmp_path / "smoke.onnx"
    report_path = tmp_path / "report.json"
    _write_test_model(model)
    namespace = f"/nn_bot_smoke_{os.getpid()}"
    input_topic = f"{namespace}/camera"
    result_topic = f"{namespace}/result"

    rclpy.init(args=[
        "--ros-args",
        "-p", f"model_path:={model}",
        "-p", f"benchmark_report_path:={report_path}",
        "-p", f"input_topic:={input_topic}",
        "-p", f"output_topic:={result_topic}",
        "-p", f"ready_topic:={namespace}/ready",
        "-p", f"onnx_execution_mode:={provider}",
        "-p", "onnx_num_threads:=1",
        "-p", "startup_drop_frames:=0",
        "-p", "warmup_runs:=0",
        "-p", "iterations:=1",
    ])
    executor = SingleThreadedExecutor()
    inference = fixture = None
    try:
        inference = InferenceNode()
        fixture = Node("nn_bot_provider_smoke", use_global_arguments=False)
        executor.add_node(inference)
        executor.add_node(fixture)
        publisher = fixture.create_publisher(Image, input_topic, 10)
        results = []
        fixture.create_subscription(Float32MultiArray, result_topic, results.append, 10)
        _spin_until(
            executor,
            lambda: publisher.get_subscription_count()
            and inference.output_publisher.get_subscription_count(),
            "ROS topic discovery",
        )

        pixel = [64, 128, 192]
        image = Image(height=8, width=8, encoding="rgb8", step=24, data=bytes(pixel * 64))
        image.header.stamp = fixture.get_clock().now().to_msg()
        publisher.publish(image)
        _spin_until(executor, lambda: results and report_path.is_file(), "subscriber result and report")

        np.testing.assert_allclose(results[0].data, np.asarray(pixel) / 255, atol=1e-6)
        report = json.loads(report_path.read_text())
        assert report["onnxruntime_provider"] == expected_provider
        assert report["run_complete"] is True
    finally:
        executor.shutdown()
        for node in (fixture, inference):
            if node is not None:
                node.destroy_node()
        rclpy.try_shutdown()


def test_ros_frame_trace_reports_injected_drops_and_deadline_misses(tmp_path):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float32MultiArray

    from ab.bot.inference import InferenceEngine, prepare_onnx_providers
    from ab.bot.port import InferenceNode

    model = tmp_path / "frame_trace.onnx"
    inference_log = tmp_path / "inference.jsonl"
    _write_test_model(model)
    standalone = InferenceEngine(
        model, onnx_execution_mode="cpu", providers=prepare_onnx_providers("cpu"),
        onnx_num_threads=1,
    )
    expected_outputs = {}
    for index in (0, 2, 3, 5, 6):
        rgb = np.full((8, 8, 3), index, dtype=np.uint8)
        output, _, _, _ = standalone.run_image(rgb)
        np.testing.assert_allclose(output, index / 255, atol=1e-7)
        expected_outputs[index] = output.ravel()
    deadline_ns = 500_000_000
    delayed = {3, 5}
    namespace = f"/nn_bot_trace_test_{os.getpid()}"
    source_topic = f"{namespace}/camera"
    input_topic = f"{namespace}/inference_input"
    result_topic = f"{namespace}/result"

    rclpy.init(args=[
        "--ros-args",
        "-p", f"model_path:={model}",
        "-p", f"results_dir:={tmp_path}",
        "-p", f"input_topic:={input_topic}",
        "-p", f"output_topic:={result_topic}",
        "-p", f"ready_topic:={namespace}/ready",
        "-p", "onnx_execution_mode:=cpu",
        "-p", "onnx_num_threads:=1",
        "-p", "trace_output_frames:=true",
        "-p", f"inference_trace_path:={inference_log}",
        "-p", "startup_drop_frames:=0",
        "-p", "warmup_runs:=1",
        "-p", "iterations:=4",
    ])
    executor = SingleThreadedExecutor()
    inference = fixture = None
    try:
        inference = InferenceNode()
        fixture = Node("frame_trace_fault_fixture", use_global_arguments=False)
        executor.add_node(inference)
        executor.add_node(fixture)
        source_pub = fixture.create_publisher(Image, source_topic, 10)
        relay_pub = fixture.create_publisher(Image, input_topic, 10)
        source_log = io.StringIO()
        receipt_log = io.StringIO()
        frames_by_key = {}
        forwarded = []
        results = []
        arrivals = []
        deliveries = []

        def relay(image):
            index = frames_by_key[frame_key(image)]
            arrivals.append(index)
            if index != 1:
                relay_pub.publish(image)
                forwarded.append(index)

        def receive(output):
            received_ns = fixture.get_clock().now().nanoseconds
            key = output_frame_key(output)
            index = frames_by_key[key]
            np.testing.assert_array_equal(output.data, expected_outputs[index])
            results.append(index)
            record_receipt(receipt_log, output, received_ns)

        fixture.create_subscription(Image, source_topic, relay, 10)
        delivery_topic = f"{namespace}/consumer"
        delivery_pub = fixture.create_publisher(Float32MultiArray, delivery_topic, 10)
        fixture.create_subscription(Float32MultiArray, delivery_topic, receive, 10)

        def deliver(output):
            index = frames_by_key[output_frame_key(output)]
            deliveries.append(index)
            if index == 7:
                return
            if index in delayed:
                time.sleep(0.65)
            delivery_pub.publish(output)

        fixture.create_subscription(Float32MultiArray, result_topic, deliver, 10)
        _spin_until(
            executor,
            lambda: source_pub.get_subscription_count()
            and relay_pub.get_subscription_count()
            and fixture.count_publishers(result_topic)
            and delivery_pub.get_subscription_count(),
            "ROS topic discovery",
        )

        def publish(index):
            image = Image(
                height=8, width=8, encoding="invalid" if index == 4 else "rgb8",
                step=24, data=bytes([index]) * 192,
            )
            image.header.frame_id = "test_camera"
            image.header.stamp = fixture.get_clock().now().to_msg()
            key = frame_key(image)
            frames_by_key[key] = index
            source_pub.publish(image)
            write_observation(source_log, key)
            _spin_until(executor, lambda: index in arrivals, f"source frame {index}")
            if index == 4:
                _spin_until(executor, lambda: inference.failed_frames == 1, "inference failure")
            elif index == 7:
                _spin_until(executor, lambda: index in deliveries, "result before output drop")
            elif index != 1:
                _spin_until(executor, lambda: index in results, f"consumer result {index}")

        # Frame zero warms up inference. Only frames one through seven are scored.
        for index in range(8):
            publish(index)

        executor.remove_node(inference)
        inference.destroy_node()
        inference = None
        benchmark_report, = (tmp_path / model.stem).glob("robot_*.json")
        assert json.loads(benchmark_report.read_text())["run_complete"] is False
        report = summarize_frames(
            map(json.loads, source_log.getvalue().splitlines()[1:]),
            map(json.loads, receipt_log.getvalue().splitlines()),
            deadline_ns,
            inference_rows=read_observations(inference_log),
        )
        assert forwarded == [0, 2, 3, 4, 5, 6, 7]
        assert deliveries == [0, 2, 3, 5, 6, 7]
        assert results == [0, 2, 3, 5, 6]
        assert report["source_frames"] == 7
        assert report["received_frames"] == 4
        assert report["missing_frames"] == 3
        assert report["late_received_frames"] == 2
        assert report["deadline_missed_frames"] == 5
        assert report["max_consecutive_missed_frames"] == 3
        assert report["camera_to_consumer_latency_ns"]["max"] >= 650_000_000
        assert report["inference_stages"] == {
            "arrived_frames": 6,
            "published_frames": 5,
            "missing_before_inference": 1,
            "missing_before_publish": 1,
            "missing_after_publish": 1,
        }
    finally:
        executor.shutdown()
        for node in (fixture, inference):
            if node is not None:
                node.destroy_node()
        rclpy.try_shutdown()
