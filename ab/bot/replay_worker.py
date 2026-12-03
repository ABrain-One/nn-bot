"""Replay video as ROS images or track features in the replayed frames."""

import argparse
import math
from pathlib import Path
from time import monotonic, perf_counter_ns, sleep

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from ab.bot.frame_trace import frame_key, write_observation


def play(node, args):
    cv2.setNumThreads(1)
    if not args.video.is_file():
        raise FileNotFoundError(f"Expected a video file at {args.video}")
    capture = cv2.VideoCapture(str(args.video))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {args.video}")
        publisher = node.create_publisher(Image, args.topic, qos_profile_sensor_data)
        deadline = monotonic() + 10
        while publisher.get_subscription_count() < args.subscribers:
            if monotonic() >= deadline:
                raise RuntimeError(f"Timed out waiting for {args.subscribers} subscribers to {args.topic}")
            rclpy.spin_once(node, timeout_sec=0.05)

        with args.source_log.open("x", encoding="utf-8") as source:
            start_ns = perf_counter_ns()
            interval_ns = 1_000_000_000 / args.rate
            for index in range(args.frames):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"Could not read frame {index + 1} of {args.frames} from {args.video}"
                    )
                height, width = frame.shape[:2]
                message = Image(
                    height=height, width=width, encoding="bgr8",
                    step=width * 3, data=frame.tobytes(),
                )
                message.header.frame_id = "video_replay"
                scheduled_ns = start_ns + round(index * interval_ns)
                remaining_ns = scheduled_ns - perf_counter_ns()
                if remaining_ns > 0:
                    sleep(remaining_ns / 1_000_000_000)
                lateness_ns = max(0, perf_counter_ns() - scheduled_ns)
                message.header.stamp = node.get_clock().now().to_msg()
                publisher.publish(message)
                write_observation(
                    source, frame_key(message), frame_number=index + 1,
                    scheduled_lateness_ns=lateness_ns,
                )
        # Keep the publisher alive while DDS delivers the final image.
        sleep(0.1)
    finally:
        capture.release()


def load(node, args):
    cv2.setNumThreads(2)
    bridge = CvBridge()
    previous_gray = None
    previous_features = None

    with args.log.open("x", encoding="utf-8") as stream:
        def on_image(message):
            nonlocal previous_gray, previous_features
            started_ns = perf_counter_ns()
            gray = bridge.imgmsg_to_cv2(message, desired_encoding="mono8")
            tracked_features = 0
            if previous_features is not None:
                _, status, _ = cv2.calcOpticalFlowPyrLK(
                    previous_gray, gray, previous_features, None,
                    winSize=(21, 21), maxLevel=3,
                )
                tracked_features = int(status.sum())
            previous_features = cv2.goodFeaturesToTrack(
                gray, maxCorners=150, qualityLevel=0.01, minDistance=8,
            )
            previous_gray = gray
            write_observation(
                stream, frame_key(message), work_ns=perf_counter_ns() - started_ns,
                tracked_features=tracked_features,
            )

        node.create_subscription(Image, args.topic, on_image, qos_profile_sensor_data)
        print("READY", flush=True)
        rclpy.spin(node)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    player = commands.add_parser("play", help="Publish a prerecorded video at a fixed cadence")
    player.add_argument("video", type=Path)
    player.add_argument("source_log", type=Path)
    player.add_argument("--topic", required=True)
    player.add_argument("--frames", type=int, required=True)
    player.add_argument("--rate", type=float, required=True)
    player.add_argument("--subscribers", type=int, required=True)
    worker = commands.add_parser(
        "load", help="Track features on the replay topic while inference runs",
    )
    worker.add_argument("--topic", required=True)
    worker.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "play":
        if args.frames < 1 or args.subscribers < 1:
            parser.error("--frames and --subscribers must be positive")
        if not math.isfinite(args.rate) or args.rate <= 0:
            parser.error("--rate must be finite and positive")

    rclpy.init(args=[])
    node = None
    try:
        node = Node(f"nn_bot_replay_{args.command}")
        if args.command == "play":
            play(node, args)
        else:
            load(node, args)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
