"""Run a balanced BagNet CPU queue-depth and executor-stall experiment."""

import argparse
import os
from pathlib import Path
import platform

from ab.bot.replay_benchmark import fingerprint, run_replay
from ab.bot.replay_io import read_json, write_json

CELLS = ((1, 0), (5, 110), (1, 110), (5, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domain", type=int, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    os.environ.update(ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID=str(args.domain), ROS_LOG_DIR=str(root / "ros-log"),
                      RMW_IMPLEMENTATION="rmw_fastrtps_cpp", NVIDIA_TF32_OVERRIDE="0")
    previous = read_json(Path("stats/BagNet/tf32-off-delivery/protocol.json"))
    inputs = {k: fingerprint(Path(previous[k]["path"])) for k in ("video", "model", "preprocessing_manifest")}
    if any(v != previous[k] for k, v in inputs.items()):
        parser.error("Expected the archived BagNet inputs")
    schedule = [(i, d, p) for i, cells in enumerate((CELLS, CELLS[::-1]), 1) for d, p in cells]
    root.mkdir(parents=True)
    write_json(root / "protocol.json", {
        **inputs, "schedule": schedule, "domain": args.domain, "affinity": sorted(os.sched_getaffinity(0)),
        "platform": platform.platform(), "ros": os.environ["ROS_DISTRO"], "rmw": os.environ["RMW_IMPLEMENTATION"],
        "code": [fingerprint(Path(path)) for path in (
            "scripts/frame_loss.py", "scripts/loss_probe.py", "ab/bot/port.py", "ab/bot/replay_benchmark.py",
            "ab/bot/replay_worker.py", "ab/bot/frame_trace.py", "ab/bot/runtime.py", "ab/bot/inference.py",
        )],
    })
    for number, depth, pause in schedule:
        os.environ["NN_BOT_PAUSE_MS"] = str(pause)
        run_replay(root, inputs["video"]["path"], inputs["model"]["path"],
                   inputs["preprocessing_manifest"]["path"], number, "idle", "cpu", 4,
                   first_scored_frame=121, variant=f"q{depth}-p{pause}", image_subscription_queue_depth=depth,
                   inference_module="scripts.loss_probe")


if __name__ == "__main__":
    main()
