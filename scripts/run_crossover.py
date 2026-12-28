"""Replay both models on both clips with the TensorRT Python from the setup guide."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PAIRS = (("BagNet", "street"), ("AirNet", "vtest"), ("AirNet", "street"), ("BagNet", "vtest"))
CLIPS = {"street": "street-traffic/street-traffic-768x576.avi", "vtest": "vtest.avi"}
PROVIDERS = ("cpu", "openvino", "tensorrt")


def parity_inputs(model, clip):
    report = ROOT / "stats" / model / "backend-parity/tf32-disabled.json"
    parity = json.loads(report.read_text(encoding="utf-8"))
    if (
        parity["protocol"]["architecture"] != model
        or parity["protocol"]["nvidia_tf32_override"] != "0"
        or not all(parity["backends"][name]["passed"] is True for name in PROVIDERS)
    ):
        raise ValueError(f"{report}: expected numerical agreement with TF32 disabled")
    return {
        "model": parity["inputs"]["model"]["sha256"],
        "preprocessing_manifest": parity["inputs"]["preprocessing"]["sha256"],
        "video": parity["inputs"][f"video_{Path(CLIPS[clip]).stem}"]["sha256"],
    }


def validated_pairs(reverse):
    """Check all four workloads before any timing begins."""
    pairs = {}
    for model, clip in reversed(PAIRS) if reverse else PAIRS:
        expected = parity_inputs(model, clip)
        onnx = ROOT / "_work/onnx/cifar-10" / f"{model}.onnx"
        video = ROOT / "_work/delivery-under-load" / CLIPS[clip]
        for key, path in (
            ("model", onnx), ("preprocessing_manifest", onnx.with_suffix(".preprocess.json")), ("video", video),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected[key]:
                raise ValueError(f"{path}: SHA-256 differs from the {model} output check")
        pairs[f"{model.lower()}-{clip}"] = (onnx, video)
    return pairs


def gpu_query(query):
    return subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        text=True, timeout=5, stderr=subprocess.DEVNULL,
    ).splitlines()


def check_gpu(stream, session=None):
    """Log process membership only. Missing monitor data invalidate this attempt."""
    sample = {"utc": datetime.now(timezone.utc).isoformat(), "compute_processes": []}
    try:
        sample["gpu"] = gpu_query(
            "--query-gpu=index,name,driver_version,utilization.gpu,memory.used,temperature.gpu"
        )
        for line in gpu_query("--query-compute-apps=pid"):
            try:
                member = os.getsid(int(line)) == session
            except ProcessLookupError:
                member = None
            sample["compute_processes"].append({"campaign_process": member})
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sample["error"] = type(error).__name__
    print(json.dumps(sample), file=stream, flush=True)
    if "error" in sample or not sample.get("gpu"):
        raise RuntimeError("GPU monitoring failed")
    if any(entry["campaign_process"] is not True for entry in sample["compute_processes"]):
        raise RuntimeError("Outside or unidentified GPU compute detected")


def run_pair(folder, model, video, args):
    folder.mkdir()
    command = [
        "taskset", "-c", "0-3", sys.executable, "-u", "-m", "ab.bot.replay_benchmark",
        "--model", str(model), "--video", str(video), "--providers", *PROVIDERS,
        "--provider-python", "cpu", str(ROOT / ".venv/bin/python"),
        "--provider-python", "openvino", str(args.openvino_python.absolute()),
        "--threads", "4", "--first-scored-frame", "121", "--output", str(folder / "replay"),
    ]
    if args.pilot:
        command.append("--pilot")
    env = dict(os.environ, ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1",
               RMW_IMPLEMENTATION="rmw_fastrtps_cpp", ROS_LOG_DIR=str(folder / "ros-log"),
               NVIDIA_TF32_OVERRIDE="0")
    with (folder / "gpu-state.jsonl").open("x") as gpu, (folder / "campaign.log").open("x") as log:
        check_gpu(gpu)
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            while process.poll() is None:
                check_gpu(gpu, process.pid)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        if process.returncode:
            raise RuntimeError(f"Replay exited with status {process.returncode}, see {log.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, required=True, help="Unused local ROS domain ID")
    parser.add_argument("--openvino-python", type=Path, required=True, help="OpenVINO virtualenv Python")
    parser.add_argument("--output", type=Path, required=True, help="New directory for all four pairs")
    parser.add_argument("--pilot", action="store_true", help="One round per pair instead of six")
    parser.add_argument("--reverse", action="store_true", help="Reverse model and clip pair order")
    args = parser.parse_args(argv)
    if os.environ.get("ROS_DISTRO") != "humble":
        parser.error("Source /opt/ros/humble/setup.bash before running the crossover")
    if not 0 <= args.domain <= 232:
        parser.error("Select a ROS domain between 0 and 232")
    try:
        pairs = validated_pairs(args.reverse)
        output = args.output.resolve()
        output.mkdir(parents=True)
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), None)
        session = {
            "started_utc": datetime.now(timezone.utc).isoformat(), "cpu": cpu,
            "ros_distribution": "humble", "rmw_implementation": "rmw_fastrtps_cpp",
            "domain": args.domain, "pair_order": list(pairs), "pilot": args.pilot, "completed": [],
        }
        manifest = output / "session.json"
        manifest.write_text(json.dumps(session, indent=2) + "\n")
        for name, (model, video) in pairs.items():
            print(f"Starting {name} in {output / name}", flush=True)
            run_pair(output / name, model, video, args)
            session["completed"].append(name)
            manifest.write_text(json.dumps(session, indent=2) + "\n")
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        print(f"Crossover stopped. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
