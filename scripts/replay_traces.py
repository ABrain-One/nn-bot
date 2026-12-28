"""Store the inputs to replay scoring without images, checkpoints or machine logs."""

import hashlib
import json
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


TRACE_FILE = "traces.zip"
REPORT_PATH = "node/robot_timing.json"
REPORT_KEYS = (
    "run_complete", "onnxruntime_active_providers", "onnxruntime_execution_mode",
    "onnxruntime_inference_time_scope", "clock_inconsistency_frames", "failed_frames",
    "measurement_quality_errors",
)


def _trial_files(protocol):
    for number, condition, variant in protocol["schedule"]:
        directory = f"round-{number}-{condition}-{variant}"
        if not re.fullmatch(r"round-[0-9]+-(idle|tracking)-[a-z0-9-]+", directory):
            raise ValueError(f"Invalid trial directory {directory}")
        files = ["source.jsonl", "inference.jsonl", "subscriber.jsonl",
                 "result.json", "replay-to-subscriber.json"]
        if condition == "tracking":
            files.append("load.jsonl")
        yield directory, files


def _timing_report(trial):
    path, = trial.glob("*/robot_*.json")
    report = json.loads(path.read_bytes())
    timing = {key: report[key] for key in REPORT_KEYS}
    timing["onnxruntime_cuda_tf32"] = report.get("onnxruntime_cuda_tf32")
    timing["onnxruntime_latency_ns"] = {"samples": report["onnxruntime_latency_ns"]["samples"]}
    timing["frame_observations"] = [
        {"source_ros_ns": row["source_ros_ns"]} for row in report["frame_observations"]
    ]
    return json.dumps(timing, separators=(",", ":"), allow_nan=False).encode()


def pack_traces(replay, archive):
    """Pack the exact streams and the timing fields consumed by score_run."""
    protocol = (replay / "protocol.json").read_bytes()
    path = archive / TRACE_FILE
    with ZipFile(path, "x") as bundle:
        # A fixed ZIP timestamp makes repacking the same run reproducible.
        bundle.writestr(ZipInfo("protocol.json"), protocol, compress_type=ZIP_DEFLATED)
        for directory, files in _trial_files(json.loads(protocol)):
            trial = replay / directory
            for name in files:
                bundle.writestr(ZipInfo(f"{directory}/{name}"), (trial / name).read_bytes(),
                                compress_type=ZIP_DEFLATED)
            bundle.writestr(ZipInfo(f"{directory}/{REPORT_PATH}"), _timing_report(trial),
                            compress_type=ZIP_DEFLATED)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (archive / "traces.sha256").write_text(f"{digest}  {TRACE_FILE}\n", encoding="ascii")


def restore_traces(archive, replay):
    """Read only the expected files into a new temporary campaign."""
    path = archive / TRACE_FILE
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (archive / "traces.sha256").read_text().strip() != f"{digest}  {TRACE_FILE}":
        raise ValueError(f"{path}: checksum mismatch")
    with ZipFile(path) as bundle:
        protocol = bundle.read("protocol.json")
        if json.loads(protocol) != json.loads((archive / "protocol.json").read_bytes()):
            raise ValueError(f"{path}: protocol mismatch")
        replay.mkdir()
        (replay / "protocol.json").write_bytes(protocol)
        for directory, files in _trial_files(json.loads(protocol)):
            trial = replay / directory
            (trial / "node").mkdir(parents=True)
            for name in [*files, REPORT_PATH]:
                (trial / name).write_bytes(bundle.read(f"{directory}/{name}"))
    if (archive / "comparison.json").exists():
        shutil.copyfile(archive / "comparison.json", replay / "comparison.json")
    monitor = archive / "gpu-state.jsonl"
    if monitor.exists():
        with (replay.parent / monitor.name).open("xb") as out:
            out.write(monitor.read_bytes())
