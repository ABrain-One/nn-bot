"""Store all inference backends for one model, dataset, and host in one JSON."""

import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def backend_report_key(record):
    key = record.get("onnxruntime_execution_mode", "auto")
    if key == "cuda" and record.get("onnxruntime_cuda_tf32") is False:
        key += "-tf32-off"
    if record.get("cuda_io_binding"):
        key += "-io-binding"
    if record.get("onnxruntime_profiling_enabled"):
        key += "-profiling"
    return key


def backend_reports(report):
    """Read both consolidated and older single-backend reports."""
    if not isinstance(report, dict):
        raise ValueError("A benchmark report must be a JSON object")
    if "backend_reports" not in report:
        return {backend_report_key(report): report}
    reports = report["backend_reports"]
    if not isinstance(reports, dict) or any(
        not isinstance(record, dict) for record in reports.values()
    ):
        raise ValueError("backend_reports must map backend keys to benchmark records")
    return reports


def write_benchmark_json(path, record):
    """Publish a complete JSON file atomically, even with concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(record, stream, indent=2)
            stream.write("\n")
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def save_benchmark_report(path, record):
    """Update one backend while retaining the other records and the flat latest result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Lock the directory so replacement of the JSON cannot invalidate the lock.
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            reports = {}
        else:
            reports = backend_reports(previous).copy()
        latest = {key: value for key, value in record.items() if key != "backend_reports"}
        reports[backend_report_key(latest)] = latest
        write_benchmark_json(path, {**latest, "backend_reports": reports})
    finally:
        os.close(directory)
