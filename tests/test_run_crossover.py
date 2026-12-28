import hashlib
import io
import json
import signal

import pytest

from scripts import run_crossover as crossover


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(crossover, "ROOT", tmp_path)
    monkeypatch.setenv("ROS_DISTRO", "humble")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    for model in ("AirNet", "BagNet"):
        report = tmp_path / "stats" / model / "backend-parity/tf32-disabled.json"
        report.parent.mkdir(parents=True)
        paths = {
            "model": f"_work/onnx/cifar-10/{model}.onnx",
            "preprocessing": f"_work/onnx/cifar-10/{model}.preprocess.json",
            "video_vtest": "_work/delivery-under-load/vtest.avi",
            "video_street-traffic-768x576": "_work/delivery-under-load/street-traffic/street-traffic-768x576.avi",
        }
        inputs = {}
        for key, name in paths.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            inputs[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        report.write_text(json.dumps({
            "inputs": inputs, "protocol": {"architecture": model, "nvidia_tf32_override": "0"},
            "backends": {provider: {"passed": True} for provider in crossover.PROVIDERS},
        }))
    output = tmp_path / "out"
    args = ["--output", str(output), "--domain", "130", "--openvino-python", "/openvino/bin/python"]
    monkeypatch.setattr(crossover, "gpu_query", lambda key: ["GPU"] if key.startswith("--query-gpu") else [])
    return args, output


@pytest.mark.parametrize("pilot,reverse", [(False, False), (True, True)])
def test_runs_serial_pairs_in_the_prescribed_environment(study, monkeypatch, pilot, reverse):
    args, output = study
    calls = []

    class Process:
        pid = 12345
        returncode = None

        def __init__(self, command, **kwargs):
            calls.append((command, kwargs))

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            self.returncode = 0

    monkeypatch.setattr(crossover.subprocess, "Popen", Process)
    if pilot:
        args.append("--pilot")
    if reverse:
        args.append("--reverse")
    assert crossover.main(args) == 0
    pairs = ["bagnet-street", "airnet-vtest", "airnet-street", "bagnet-vtest"]
    if reverse:
        pairs.reverse()
    session = json.loads((output / "session.json").read_text())
    assert session["completed"] == session["pair_order"] == pairs
    for name, (command, kwargs) in zip(pairs, calls, strict=True):
        assert command[:7] == ["taskset", "-c", "0-3", crossover.sys.executable, "-u", "-m", "ab.bot.replay_benchmark"]
        assert command[command.index("--output") + 1] == str(output / name / "replay")
        assert command[command.index("--threads") + 1] == "4"
        assert command[command.index("--first-scored-frame") + 1] == "121"
        assert "/openvino/bin/python" in command
        assert ("--pilot" in command) == pilot
        assert kwargs["start_new_session"]
        assert kwargs["env"]["NVIDIA_TF32_OVERRIDE"] == "0"
        assert kwargs["env"]["ROS_DOMAIN_ID"] == "130"
        assert kwargs["env"]["ROS_LOCALHOST_ONLY"] == "1"
        assert kwargs["env"]["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp"
        assert len((output / name / "gpu-state.jsonl").read_text().splitlines()) == 2
    assert crossover.main(args) != 0
    assert len(calls) == 4


def test_changed_input_blocks_every_pair(study, monkeypatch):
    args, output = study
    (crossover.ROOT / "_work/onnx/cifar-10/AirNet.preprocess.json").write_text("different")
    monkeypatch.setattr(crossover.subprocess, "Popen", lambda *a, **kw: pytest.fail("launched replay"))
    assert crossover.main(args) != 0
    assert not output.exists()


def test_busy_preflight_stops_before_launch_and_keeps_membership_only(study, monkeypatch):
    args, output = study
    monkeypatch.setattr(crossover.subprocess, "Popen", lambda *a, **kw: pytest.fail("launched replay"))
    monkeypatch.setattr(crossover, "gpu_query", lambda key: ["99999"] if "apps" in key else ["GPU"])
    monkeypatch.setattr(crossover.os, "getsid", lambda pid: 98765)
    assert crossover.main(args) != 0
    sample = json.loads((output / "bagnet-street/gpu-state.jsonl").read_text())
    assert sample["compute_processes"] == [{"campaign_process": False}]
    assert not json.loads((output / "session.json").read_text())["completed"]


def test_process_disappears_during_monitoring(monkeypatch):
    def getsid(pid):
        if pid == 9:
            raise ProcessLookupError
        return 2

    monkeypatch.setattr(crossover.os, "getsid", getsid)
    monkeypatch.setattr(crossover, "gpu_query", lambda key: ["5", "9"] if "apps" in key else ["GPU"])
    stream = io.StringIO()
    with pytest.raises(RuntimeError, match="unidentified"):
        crossover.check_gpu(stream, 2)
    assert json.loads(stream.getvalue())["compute_processes"] == [
        {"campaign_process": True}, {"campaign_process": None},
    ]


def test_monitor_failure_interrupts_running_replay(study, monkeypatch):
    args, output = study
    queries = iter((["GPU"], [], ["GPU"]))
    signals = []

    def query(key):
        result = next(queries, None)
        if result is None:
            raise OSError("monitor unavailable")
        return result

    class Process:
        pid = 12

        def poll(self):
            return None

        def wait(self, timeout):
            return 1

    monkeypatch.setattr(crossover, "gpu_query", query)
    monkeypatch.setattr(crossover.subprocess, "Popen", lambda *a, **kw: Process())
    monkeypatch.setattr(crossover.os, "killpg", lambda *args: signals.append(args))
    assert crossover.main(args) != 0
    assert signals == [(12, signal.SIGINT)]
    samples = (output / "bagnet-street/gpu-state.jsonl").read_text().splitlines()
    assert json.loads(samples[1])["error"] == "OSError"
