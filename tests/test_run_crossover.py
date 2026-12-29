import hashlib
import io
import json
import signal
from unittest.mock import Mock

import pytest

from scripts import run_crossover as crossover


class FakeReplay:
    pid = 12
    returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        self.returncode = 0


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(crossover, "ROOT", tmp_path)
    monkeypatch.setenv("ROS_DISTRO", "humble")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    launch = Mock(side_effect=lambda *args, **kwargs: FakeReplay())
    monkeypatch.setattr(crossover.subprocess, "Popen", launch)
    monkeypatch.setattr(crossover.os, "killpg", Mock())
    monkeypatch.setattr(crossover, "gpu_query", lambda key: ["GPU"] if key.startswith("--query-gpu") else [])

    def fingerprint(name):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    vtest = fingerprint("_work/delivery-under-load/vtest.avi")
    street = fingerprint("_work/delivery-under-load/street-traffic/street-traffic-768x576.avi")
    for model in ("AirNet", "BagNet"):
        report = tmp_path / "stats" / model / "backend-parity/tf32-disabled.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({
            "inputs": {
                "model": fingerprint(f"_work/onnx/cifar-10/{model}.onnx"),
                "preprocessing": fingerprint(f"_work/onnx/cifar-10/{model}.preprocess.json"),
                "video_vtest": vtest, "video_street-traffic-768x576": street,
            },
            "protocol": {"architecture": model, "nvidia_tf32_override": "0"},
            "backends": {provider: {"passed": True} for provider in crossover.PROVIDERS},
        }))
    output = tmp_path / "out"
    args = ["--output", str(output), "--domain", "130", "--openvino-python", "/openvino/bin/python"]
    return args, output, launch


@pytest.mark.parametrize("flags", [[], ["--pilot"], ["--reverse"], ["--pilot", "--reverse"]])
def test_runs_serial_pairs_in_the_prescribed_environment(study, flags):
    args, output, launch = study
    args.extend(flags)
    assert crossover.main(args) == 0
    pairs = ["bagnet-street", "airnet-vtest", "airnet-street", "bagnet-vtest"]
    if "--reverse" in flags:
        pairs.reverse()
    session = json.loads((output / "session.json").read_text())
    assert session["completed"] == session["pair_order"] == pairs
    for name, call in zip(pairs, launch.call_args_list, strict=True):
        command = call.args[0]
        assert command[:4] == ["taskset", "-c", "0-3", crossover.sys.executable]
        assert command[4:7] == ["-u", "-m", "ab.bot.replay_benchmark"]
        assert command[command.index("--output") + 1] == str(output / name / "replay")
        assert command[command.index("--threads") + 1] == "4"
        assert command[command.index("--first-scored-frame") + 1] == "121"
        assert "/openvino/bin/python" in command
        assert ("--pilot" in command) == ("--pilot" in flags)
        assert call.kwargs["start_new_session"]
        env = call.kwargs["env"]
        assert env["NVIDIA_TF32_OVERRIDE"] == "0"
        assert env["ROS_DOMAIN_ID"] == "130"
        assert env["ROS_LOCALHOST_ONLY"] == "1"
        assert env["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp"
        assert len((output / name / "gpu-state.jsonl").read_text().splitlines()) == 2
    assert crossover.main(args) != 0
    assert launch.call_count == 4


def test_changed_input_blocks_every_pair(study):
    args, output, launch = study
    (crossover.ROOT / "_work/onnx/cifar-10/AirNet.preprocess.json").write_text("different")
    assert crossover.main(args) != 0
    launch.assert_not_called()
    assert not output.exists()


def test_busy_preflight_stops_before_launch_and_keeps_membership_only(study, monkeypatch):
    args, output, launch = study
    monkeypatch.setattr(crossover, "gpu_query", lambda key: ["99999"] if "apps" in key else ["GPU"])
    monkeypatch.setattr(crossover.os, "getsid", lambda pid: 98765)
    assert crossover.main(args) != 0
    launch.assert_not_called()
    sample = json.loads((output / "bagnet-street/gpu-state.jsonl").read_text())
    assert sample["compute_processes"] == [{"campaign_process": False}]
    assert not json.loads((output / "session.json").read_text())["completed"]


def test_process_disappears_during_monitoring(monkeypatch):
    monkeypatch.setattr(crossover.os, "getsid", Mock(side_effect=[2, ProcessLookupError]))
    monkeypatch.setattr(crossover, "gpu_query", lambda key: ["5", "9"] if "apps" in key else ["GPU"])
    stream = io.StringIO()
    with pytest.raises(RuntimeError, match="unidentified"):
        crossover.check_gpu(stream, 2)
    assert json.loads(stream.getvalue())["compute_processes"] == [
        {"campaign_process": True}, {"campaign_process": None},
    ]


def test_monitor_failure_interrupts_running_replay(study, monkeypatch):
    args, output, _ = study
    monkeypatch.setattr(crossover, "gpu_query", Mock(side_effect=[["GPU"], [], ["GPU"], OSError]))
    assert crossover.main(args) != 0
    crossover.os.killpg.assert_called_once_with(FakeReplay.pid, signal.SIGINT)
    samples = (output / "bagnet-street/gpu-state.jsonl").read_text().splitlines()
    assert json.loads(samples[1])["error"] == "OSError"
