import json
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(("mode", "provider"), [
    ("tensorrt", "TensorrtExecutionProvider"),
    ("openvino", "OpenVINOExecutionProvider"),
])
def test_accelerated_modes_require_the_requested_provider(tmp_path, monkeypatch, mode, provider):
    from ab.bot.inference import InferenceEngine

    session = Mock()
    session.get_providers.return_value = [provider, "CPUExecutionProvider"]
    session.get_inputs.return_value = [Mock()]
    create_session = Mock(return_value=session)
    monkeypatch.setattr("ab.bot.inference.ort.InferenceSession", create_session)
    model_path = tmp_path / "model.onnx"
    InferenceEngine(
        model_path, onnx_execution_mode=mode, providers=[provider], onnx_num_threads=2,
    )
    kwargs = create_session.call_args.kwargs
    assert kwargs["sess_options"].get_session_config_entry("session.disable_cpu_ep_fallback") == "1"
    session.disable_fallback.assert_called_once_with()
    if mode == "openvino":
        name, options = kwargs["providers"][0]
        assert name == provider
        assert options["device_type"] == "CPU"
        assert json.loads(options["load_config"])["CPU"] == {
            "INFERENCE_PRECISION_HINT": "f32",
            "INFERENCE_NUM_THREADS": 2,
        }
    else:
        assert kwargs["providers"] == [provider]

    session.get_providers.return_value = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match=f"requested {provider}"):
        InferenceEngine(
            model_path, onnx_execution_mode=mode, providers=[provider], onnx_num_threads=2,
        )


@pytest.mark.parametrize(("requested", "override", "effective"), [
    (True, None, True),
    (False, None, False),
    (True, "0", False),
])
def test_cuda_tf32_reports_the_effective_setting(tmp_path, monkeypatch, requested, override, effective):
    from ab.bot.inference import InferenceEngine

    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    if override is not None:
        monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", override)
    provider = "CUDAExecutionProvider"
    options = {"use_tf32": str(int(requested))}
    session = Mock()
    session.get_providers.return_value = [provider, "CPUExecutionProvider"]
    session.get_provider_options.return_value = {provider: options}
    session.get_inputs.return_value = [Mock()]
    create_session = Mock(return_value=session)
    monkeypatch.setattr("ab.bot.inference.ort.InferenceSession", create_session)
    engine = InferenceEngine(
        tmp_path / "model.onnx", onnx_execution_mode="cuda", providers=[provider],
        onnx_num_threads=2, cuda_tf32=requested,
    )
    assert create_session.call_args.kwargs["providers"] == [(provider, options)]
    assert engine.cuda_tf32 is effective


def test_standalone_reports_only_measured_frames(tmp_path, capsys, monkeypatch):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    from ab.bot.standalone import main

    monkeypatch.setattr("ab.bot.standalone.sample_cpu_frequencies", lambda: None)
    model_path = tmp_path / "identity.onnx"
    shape = [1, 3, 4, 4]
    graph = helper.make_graph(
        [helper.make_node("Identity", ["image"], ["result"])],
        "standalone_replay",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, model_path)
    manifest_path = model_path.with_suffix(".preprocess.json")
    manifest_path.write_text(json.dumps({
        "version": 1,
        "operations": [
            {"type": "resize", "size": [4, 4], "mode": "exact"},
            {"type": "to_tensor"},
        ],
    }))

    assert main([
        "--model", str(model_path), "--width", "8", "--height", "8",
        "--warmup-runs", "2", "--iterations", "3", "--frame-rate-hz", "100",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["measurement_mode"] == "standalone"
    assert report["cpu_scaling_governor"] is None
    assert report["onnxruntime_active_providers"] == ["CPUExecutionProvider"]
    assert report["preprocessing_manifest"] == str(manifest_path)
    assert report["output_shape"] == shape
    assert report["nonfinite_outputs"] == 0
    assert (report["first_frame"], report["last_frame"]) == (3, 5)
    inference = report["onnxruntime_latency_ns"]["samples"]
    frame = report["frame_to_result_latency_ns"]["samples"]
    scheduled = report["scheduled_to_result_latency_ns"]["samples"]
    assert len(inference) == len(frame) == len(scheduled) == 3
    for ort_ns, frame_ns, scheduled_ns in zip(inference, frame, scheduled, strict=True):
        assert 0 < ort_ns <= frame_ns <= scheduled_ns
