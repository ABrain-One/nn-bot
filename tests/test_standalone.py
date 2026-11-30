import json

import pytest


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
