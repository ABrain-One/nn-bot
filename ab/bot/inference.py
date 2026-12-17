"""ONNX inference and image processing shared by the ROS node and replay CLI."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from ab.bot.runtime import (
    ONNX_PROVIDER_BY_MODE,
    load_preprocessing_manifest,
    preprocess_image,
    process_model_output,
    resolve_onnx_providers,
)


def model_preprocessing(model_path, manifest_path=None):
    """Load the manifest from the supplied path or next to the model."""
    if manifest_path is None:
        manifest_path = model_path.with_suffix(".preprocess.json")
        if not manifest_path.is_file():
            return None, None
    elif not manifest_path.is_file():
        raise FileNotFoundError(f"Preprocessing manifest not found: {manifest_path}")
    manifest = load_preprocessing_manifest(manifest_path)
    if manifest.get("model") not in (None, model_path.stem):
        raise ValueError(
            f"Preprocessing manifest model {manifest['model']!r} "
            f"does not match ONNX model {model_path.stem!r}"
        )
    return manifest, manifest_path


def prepare_onnx_providers(mode, configured_providers=None):
    providers = resolve_onnx_providers(
        mode, ort.get_available_providers(), configured_providers=configured_providers
    )
    gpu_providers = {"CUDAExecutionProvider", "TensorrtExecutionProvider"}
    if gpu_providers.intersection(providers) and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    return providers


class InferenceEngine:
    def __init__(
        self,
        model_path: Path,
        *,
        onnx_execution_mode,
        providers,
        onnx_num_threads,
        preprocessing_manifest=None,
        input_scale=1.0 / 255.0,
        input_mean=None,
        input_std=None,
        output_normalization="none",
        allow_spinning=False,
        cuda_io_binding=False,
        cuda_tf32=None,
        profile_prefix=None,
    ):
        self.operations = (
            preprocessing_manifest["operations"]
            if preprocessing_manifest is not None
            else None
        )
        self.input_scale = input_scale
        self.input_mean = input_mean
        self.input_std = input_std
        self.output_normalization = output_normalization
        session_options = ort.SessionOptions()
        if profile_prefix is not None:
            session_options.enable_profiling = True
            session_options.profile_file_prefix = str(profile_prefix)
        expected_provider = ONNX_PROVIDER_BY_MODE.get(onnx_execution_mode)
        if cuda_tf32 is not None and onnx_execution_mode != "cuda":
            raise ValueError("cuda_tf32 requires onnx_execution_mode=cuda")
        if expected_provider and expected_provider != "CPUExecutionProvider":
            session_options.add_session_config_entry(
                "session.disable_cpu_ep_fallback", "1"
            )
        if onnx_execution_mode == "tensorrt":
            # NN-Bot runs one image at a time. Fix the export's batch axis so
            # TensorRT can build the engine before the camera starts sending frames.
            session_options.add_free_dimension_override_by_name("batch", 1)
        if onnx_num_threads > 0:
            session_options.intra_op_num_threads = onnx_num_threads
            session_options.inter_op_num_threads = 1
        session_options.add_session_config_entry(
            "session.disable_spinning",
            "0" if allow_spinning else "1",
        )
        self.cuda_stream = None
        session_providers = [expected_provider] if expected_provider else providers
        cuda_options = {}
        if cuda_tf32 is not None:
            cuda_options["use_tf32"] = str(int(cuda_tf32))
        if onnx_execution_mode == "openvino":
            cpu_options = {"INFERENCE_PRECISION_HINT": "f32"}
            if onnx_num_threads > 0:
                cpu_options["INFERENCE_NUM_THREADS"] = onnx_num_threads
            session_providers = [(expected_provider, {
                "device_type": "CPU",
                "load_config": json.dumps({"CPU": cpu_options}),
            })]
        if cuda_io_binding:
            if onnx_execution_mode != "cuda":
                raise ValueError("cuda_io_binding requires onnx_execution_mode=cuda")
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("cuda_io_binding requires CUDA-enabled PyTorch")
            self.cuda_device_id = torch.cuda.current_device()
            self.cuda_stream = torch.cuda.Stream(device=self.cuda_device_id)
            self.cuda_start = torch.cuda.Event(enable_timing=True)
            self.cuda_end = torch.cuda.Event(enable_timing=True)
            cuda_options.update({
                "device_id": self.cuda_device_id,
                "user_compute_stream": str(self.cuda_stream.cuda_stream),
            })
        if cuda_options:
            session_providers = [(expected_provider, cuda_options)]
        self.session = ort.InferenceSession(
            str(model_path), sess_options=session_options, providers=session_providers
        )
        active_providers = self.session.get_providers()
        if expected_provider and active_providers[:1] != [expected_provider]:
            raise RuntimeError(
                f"Strict ONNX {onnx_execution_mode.upper()} mode requested "
                f"{expected_provider}, but the session activated {active_providers}"
            )
        if expected_provider and expected_provider != "CPUExecutionProvider":
            self.session.disable_fallback()
        self.cuda_tf32 = None
        if onnx_execution_mode == "cuda":
            configured_tf32 = self.session.get_provider_options().get(expected_provider, {}).get("use_tf32")
            if cuda_tf32 is not None and configured_tf32 != cuda_options["use_tf32"]:
                raise RuntimeError(f"CUDA did not apply use_tf32={cuda_options['use_tf32']}")
            if configured_tf32 in ("0", "1"):
                self.cuda_tf32 = configured_tf32 == "1" and os.getenv("NVIDIA_TF32_OVERRIDE") != "0"
        self.model_input = self.session.get_inputs()[0]
        self.cuda_device_input = None
        self.cuda_input_signature = None
        if cuda_io_binding:
            self.cuda_binding = self.session.io_binding()
            self.cuda_run_options = ort.RunOptions()
            self.cuda_run_options.add_run_config_entry(
                "disable_synchronize_execution_providers", "1"
            )
            model_outputs = self.session.get_outputs()
            self.cuda_output_names = [output.name for output in model_outputs]
            self.cuda_dynamic_outputs = any(
                output.shape is None
                or any(not isinstance(dimension, int) for dimension in output.shape)
                for output in model_outputs
            )
            for name in self.cuda_output_names:
                self.cuda_binding.bind_output(name, "cuda", self.cuda_device_id)

        if self.operations is not None:
            # Check the model input shape with a dummy image before processing frames.
            self.prepare_image(np.zeros((1, 1, 3), dtype=np.uint8))

    def prepare_image(self, image):
        return preprocess_image(
            image,
            self.model_input.shape,
            self.input_scale,
            self.input_mean,
            self.input_std,
            operations=self.operations,
        )

    def run_image(self, image):
        tensor = self.prepare_image(image)
        outputs, elapsed_ns, cuda_timings = self.run_tensor(tensor)
        output = process_model_output(outputs[0], self.output_normalization)
        return output, tensor.shape, elapsed_ns, cuda_timings

    def run_tensor(self, model_tensor):
        started_ns = perf_counter_ns()
        if self.cuda_stream is None:
            outputs = self.session.run(None, {self.model_input.name: model_tensor})
            return outputs, perf_counter_ns() - started_ns, None

        host_input = np.ascontiguousarray(model_tensor)
        signature = (host_input.shape, host_input.dtype)
        if signature == self.cuda_input_signature:
            self.cuda_device_input.update_inplace(host_input)
        else:
            device_input = ort.OrtValue.ortvalue_from_numpy(
                host_input, "cuda", self.cuda_device_id
            )
            self.cuda_binding.bind_ortvalue_input(self.model_input.name, device_input)
            self.cuda_device_input = device_input
            self.cuda_input_signature = signature
        if self.cuda_dynamic_outputs:
            # Rebind outputs so ONNX Runtime can allocate for the new shape.
            self.cuda_binding.clear_binding_outputs()
            for name in self.cuda_output_names:
                self.cuda_binding.bind_output(name, "cuda", self.cuda_device_id)
        self.cuda_binding.synchronize_inputs()
        uploaded_ns = perf_counter_ns()
        self.cuda_start.record(self.cuda_stream)
        try:
            self.session.run_with_iobinding(self.cuda_binding, self.cuda_run_options)
        finally:
            self.cuda_end.record(self.cuda_stream)
            self.cuda_end.synchronize()
        cuda_elapsed_ns = round(self.cuda_start.elapsed_time(self.cuda_end) * 1_000_000)
        download_started_ns = perf_counter_ns()
        outputs = self.cuda_binding.copy_outputs_to_cpu()
        finished_ns = perf_counter_ns()
        cuda_timings = (
            uploaded_ns - started_ns,
            cuda_elapsed_ns,
            finished_ns - download_started_ns,
        )
        return outputs, finished_ns - started_ns, cuda_timings
