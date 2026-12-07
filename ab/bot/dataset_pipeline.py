"""Export NN-Dataset classifiers to ONNX and benchmark them with ROS 2."""

import argparse
import ast
import csv
import datetime
import gc
import hashlib
import importlib
import inspect
import json
import math
import os
import platform
import pkgutil
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic, perf_counter_ns

import numpy as np

from ab.bot.runtime import (
    CAMERA_DATA_TIMEOUT_EXIT_CODE,
    ONNX_EXECUTION_MODES,
    ONNX_PROVIDER_BY_MODE,
    ONNX_PROVIDER_STATUS_BY_MODE,
    PREPROCESSING_MANIFEST_VERSION,
    TENSORRT_STARTUP_TIMEOUT_SECONDS,
    assess_gpu_load,
    dropped_frames_within_tolerance,
    get_cpu_affinity,
    measurement_condition_warnings,
    sample_cpu_frequencies,
    sample_gpus,
    sample_system,
    sample_temperatures,
    set_cpu_affinity,
    timing_stats,
)


CHECKPOINT_REPOSITORY = "NN-Dataset/checkpoints-epoch-50"


def infer_shapes(dataset, transform):
    match = re.search(r"(?:echo|norm)_(\d+)", transform or "")
    if not match:
        match = re.search(r"\b(64|96|128|160|192|224|256|288|299|331|384|512)\b", transform or "")

    if match:
        size = int(match.group(1))
        input_shape = (1, 3, size, size)
    elif dataset == "mnist":
        input_shape = (1, 1, 28, 28)
    elif dataset == "imagenette":
        input_shape = (1, 3, 160, 160)
    else:
        input_shape = (1, 3, 32, 32)

    return input_shape, (100 if dataset == "cifar-100" else 10,)


def _dataset_normalization(dataset):
    if dataset == "cifar-10":
        return [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
    if dataset == "cifar-100":
        return [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
    if dataset == "mnist":
        return [0.1307], [0.3081]
    if dataset == "imagenette":
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return [], []


def _build_preprocessing_manifest(
    model_row, input_scale=1.0 / 255.0, input_mean=None, input_std=None
):
    """Convert an NN-Dataset inference transform to a preprocessing manifest."""
    dataset = model_row["dataset"]
    transform_name = model_row.get("prm", {}).get("transform")
    if not transform_name:
        raise ValueError(f"NN-Dataset metadata has no transform for {model_row['nn']}")

    module = importlib.import_module(f"ab.nn.transform.{transform_name}")
    if not hasattr(module, "transform"):
        raise RuntimeError(f"NN-Dataset transform {transform_name!r} has no transform function")
    default_mean, default_std = _dataset_normalization(dataset)
    if not default_mean or not default_std:
        raise ValueError(f"No normalization metadata is available for dataset {dataset!r}")
    transform = module.transform((tuple(default_mean), tuple(default_std)))
    transforms = getattr(transform, "transforms", None)
    if transforms is None:
        raise ValueError(f"NN-Dataset transform {transform_name!r} is not a Compose transform")

    operations = []
    omitted_augmentations = []
    has_normalize = False
    for operation in transforms:
        operation_name = type(operation).__name__
        if operation_name == "RandomHorizontalFlip":
            omitted_augmentations.append(operation_name)
        elif operation_name == "Resize":
            size = operation.size
            resize = {
                "type": "resize",
                "size": list(size) if isinstance(size, (tuple, list)) else int(size),
                "mode": "shorter" if isinstance(size, int) else "exact",
                "interpolation": operation.interpolation.name.lower(),
            }
            operations.append(resize)
        elif operation_name == "CenterCrop":
            size = operation.size
            operations.append(
                {
                    "type": "center_crop",
                    "size": list(size) if isinstance(size, (tuple, list)) else int(size),
                }
            )
        elif operation_name == "Grayscale":
            operations.append({"type": "grayscale"})
        elif operation_name == "ToTensor":
            operations.append({"type": "to_tensor", "scale": float(input_scale)})
        elif operation_name == "Normalize":
            mean = input_mean if input_mean is not None else list(operation.mean)
            std = input_std if input_std is not None else list(operation.std)
            operations.append(
                {"type": "normalize", "mean": list(mean), "std": list(std)}
            )
            has_normalize = True
        else:
            raise ValueError(
                f"NN-Dataset transform {transform_name!r} contains unsupported "
                f"operation {operation_name!r}; provide a supported deterministic transform"
            )

    if dataset == "mnist" and not any(op["type"] == "grayscale" for op in operations):
        operations.insert(0, {"type": "grayscale"})
    if not any(op["type"] == "to_tensor" for op in operations):
        raise ValueError(f"NN-Dataset transform {transform_name!r} has no ToTensor operation")

    if input_mean is not None and input_std is not None and not has_normalize:
        operations.append(
            {"type": "normalize", "mean": list(input_mean), "std": list(input_std)}
        )

    input_shape, _ = infer_shapes(dataset, transform_name)
    if not any(op["type"] in {"resize", "center_crop"} for op in operations):
        operations.insert(
            next(index for index, op in enumerate(operations) if op["type"] == "to_tensor"),
            {
                "type": "resize",
                "size": [input_shape[2], input_shape[3]],
                "mode": "exact",
                "interpolation": "bilinear",
            },
        )

    return {
        "version": PREPROCESSING_MANIFEST_VERSION,
        "model": model_row["nn"],
        "dataset": dataset,
        "transform": transform_name,
        "color_mode": "grayscale" if dataset == "mnist" else "RGB",
        "omitted_training_augmentations": omitted_augmentations,
        "operations": operations,
    }


def _load_dataset_dependencies():
    try:
        import torch
        import onnx
        from huggingface_hub import hf_hub_download, list_repo_files
        import ab.nn.nn as architectures
    except ImportError as error:
        raise RuntimeError(
            "Dataset runs need NN-Dataset, PyTorch, ONNX, and huggingface_hub. "
            "Install requirements-dataset.txt and NN-Dataset first."
        ) from error
    return torch, onnx, hf_hub_download, list_repo_files, architectures


def discover_models(dataset, selected_model=None):
    _, _, hf_hub_download, list_repo_files, architectures = _load_dataset_dependencies()
    architecture_names = {
        module.name
        for module in pkgutil.iter_modules(architectures.__path__)
        if not module.ispkg
    }
    checkpoint_names = {
        Path(name).stem
        for name in list_repo_files(CHECKPOINT_REPOSITORY)
        if name.endswith(".pth") and "/" not in name
    }
    available = sorted(architecture_names & checkpoint_names)
    if selected_model is not None:
        if selected_model not in architecture_names:
            raise ValueError(f"No NN-Dataset architecture module named {selected_model!r}")
        if selected_model not in checkpoint_names:
            raise ValueError(f"No epoch-50 checkpoint for {selected_model!r}")
        available = [selected_model]
    if not available:
        raise RuntimeError("No NN-Dataset architectures have matching epoch-50 checkpoints")

    cache_dir = Path("_work") / "huggingface"
    metadata_path = hf_hub_download(
        repo_id=CHECKPOINT_REPOSITORY,
        filename="all_models.json",
        cache_dir=str(cache_dir),
    )
    with open(metadata_path, encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    models = []
    for name in available:
        entry = metadata.get(name, {}) or {}
        prm = entry.get("prm", {}) if isinstance(entry, dict) else {}
        if isinstance(prm, str):
            try:
                prm = ast.literal_eval(prm)
            except (ValueError, SyntaxError):
                prm = {}
        models.append(
            {
                "nn": name,
                "task": "img-classification",
                "dataset": dataset,
                "metric": "accuracy",
                "training_accuracy": entry.get("accuracy") if isinstance(entry, dict) else None,
                "checkpoint_repository": CHECKPOINT_REPOSITORY,
                "checkpoint_epoch": 50,
                "prm": prm or {},
            }
        )
    return models, hf_hub_download


def _load_torch_model(model_row, hf_hub_download, device):
    import torch

    model_name = model_row["nn"]
    dataset = model_row["dataset"]
    prm = model_row["prm"]
    input_shape, output_shape = infer_shapes(dataset, prm.get("transform", ""))
    module = importlib.import_module(f"ab.nn.nn.{model_name}")
    if not hasattr(module, "Net"):
        raise RuntimeError(f"NN-Dataset module {model_name} does not define Net")

    model = module.Net(input_shape, output_shape, prm, device)
    checkpoint_path = hf_hub_download(
        repo_id=CHECKPOINT_REPOSITORY,
        filename=f"{model_name}.pth",
        cache_dir=str(Path("_work") / "huggingface"),
    )
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    if hasattr(model, "device"):
        model.device = device
    return torch, model, input_shape


def _replace_adaptive_avg_pools(model, torch):
    class ExportableAdaptiveAvgPool2d(torch.nn.Module):
        def __init__(self, output_size):
            super().__init__()
            if isinstance(output_size, int):
                output_size = (output_size, output_size)
            self.output_size = output_size

        def forward(self, tensor):
            input_height, input_width = tensor.shape[-2:]
            output_height = self.output_size[0] or input_height
            output_width = self.output_size[1] or input_width
            rows = []
            for row in range(output_height):
                start_height = row * input_height // output_height
                end_height = (
                    (row + 1) * input_height + output_height - 1
                ) // output_height
                columns = []
                for column in range(output_width):
                    start_width = column * input_width // output_width
                    end_width = (
                        (column + 1) * input_width + output_width - 1
                    ) // output_width
                    region = tensor[
                        ..., start_height:end_height, start_width:end_width
                    ]
                    columns.append(region.mean(dim=(-2, -1), keepdim=True))
                rows.append(torch.cat(columns, dim=-1))
            return torch.cat(rows, dim=-2)

    for name, child in model.named_children():
        if isinstance(child, torch.nn.AdaptiveAvgPool2d):
            setattr(
                model,
                name,
                ExportableAdaptiveAvgPool2d(child.output_size),
            )
        else:
            _replace_adaptive_avg_pools(child, torch)


def export_model(model_row, output_path, hf_hub_download, *, preserve_batchnorm=False):
    import torch
    import onnx

    output_path = Path(output_path)
    torch, model, input_shape = _load_torch_model(model_row, hf_hub_download, torch.device("cpu"))

    _replace_adaptive_avg_pools(model, torch)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_options = {
        "opset_version": 17,
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {"input": {0: "batch"}, "output": {0: "batch"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_options["dynamo"] = False
    if preserve_batchnorm:
        export_options["do_constant_folding"] = False
    torch.onnx.export(model, torch.randn(input_shape), str(output_path), **export_options)
    onnx.checker.check_model(onnx.load(str(output_path)))
    return output_path


def _snapshot(phase):
    return {
        "phase": phase,
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "sys": sample_system(),
        "gpus": sample_gpus(),
    }


def _model_output(output):
    if isinstance(output, dict):
        output = next(iter(output.values()))
    elif isinstance(output, (tuple, list)):
        output = output[0]
    return output


def _dataset_sample(model_row):
    import torch
    from ab.nn.util.Loader import load_dataset
    from ab.nn.util.Util import first_tensor

    task = model_row.get("task", "img-classification")
    dataset = model_row["dataset"]
    prm = model_row["prm"]
    transform = prm.get("transform")
    if not transform:
        raise ValueError(f"NN-Dataset metadata has no transform for {model_row['nn']}")
    num_workers = int(prm.get("num_workers", 1))
    _, _, train_set, _ = load_dataset(task, dataset, transform)
    sample = first_tensor(train_set, num_workers=num_workers)
    if sample is None:
        raise RuntimeError(f"NN-Dataset returned no sample for {task}/{dataset}/{transform}")
    return sample.detach().to(device="cpu", dtype=torch.float32)


def profile_model(
    model_row,
    onnx_path,
    hf_hub_download,
    iterations=500,
    warmup_runs=10,
    input_tensor=None,
    gpu_utilization_limit=20.0,
    gpu_memory_limit_percent=20.0,
    gpu_busy_policy="warn",
    cpu_affinity=None,
    onnx_num_threads=1,
):
    """Profile one transformed NN-Dataset sample on PyTorch CPU and CUDA."""
    import torch
    import onnxruntime as ort

    if cpu_affinity is not None and cpu_affinity >= 0:
        set_cpu_affinity(cpu_affinity)

    cpu_device = torch.device("cpu")
    torch, cpu_model, input_shape = _load_torch_model(model_row, hf_hub_download, cpu_device)
    if input_tensor is None:
        cpu_input = _dataset_sample(model_row)
        input_source = "first transformed NN-Dataset training sample"
    else:
        cpu_input = input_tensor.detach().to(device="cpu", dtype=torch.float32)
        input_source = "explicit profiler validation tensor"
    if tuple(cpu_input.shape) != tuple(input_shape):
        raise ValueError(
            f"NN-Dataset sample shape {tuple(cpu_input.shape)} does not match model input {input_shape}"
        )
    dataset = model_row["dataset"]

    timeline = [_snapshot("before_eval")]
    cpu_runs = []
    with torch.inference_mode():
        for _ in range(warmup_runs):
            _model_output(cpu_model(cpu_input))
        for _ in range(iterations):
            started = perf_counter_ns()
            cpu_output = _model_output(cpu_model(cpu_input))
            cpu_runs.append(perf_counter_ns() - started)
    cpu_output = cpu_output.detach().cpu()
    cpu_finite = bool(torch.isfinite(cpu_output).all().item())
    after_cpu_snapshot = _snapshot("after_cpu")
    timeline.append(after_cpu_snapshot)
    gpu_preflight_snapshot = after_cpu_snapshot.get("gpus")
    gpu_preflight = assess_gpu_load(
        gpu_preflight_snapshot,
        utilization_limit=gpu_utilization_limit,
        memory_limit_percent=gpu_memory_limit_percent,
    )

    gpu_runs = []
    gpu_error = None
    gpu_output = None
    gpu_name = None
    torch_peak_gpu_allocated_mb = None
    if gpu_preflight["busy"] and gpu_busy_policy == "fail":
        gpu_error = "GPU load exceeded configured limits; CUDA profiling skipped by policy"
    elif torch.cuda.is_available():
        try:
            gpu_device = torch.device("cuda:0")
            gpu_name = torch.cuda.get_device_name(gpu_device)
            gpu_model = type(cpu_model)(
                input_shape,
                (100 if dataset == "cifar-100" else 10,),
                model_row["prm"],
                gpu_device,
            )
            gpu_model.load_state_dict(cpu_model.state_dict(), strict=True)
            gpu_model.eval().to(gpu_device)
            if hasattr(gpu_model, "device"):
                gpu_model.device = gpu_device
            gpu_input = cpu_input.to(gpu_device)
            torch.cuda.reset_peak_memory_stats(gpu_device)
            with torch.inference_mode():
                for _ in range(warmup_runs):
                    _model_output(gpu_model(gpu_input))
                torch.cuda.synchronize(gpu_device)
                for _ in range(iterations):
                    started = torch.cuda.Event(enable_timing=True)
                    finished = torch.cuda.Event(enable_timing=True)
                    started.record()
                    gpu_output = _model_output(gpu_model(gpu_input))
                    finished.record()
                    finished.synchronize()
                    gpu_runs.append(int(round(started.elapsed_time(finished) * 1_000_000)))
            gpu_output = gpu_output.detach().cpu()
            torch_peak_gpu_allocated_mb = torch.cuda.max_memory_allocated(gpu_device) / (1024 * 1024)
        except Exception as error:
            gpu_error = f"{type(error).__name__}: {error}"
            gpu_runs = []
            gpu_output = None
        finally:
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    else:
        gpu_error = "CUDA is not available to PyTorch"
    timeline.append(_snapshot("after_gpu"))

    cpu_stats = timing_stats(cpu_runs)
    gpu_stats = timing_stats(gpu_runs) if gpu_runs else None
    gpu_finite = bool(torch.isfinite(gpu_output).all().item()) if gpu_output is not None else None
    cpu_gpu_match = None
    cpu_gpu_max_abs_error = None
    cpu_gpu_top1_match = None
    if gpu_output is not None:
        cpu_gpu_max_abs_error = float(torch.max(torch.abs(cpu_output - gpu_output)).item())
        cpu_gpu_match = bool(torch.allclose(cpu_output, gpu_output, rtol=1e-2, atol=2e-3))
        if cpu_output.ndim >= 2 and cpu_output.shape[0] == 1:
            cpu_gpu_top1_match = bool(
                torch.equal(cpu_output.flatten(1).argmax(1), gpu_output.flatten(1).argmax(1))
            )

    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            f"ONNX Runtime CPU provider is unavailable: {ort.get_available_providers()}"
        )
    session_options = ort.SessionOptions()
    if onnx_num_threads > 0:
        session_options.intra_op_num_threads = onnx_num_threads
        session_options.inter_op_num_threads = 1
    onnx_session = ort.InferenceSession(
        str(onnx_path), sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    onnx_input_name = onnx_session.get_inputs()[0].name
    onnx_output = onnx_session.run(
        None, {onnx_input_name: cpu_input.detach().cpu().numpy()}
    )[0]
    cpu_output_array = cpu_output.numpy()
    onnx_max_abs_error = float(np.max(np.abs(cpu_output_array - onnx_output)))
    pytorch_onnx_match = bool(np.allclose(cpu_output_array, onnx_output, rtol=1e-3, atol=1e-4))
    gpu_onnx_max_abs_error = (
        float(np.max(np.abs(gpu_output.numpy() - onnx_output)))
        if gpu_output is not None
        else None
    )
    gpu_onnx_match = (
        bool(np.allclose(gpu_output.numpy(), onnx_output, rtol=1e-3, atol=1e-4))
        if gpu_output is not None
        else None
    )

    successful = {"CPU": cpu_stats["avg"]}
    if gpu_stats:
        successful["GPU"] = gpu_stats["avg"]
    fastest = min(successful, key=successful.get)
    gpu_snapshots = [gpu for item in timeline for gpu in (item.get("gpus") or [])]
    system_snapshots = [item["sys"] for item in timeline if item.get("sys")]
    cpu_util = [item.get("cpu_percent") for item in system_snapshots if item.get("cpu_percent") is not None]
    gpu_util = [item.get("util_percent") for item in gpu_snapshots if item.get("util_percent") is not None]
    gpu_memory = [item.get("memory_used_mb") for item in gpu_snapshots if item.get("memory_used_mb") is not None]
    process_rss = [item.get("process_rss_bytes") for item in system_snapshots if item.get("process_rss_bytes") is not None]
    memory = system_snapshots[-1] if system_snapshots else {}

    profile = {
        "cpu_duration": int(round(cpu_stats["avg"])),
        "cpu_min_duration": int(round(cpu_stats["min"])),
        "cpu_max_duration": int(round(cpu_stats["max"])),
        "cpu_median_duration": int(round(cpu_stats["median"])),
        "cpu_p95_duration": int(round(cpu_stats["p95"])),
        "cpu_p99_duration": int(round(cpu_stats["p99"])),
        "cpu_std_dev": cpu_stats["std"],
        "cpu_runs": len(cpu_runs),
        "cpu_error": None,
        "gpu_duration": int(round(gpu_stats["avg"])) if gpu_stats else None,
        "gpu_min_duration": int(round(gpu_stats["min"])) if gpu_stats else None,
        "gpu_max_duration": int(round(gpu_stats["max"])) if gpu_stats else None,
        "gpu_median_duration": int(round(gpu_stats["median"])) if gpu_stats else None,
        "gpu_p95_duration": int(round(gpu_stats["p95"])) if gpu_stats else None,
        "gpu_p99_duration": int(round(gpu_stats["p99"])) if gpu_stats else None,
        "gpu_std_dev": gpu_stats["std"] if gpu_stats else None,
        "gpu_runs": len(gpu_runs),
        "gpu_error": gpu_error,
        "npu_duration": None,
        "npu_min_duration": None,
        "npu_max_duration": None,
        "npu_std_dev": None,
        "npu_runs": 0,
        "npu_error": None,
        "cpu_runs_ns": cpu_runs,
        "gpu_runs_ns": gpu_runs,
        "duration": int(round(successful[fastest])),
        "unit": gpu_name if fastest == "GPU" else "CPU",
        "iterations": iterations,
        "warmup_runs": warmup_runs,
        "torch_cpu_threads": torch.get_num_threads(),
        "torch_gpu_name": gpu_name,
        "cpu_finite": cpu_finite,
        "gpu_finite": gpu_finite,
        "cpu_gpu_match": cpu_gpu_match,
        "cpu_gpu_max_abs_error": cpu_gpu_max_abs_error,
        "cpu_gpu_top1_match": cpu_gpu_top1_match,
        "cpu_gpu_rtol": 1e-2,
        "cpu_gpu_atol": 2e-3,
        "pytorch_onnx_match": pytorch_onnx_match,
        "pytorch_onnx_max_abs_error": onnx_max_abs_error,
        "gpu_onnx_match": gpu_onnx_match,
        "gpu_onnx_max_abs_error": gpu_onnx_max_abs_error,
        "onnxruntime_consistency_providers": onnx_session.get_providers(),
        "torch_version": torch.__version__,
        "task": model_row.get("task", "img-classification"),
        "metric": model_row.get("metric", "accuracy"),
        "training_accuracy": model_row.get("training_accuracy"),
        "checkpoint_repository": model_row.get("checkpoint_repository", CHECKPOINT_REPOSITORY),
        "checkpoint_epoch": model_row.get("checkpoint_epoch", 50),
        "total_ram_kb": memory.get("total_ram_bytes", 0) // 1024,
        "free_ram_kb": memory.get("free_ram_bytes", 0) // 1024,
        "available_ram_kb": memory.get("available_ram_bytes", 0) // 1024,
        "cached_kb": memory.get("cached_ram_bytes", 0) // 1024,
        "in_dim_0": input_shape[0],
        "in_dim_1": input_shape[2],
        "in_dim_2": input_shape[3],
        "in_dim_3": input_shape[1],
        "device_analytics": {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "cpu_info": {
                "cpu_cores": os.cpu_count(),
                "cpu_affinity": get_cpu_affinity(),
                "cpu_frequencies": sample_cpu_frequencies(),
                "temperatures": sample_temperatures(),
                "processors": [{"vendor_id": platform.processor(), "model": platform.machine()}],
                "torch_threads": torch.get_num_threads(),
                "onnx_num_threads": onnx_num_threads if onnx_num_threads > 0 else None,
                "util_percent_snapshot_mean": float(statistics.mean(cpu_util)) if cpu_util else None,
            },
            "gpu_info": {
                "gpu_name": gpu_name,
                "torch_cuda_available": torch.cuda.is_available(),
                "torch_cuda_version": torch.version.cuda,
                "providers_available": ort.get_available_providers(),
                "util_percent_snapshot_mean": float(statistics.mean(gpu_util)) if gpu_util else None,
            },
            "timeline": timeline,
            "profile": {
                "peak_cpu_rss_bytes": max(process_rss) if process_rss else None,
                "peak_gpu_mb": max(gpu_memory) if gpu_memory else None,
                "torch_peak_gpu_allocated_mb": torch_peak_gpu_allocated_mb,
                "cpu_util_percent_samples": cpu_util,
                "gpu_util_percent_samples": gpu_util,
                "utilization_sampling": "before_eval, after_cpu, after_gpu snapshots",
                "input_source": input_source,
            },
        },
        "gpu_preflight": gpu_preflight,
        "gpu_preflight_snapshot": gpu_preflight_snapshot,
    }
    del cpu_model
    gc.collect()
    return profile


def _inference_command():
    return [sys.executable, "-m", "ab.bot.port", "--ros-args"]


def _wait_for_inference_readiness(inference_process, ready_topic, timeout):
    ready_command = [
        "ros2", "topic", "echo", "--once", ready_topic,
        "std_msgs/msg/Bool", "--qos-durability", "transient_local",
    ]
    print(f"[WAIT] Waiting for inference readiness on {ready_topic}", flush=True)
    deadline = monotonic() + timeout
    with subprocess.Popen(
        ready_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as ready_process:
        try:
            while True:
                status = inference_process.poll()
                if status is not None:
                    return f"Inference process exited before camera startup (status {status})"
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return (
                        f"Inference node did not become ready within the readiness timeout "
                        f"on {ready_topic}"
                    )
                try:
                    stdout, stderr = ready_process.communicate(timeout=min(0.1, remaining))
                except subprocess.TimeoutExpired:
                    continue
                status = inference_process.poll()
                if status is not None:
                    return f"Inference process exited before camera startup (status {status})"
                if ready_process.returncode != 0 or "data: true" not in stdout.lower():
                    detail = (stderr or stdout).strip()
                    return (
                        f"Could not confirm inference readiness on {ready_topic}: "
                        f"{detail or 'no true readiness message received'}"
                    )
                return None
        finally:
            if ready_process.poll() is None:
                ready_process.kill()


def _camera_emulator_command(args):
    from ament_index_python.packages import get_package_prefix

    camera_executable = (
        Path(get_package_prefix("image_tools"))
        / "lib"
        / "image_tools"
        / "cam2image"
    )
    if not camera_executable.is_file():
        raise FileNotFoundError(
            f"Native ROS image publisher not found: {camera_executable}"
        )
    return [
        str(camera_executable),
        "--ros-args",
        "--log-level",
        "WARN",
        "-p",
        "burger_mode:=true",
        "-p",
        f"frequency:={args.camera_rate_hz}",
        "-p",
        "reliability:=reliable",
        "-p",
        "history:=keep_last",
        "-p",
        "depth:=5",
        "-p",
        "width:=640",
        "-p",
        "height:=480",
        "-r",
        f"/image:={args.input_topic}",
    ]


def _report_path(model_name, args):
    return args.results_dir / model_name / f"robot_{args.dataset}_{socket.gethostname()}.json"


def _model_sha256(model_path):
    digest = hashlib.sha256()
    with model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _benchmark_cache_key(model_path, args, inference_parameters):
    return {
        "model_sha256": _model_sha256(model_path),
        "inference_parameters": inference_parameters,
        "gpu_busy_policy": args.gpu_busy_policy,
        "model_timeout": args.model_timeout,
    }


def _has_complete_record(model_name, args, cache_key):
    path = _report_path(model_name, args)
    if not path.is_file():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        manifest_path = args.onnx_dir / args.dataset / f"{model_name}.preprocess.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(record, dict) or record.get("benchmark_cache_key") != cache_key:
        return False
    inference_timing = record.get("onnxruntime_latency_ns")
    return (
        record.get("valid") is True
        and record.get("dataset") == args.dataset
        and record.get("profile_version") == 8
        and record.get("onnxruntime_execution_mode", "auto")
        == getattr(args, "onnx_provider", "auto")
        and record.get("run_complete") is True
        and record.get("performance_measurement_valid") is True
        and record.get("inference_correctness_valid") is True
        and record.get("preprocessing_provenance_valid") is True
        and isinstance(inference_timing, dict)
        and inference_timing.get("avg") is not None
        and record.get("preprocessing") == manifest
        and record.get("output_normalization")
        == getattr(args, "output_normalization", "none")
    )


def _measurement_quality_errors(record, ros_gpu_preflight, pytorch_gpu_preflight):
    """Combine ROS timing and system checks with the PyTorch preflight."""
    measurement_quality_errors = list(record.get("measurement_quality_errors") or [])
    warmup_convergence = record.get("warmup_convergence")
    if (
        isinstance(warmup_convergence, dict)
        and warmup_convergence.get("converged") is False
    ):
        measurement_quality_errors.append(
            "Warm-up convergence check did not converge"
        )
    end_to_end_timing = record.get("end_to_end_latency_ns")
    deadline_ms = record.get("deadline_ms")
    if (
        isinstance(end_to_end_timing, dict)
        and isinstance(end_to_end_timing.get("p99"), (int, float))
        and isinstance(deadline_ms, (int, float))
        and end_to_end_timing["p99"] > deadline_ms * 1_000_000
    ):
        measurement_quality_errors.append(
            f"end-to-end p99 {end_to_end_timing['p99'] / 1_000_000:.3f} ms "
            f"exceeds deadline {deadline_ms:.3f} ms"
        )
    if record.get("failed_frames", 0):
        measurement_quality_errors.append(
            f'{record["failed_frames"]} image frame(s) failed during ROS inference'
        )
    if record.get("clock_inconsistency_frames", 0):
        measurement_quality_errors.append(
            f'{record["clock_inconsistency_frames"]} image frame(s) had inconsistent ROS clocks'
        )
    if record.get("run_complete") is not True:
        measurement_quality_errors.append(
            "ROS benchmark did not finish with both measurement targets met and no failed frames"
        )
    for label, preflight in (
        ("ROS", ros_gpu_preflight),
        ("PyTorch", pytorch_gpu_preflight),
    ):
        if preflight and preflight.get("assessment", {}).get("busy"):
            measurement_quality_errors.append(
                f"{label} GPU preflight detected a busy GPU"
            )
    if record.get("synthetic_input") and record.get("dropped_frames", 0):
        received_frames = record.get("arrival_frame_count", record.get("iterations", 0))
        if not dropped_frames_within_tolerance(
            record["dropped_frames"], received_frames
        ):
            measurement_quality_errors.append(
                f'{record["dropped_frames"]} estimated synthetic camera frame(s) '
                f'exceeded the {record.get("dropped_frame_tolerance_fraction", 0.005):.3%} '
                "loss tolerance"
            )
    cpu_info = record.get("device_analytics", {}).get("cpu_info", {})
    condition_warnings = measurement_condition_warnings(
        cpu_info.get("cpu_frequencies"), cpu_info.get("temperatures")
    )
    condition_warnings.extend(record.get("measurement_condition_warnings") or [])
    condition_warnings = list(dict.fromkeys(condition_warnings))
    measurement_quality_errors.extend(condition_warnings)
    return list(dict.fromkeys(measurement_quality_errors))


def _merge_profile(model_name, args, profile, *, cache_key=None, record=None):
    path = _report_path(model_name, args)
    if record is None:
        record = json.loads(path.read_text(encoding="utf-8"))
    if cache_key is not None:
        record["benchmark_cache_key"] = cache_key
    analytics = record.setdefault("device_analytics", {})
    ort_version = analytics.get("onnxruntime_version")
    ort_providers = analytics.get("providers", record.get("onnxruntime_active_providers"))
    ort_timestamp = analytics.get("timestamp")
    ort_providers = list(ort_providers or [])
    execution_mode = record.get("onnxruntime_execution_mode", "auto")
    expected_provider = ONNX_PROVIDER_BY_MODE.get(execution_mode)
    if expected_provider and ort_providers[:1] == [expected_provider]:
        ort_provider = expected_provider
        provider_status = ONNX_PROVIDER_STATUS_BY_MODE[execution_mode]
    else:
        ort_provider = ort_providers[0] if len(ort_providers) == 1 else None
        provider_status = (
            "active session providers; per-node execution provider not measured"
        )
    record["onnxruntime_provider"] = ort_provider
    record["onnxruntime_execution_mode"] = execution_mode
    record.setdefault("onnxruntime_requested_providers", ort_providers)
    record["onnxruntime_active_providers"] = ort_providers
    record["onnxruntime_provider_status"] = provider_status
    record["runtime"] = "PyTorch and ONNX Runtime"
    for field in (
        "cpu_duration", "cpu_min_duration", "cpu_max_duration", "cpu_median_duration",
        "cpu_p95_duration", "cpu_p99_duration", "cpu_std_dev",
        "cpu_runs", "cpu_error", "gpu_duration", "gpu_min_duration",
        "gpu_max_duration", "gpu_median_duration", "gpu_p95_duration", "gpu_p99_duration",
        "gpu_std_dev", "gpu_runs", "gpu_error",
        "npu_duration", "npu_min_duration", "npu_max_duration", "npu_std_dev",
        "npu_runs", "npu_error",
        "iterations", "warmup_runs", "torch_cpu_threads", "torch_gpu_name",
        "cpu_finite", "gpu_finite", "cpu_gpu_match", "cpu_gpu_max_abs_error",
        "cpu_gpu_top1_match",
        "cpu_gpu_rtol", "cpu_gpu_atol", "pytorch_onnx_match",
        "pytorch_onnx_max_abs_error", "gpu_onnx_match", "gpu_onnx_max_abs_error",
        "total_ram_kb", "free_ram_kb",
        "available_ram_kb", "cached_kb", "in_dim_0", "in_dim_1", "in_dim_2",
        "in_dim_3", "task", "metric", "training_accuracy", "checkpoint_repository",
        "checkpoint_epoch",
    ):
        record[field] = profile[field]
    record["gpu_backend"] = "PyTorch CUDA" if profile["gpu_runs"] else None
    record["cpu_backend"] = "PyTorch CPU"
    record["pytorch_cpu_runs"] = profile["cpu_runs"]
    record["pytorch_cuda_runs"] = profile["gpu_runs"]
    record["pytorch_cpu_backend"] = "PyTorch CPU"
    record["pytorch_cuda_backend"] = (
        "PyTorch CUDA" if profile["gpu_runs"] else None
    )
    record["profile_version"] = 8
    analytics.update(profile["device_analytics"])
    analytics["onnxruntime_version"] = ort_version
    analytics["onnxruntime_providers"] = ort_providers
    analytics["onnxruntime_timestamp"] = ort_timestamp
    analytics["torch_version"] = profile["torch_version"]
    record["cpu_runs_ns"] = profile["cpu_runs_ns"]
    record["gpu_runs_ns"] = profile["gpu_runs_ns"]
    record["onnxruntime_consistency_providers"] = profile[
        "onnxruntime_consistency_providers"
    ]
    pytorch_gpu_preflight = {
        "snapshot": profile["gpu_preflight_snapshot"],
        "assessment": profile["gpu_preflight"],
    }
    ros_gpu_preflight = record.get("gpu_preflight")
    if ros_gpu_preflight and "ros" in ros_gpu_preflight:
        ros_gpu_preflight = ros_gpu_preflight["ros"]
    record["gpu_preflight"] = {
        "ros": {"label": "ROS", **(ros_gpu_preflight or {})},
        "pytorch": {"label": "PyTorch", **pytorch_gpu_preflight},
    }

    cpu_correct = (
        profile["cpu_runs"] > 0
        and profile["cpu_finite"]
        and profile["pytorch_onnx_match"]
    )
    gpu_correct = (
        profile["gpu_runs"] > 0
        and profile["gpu_finite"] is True
        and profile["gpu_onnx_match"] is True
    )

    if cpu_correct or gpu_correct:
        valid_backends = {}
        if cpu_correct:
            valid_backends["CPU"] = profile["cpu_duration"]
        if gpu_correct:
            valid_backends["GPU"] = profile["gpu_duration"]
        fastest_backend = min(valid_backends, key=valid_backends.get)
        record["pytorch_duration"] = valid_backends[fastest_backend]
        record["pytorch_unit"] = (
            "CPU" if fastest_backend == "CPU" else profile["torch_gpu_name"]
        )
        record["pytorch_inference_time_scope"] = (
            "pytorch_cpu_forward_only"
            if fastest_backend == "CPU"
            else "pytorch_cuda_forward_only"
        )
    else:
        record["pytorch_duration"] = None
        record["pytorch_unit"] = None
        record["pytorch_inference_time_scope"] = None

    validation_errors = []
    if not cpu_correct and not profile["cpu_finite"]:
        validation_errors.append("PyTorch CPU output contains non-finite values")
    elif not cpu_correct:
        validation_errors.append("PyTorch CPU and ONNX outputs do not match")
    if not gpu_correct and profile["gpu_runs"] < 1:
        validation_errors.append(profile["gpu_error"] or "PyTorch CUDA profiling did not run")
    elif not gpu_correct and profile["gpu_finite"] is not True:
        validation_errors.append("PyTorch CUDA output contains non-finite values")
    elif not gpu_correct:
        validation_errors.append("PyTorch CUDA and ONNX outputs do not match")
    if profile["cpu_gpu_match"] is False:
        validation_errors.append("PyTorch CPU and CUDA outputs do not match")
    if profile["cpu_gpu_top1_match"] is False:
        validation_errors.append("PyTorch CPU and CUDA top-1 predictions do not match")
    if record.get("failed_frames", 0):
        validation_errors.append(
            f'{record["failed_frames"]} image frame(s) failed during inference'
        )
    if record.get("clock_inconsistency_frames", 0):
        validation_errors.append(
            f'{record["clock_inconsistency_frames"]} image frame(s) had inconsistent ROS clocks'
        )
    measurement_quality_errors = _measurement_quality_errors(
        record, ros_gpu_preflight, pytorch_gpu_preflight
    )
    inference_correctness_valid = bool(cpu_correct or gpu_correct)
    measurement_conditions_valid = bool(
        record.get(
            "measurement_conditions_valid",
            record.get("valid") is True,
        )
        and record.get("run_complete") is True
        and not record.get("failed_frames", 0)
        and not record.get("clock_inconsistency_frames", 0)
        and not measurement_quality_errors
    )
    performance_quality_errors = list(measurement_quality_errors)
    if not record.get("preprocessing_provenance_valid", False):
        performance_quality_errors.append(
            "Preprocessing manifest is missing or unverified"
        )
    if record.get("onnxruntime_profiling_enabled"):
        performance_quality_errors.append(
            "ONNX Runtime profiling is enabled; latency samples are diagnostic only"
        )
    performance_quality_errors = list(dict.fromkeys(performance_quality_errors))
    performance_measurement_valid = bool(
        measurement_conditions_valid
        and record.get("preprocessing_provenance_valid", False)
        and not record.get("onnxruntime_profiling_enabled")
    )
    record["measurement_quality_errors"] = measurement_quality_errors
    record["measurement_conditions_valid"] = measurement_conditions_valid
    record["inference_correctness_valid"] = inference_correctness_valid
    record["inference_validation_status"] = (
        "passed" if inference_correctness_valid else "failed"
    )
    record["performance_measurement_valid"] = performance_measurement_valid
    record["valid"] = performance_measurement_valid and inference_correctness_valid
    if not inference_correctness_valid:
        validation_errors.append("No PyTorch backend passed ONNX output validation")
    record["inference_validation_errors"] = (
        list(validation_errors) if not inference_correctness_valid else []
    )
    record["performance_quality_errors"] = performance_quality_errors
    if not record["valid"]:
        record["error_message"] = "; ".join(
            dict.fromkeys(validation_errors + performance_quality_errors)
        ) or "Inference validation failed"
    else:
        record["error_message"] = None

    _write_nn_stat_exports(
        path, model_name, record, nn_stat_export=getattr(args, "nn_stat_export", "no")
    )
    if not record["valid"]:
        reasons = record["inference_validation_errors"] + performance_quality_errors
        detail = "; ".join(dict.fromkeys(reasons)) or record["error_message"]
        print(f"[FAIL] {model_name}: {detail} (report: {path})", flush=True)
    return record["valid"]


def _inference_failure_message(returncode, input_topic):
    if returncode == CAMERA_DATA_TIMEOUT_EXIT_CODE:
        return (
            f"No images received on {input_topic}. Start a camera publisher "
            "or use --emulate-camera."
        )
    if returncode != 0:
        return f"ROS node exited with status {returncode}"
    return None


def _nn_stat_record(record, model_name):
    metric = record["metric"]
    if metric == "accuracy":
        metric = "acc"
    accuracy = record.get("training_accuracy")
    inference_latency = record.get("onnxruntime_latency_ns")
    if not isinstance(inference_latency, dict) or inference_latency.get("avg") is None:
        raise ValueError(
            "NN-Stat export requires ONNX Runtime host inference timing samples"
        )
    duration_ns = inference_latency["avg"]
    return {
        "task": record["task"],
        "dataset": record["dataset"],
        "epoch": record["checkpoint_epoch"],
        "metric": metric,
        "accuracy": accuracy,
        "duration": duration_ns / 1_000_000_000,
        "nn": model_name,
        "accuracy_source": (
            "checkpoint_training_accuracy" if accuracy is not None else "unavailable"
        ),
        "duration_unit": "seconds_per_inference",
        "duration_source": record["onnxruntime_inference_time_scope"],
    }


def _write_nn_stat_csv(path, nn_stat_record):
    columns = (
        "task", "dataset", "epoch", "metric", "accuracy", "duration", "nn",
        "accuracy_source", "duration_unit", "duration_source",
    )
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerow(nn_stat_record)
    temporary_path.replace(path)


def _write_nn_stat_exports(path, model_name, record=None, *, nn_stat_export="no"):
    new_report = record is not None
    if record is None:
        record = json.loads(path.read_text(encoding="utf-8"))
    csv_path = path.with_name(f"{path.stem}_nn_stat.csv")
    valid = record.get("valid") is True
    if valid:
        record["nn_stat"] = _nn_stat_record(record, model_name)
    else:
        record.pop("nn_stat", None)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)
    if valid and nn_stat_export == "yes":
        _write_nn_stat_csv(csv_path, record["nn_stat"])
    elif new_report or not valid:
        # A new report supersedes any CSV written for the previous benchmark.
        csv_path.unlink(missing_ok=True)


def _inference_parameters(args):
    return {
        "input_topic": args.input_topic,
        "output_topic": args.output_topic,
        "trace_output_frames": args.trace_output_frames,
        "output_normalization": args.output_normalization,
        "dataset": args.dataset,
        "synthetic_input": args.emulate_camera,
        "emulator": args.emulate_camera,
        "use_sim_time": args.use_sim_time,
        "real_time_factor": args.real_time_factor,
        "measurement_mode": args.measurement_mode,
        "allow_spinning": args.allow_spinning,
        "cuda_io_binding": args.cuda_io_binding,
        "warmup_convergence_window": args.warmup_convergence_window,
        "warmup_convergence_tolerance_percent": args.warmup_convergence_tolerance_percent,
        "realtime_priority": args.realtime_priority,
        "lock_memory": args.lock_memory,
        "camera_rate_hz": args.camera_rate_hz if args.emulate_camera else args.live_camera_rate_hz,
        "camera_data_timeout": args.camera_data_timeout,
        "warmup_runs": args.warmup_runs,
        "warmup_max_runs": args.warmup_max_runs,
        "min_measurement_seconds": args.min_measurement_seconds,
        "camera_cpu_affinity_cpus": ",".join(map(str, args.camera_cpu_affinity_cpus)),
        "iterations": args.iterations,
        "startup_drop_frames": args.startup_drop_frames,
        "ready_topic": args.ready_topic,
        "deadline_ms": args.deadline_ms,
        "cpu_affinity": args.cpu_affinity if args.cpu_affinity is not None else -1,
        "cpu_affinity_cpus": ",".join(map(str, args.cpu_affinity_cpus)),
        "onnx_num_threads": args.onnx_num_threads,
        "onnx_execution_mode": args.onnx_provider,
        "gpu_utilization_limit": args.gpu_utilization_limit,
        "gpu_memory_limit_percent": args.gpu_memory_limit_percent,
        "enable_onnx_profiling": args.enable_onnx_profiling,
    }


def _run_model(model_path, model_name, args, inference_parameters, run_report):
    report_path = _report_path(model_name, args)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if args.force:
        report_path.unlink(missing_ok=True)
        report_path.with_name(f"{report_path.stem}_nn_stat.csv").unlink(missing_ok=True)
    params = {
        **inference_parameters,
        "model_path": model_path.resolve(),
        "preprocessing_manifest": model_path.with_suffix(".preprocess.json").resolve(),
        "results_dir": args.results_dir.resolve(),
        "benchmark_report_path": run_report,
        "exit_after_benchmark": True,
    }
    if args.trace_output_frames and args.measurement_mode == "frame":
        trace_dir = tempfile.mkdtemp(prefix="frame-trace-", dir=report_path.parent.resolve())
        params["inference_trace_path"] = Path(trace_dir) / "inference.jsonl"
    command = _inference_command()
    for key, value in params.items():
        if value == "":
            continue
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, list):
            value = "[" + ",".join(map(str, value)) + "]"
        command.extend(["-p", f"{key}:={value}"])

    print(f"[RUN] {model_name}: {' '.join(command)}", flush=True)
    inference_process = None
    camera_publisher = None
    result_returncode = None
    try:
        # Wait until the inference node has a session and a subscription
        # before starting the synthetic camera.
        inference_process = subprocess.Popen(command)
        if args.emulate_camera and args.measurement_mode == "frame":
            startup_timeout = (
                TENSORRT_STARTUP_TIMEOUT_SECONDS if args.onnx_provider == "tensorrt" else 30.0
            )
            readiness_error = _wait_for_inference_readiness(
                inference_process, args.ready_topic, min(startup_timeout, args.model_timeout)
            )
            if readiness_error is not None:
                return readiness_error
            camera_command = _camera_emulator_command(args)
            if args.camera_cpu_affinity_cpus:
                camera_command = [
                    "taskset", "-c", ",".join(map(str, args.camera_cpu_affinity_cpus)),
                    *camera_command,
                ]
            print(f"[CAMERA] Starting after inference is ready: {' '.join(camera_command)}", flush=True)
            camera_publisher = subprocess.Popen(camera_command)

        try:
            result_returncode = inference_process.wait(timeout=args.model_timeout)
        except subprocess.TimeoutExpired:
            return f"benchmark exceeded {args.model_timeout}s"
    except (OSError, RuntimeError) as error:
        return str(error)
    finally:
        if camera_publisher is not None:
            camera_publisher.send_signal(signal.SIGINT)
            try:
                camera_publisher.wait(timeout=5)
            except subprocess.TimeoutExpired:
                camera_publisher.kill()
                camera_publisher.wait()
        if inference_process is not None and inference_process.poll() is None:
            inference_process.send_signal(signal.SIGINT)
            try:
                inference_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                inference_process.kill()
                inference_process.wait()
    failure_message = _inference_failure_message(
        result_returncode, args.input_topic
    )
    if failure_message is not None:
        return failure_message
    try:
        record = json.loads(run_report.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "ROS node exited without producing a new benchmark report"
    if not isinstance(record, dict):
        return "ROS node produced an invalid benchmark report"
    return record


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    selection = ap.add_mutually_exclusive_group(required=True)
    selection.add_argument("--model", help="NN-Dataset architecture name such as AirNet")
    selection.add_argument(
        "--all-models", action="store_true",
        help="Run all architectures with a matching checkpoint",
    )
    ap.add_argument("--dataset", default="cifar-10", choices=("cifar-10", "cifar-100", "mnist", "imagenette"))
    ap.add_argument(
        "--nn-stat-export", "--nn_stat_export", choices=("yes", "no"), default="no",
        help="Write an NN-Stat CSV for valid benchmarks (default: no)",
    )
    ap.add_argument("--limit", type=int, help="Maximum number of models to run with --all-models")
    ap.add_argument("--input-topic", default="/camera/image_raw")
    ap.add_argument("--output-topic", default="/nn_bot/output")
    ap.add_argument(
        "--trace-output-frames", action="store_true",
        help=(
            "In frame mode, tag results with their source frame and "
            "log when images arrive and results are published"
        ),
    )
    ap.add_argument(
        "--ready-topic",
        default="/nn_bot/ready",
        help="Transient-local Bool topic that signals when the inference node is ready",
    )
    ap.add_argument(
        "--emulate-camera",
        action="store_true",
        help="Publish synthetic 640x480 RGB frames instead of requiring a camera",
    )
    ap.add_argument("--camera-rate-hz", type=float, default=30.0)
    ap.add_argument(
        "--live-camera-rate-hz",
        type=float,
        default=0.0,
        help="Expected live camera rate in Hz on the source clock (0 disables rate and drop checks)",
    )
    ap.add_argument(
        "--camera-data-timeout",
        type=float,
        default=90.0,
        help="Fail if no image data arrives for this many seconds",
    )
    ap.add_argument(
        "--gpu-busy-policy",
        choices=("warn", "fail"),
        default="warn",
        help="Warn or skip profiling when a GPU exceeds the configured pre-run load limits",
    )
    ap.add_argument("--gpu-utilization-limit", type=float, default=20.0)
    ap.add_argument("--gpu-memory-limit-percent", type=float, default=20.0)
    ap.add_argument(
        "--enable-onnx-profiling",
        action="store_true",
        help="Record a provider trace for each ONNX node. Use the resulting timings only for diagnosis.",
    )
    ap.add_argument(
        "--onnx-provider",
        choices=ONNX_EXECUTION_MODES,
        default="auto",
        help="Use auto to try CUDA then CPU, or select a specific backend with no fallback",
    )
    ap.add_argument("--onnx-dir", type=Path, default=Path("_work/onnx"))
    ap.add_argument("--results-dir", type=Path, default=Path("stats"))
    ap.add_argument("--export-only", action="store_true", help="Export ONNX files without starting ROS inference")
    ap.add_argument("--warmup-runs", type=int, default=10)
    ap.add_argument(
        "--preserve-batchnorm", action="store_true",
        help="Disable exporter constant folding for an export-only fusion experiment",
    )
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument(
        "--deadline-ms",
        type=float,
        default=33.0,
        help="Latency deadline in milliseconds (default: 33)",
    )
    ap.add_argument(
        "--cpu-affinity",
        type=int,
        default=None,
        help="Pin benchmark processes to a specific CPU core",
    )
    ap.add_argument(
        "--cpu-affinity-cpus",
        type=int,
        nargs="+",
        default=[],
        help="Pin benchmark processes to a set of CPU cores",
    )
    ap.add_argument(
        "--onnx-num-threads",
        type=int,
        default=1,
        help="Number of intra-op threads for ONNX Runtime sessions (default: 1)",
    )
    ap.add_argument(
        "--measurement-mode",
        choices=("frame", "saturated"),
        default="frame",
        help="Measure camera-driven inference in frame mode or back-to-back inference in saturated mode",
    )
    ap.add_argument(
        "--allow-spinning",
        action="store_true",
        help="Let ONNX Runtime worker threads spin while waiting for work",
    )
    ap.add_argument(
        "--warmup-convergence-window",
        type=int,
        default=0,
        help="Warm-up samples per window for comparing three consecutive medians (0 disables the check)",
    )
    ap.add_argument(
        "--warmup-convergence-tolerance-percent",
        type=float,
        default=2.0,
    )
    ap.add_argument(
        "--warmup-max-runs", type=int, default=0,
        help="Maximum warm-up runs (0 uses the larger of --warmup-runs and three convergence windows)",
    )
    ap.add_argument(
        "--benchmark-repeats", type=int, default=1,
        help="Number of benchmark rounds, each with a fresh process and its own report",
    )
    ap.add_argument(
        "--camera-cpu-affinity-cpus", type=int, nargs="+", default=[],
        help="Pin the synthetic camera to a separate set of CPU cores from inference",
    )
    ap.add_argument(
        "--use-sim-time",
        action="store_true",
        help="Use the ROS simulation clock published on /clock",
    )
    ap.add_argument(
        "--real-time-factor",
        type=float,
        default=1.0,
        help="Simulation speed relative to wall time, used to interpret frame timing",
    )
    ap.add_argument("--realtime-priority", type=int, default=0)
    ap.add_argument("--lock-memory", action="store_true")
    ap.add_argument(
        "--startup-drop-frames",
        type=int,
        default=10,
        help="Discard initial image frames before warm-up and latency measurement",
    )
    ap.add_argument("--input-scale", type=float, default=1.0 / 255.0)
    ap.add_argument("--input-mean", type=float, nargs="+")
    ap.add_argument("--input-std", type=float, nargs="+")
    ap.add_argument(
        "--output-normalization",
        choices=("none", "l2"),
        default="none",
        help="Transform model output before publishing (default: preserve raw model output)",
    )
    ap.add_argument(
        "--min-measurement-seconds", type=float, default=0.0,
        help="Minimum measurement time in seconds after warm-up",
    )
    ap.add_argument("--model-timeout", type=float, default=120)
    ap.add_argument(
        "--force", action="store_true", help="Re-export and rerun models that already have results"
    )
    ap.add_argument(
        "--cuda-io-binding",
        action="store_true",
        help="Record CUDA stream latency with device-bound ONNX Runtime inputs and outputs",
    )
    return ap


def main(args=None):
    ap = parser()
    args = ap.parse_args(args)
    if args.preserve_batchnorm and not args.export_only:
        ap.error("--preserve-batchnorm requires --export-only")
    if args.cuda_io_binding and args.onnx_provider != "cuda":
        ap.error("--cuda-io-binding requires --onnx-provider cuda")
    if not math.isfinite(args.min_measurement_seconds) or not 0 <= args.min_measurement_seconds < args.model_timeout:
        ap.error("--min-measurement-seconds must be non-negative and less than --model-timeout")
    if args.benchmark_repeats < 1:
        ap.error("--benchmark-repeats must be at least 1")
    if args.warmup_convergence_window < 0 or args.warmup_convergence_window == 1:
        ap.error("--warmup-convergence-window must be zero or at least 2")
    minimum_budget = max(args.warmup_runs, 3 * args.warmup_convergence_window)
    if args.warmup_max_runs and args.warmup_max_runs < minimum_budget:
        ap.error("--warmup-max-runs must cover --warmup-runs and three convergence windows")
    if args.camera_cpu_affinity_cpus:
        if not args.emulate_camera or args.measurement_mode != "frame":
            ap.error("--camera-cpu-affinity-cpus requires a frame-driven synthetic camera")
        inference_cpus = (
            [args.cpu_affinity] if args.cpu_affinity is not None and args.cpu_affinity >= 0
            else args.cpu_affinity_cpus
        )
        camera_cpus = set(args.camera_cpu_affinity_cpus)
        if not inference_cpus or camera_cpus.intersection(inference_cpus):
            ap.error("Camera affinity requires explicit disjoint inference cores")
        if not (camera_cpus | set(inference_cpus)) <= set(get_cpu_affinity() or []):
            ap.error("Requested camera and inference cores must be available to the launcher")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    if (
        args.iterations < 1
        or args.warmup_runs < 0
        or args.model_timeout <= 0
        or not math.isfinite(args.camera_data_timeout)
        or args.camera_data_timeout <= 0
    ):
        ap.error(
            "iterations and timeouts must be positive; warmup-runs cannot be negative"
        )
    if args.camera_data_timeout >= args.model_timeout:
        ap.error("--camera-data-timeout must be less than --model-timeout")
    if args.startup_drop_frames < 0:
        ap.error("--startup-drop-frames cannot be negative")
    if not math.isfinite(args.camera_rate_hz) or args.camera_rate_hz <= 0:
        ap.error("--camera-rate-hz must be finite and positive")
    if not math.isfinite(args.live_camera_rate_hz) or args.live_camera_rate_hz < 0:
        ap.error("--live-camera-rate-hz must be finite and non-negative")
    if (
        not math.isfinite(args.gpu_utilization_limit)
        or not 0 <= args.gpu_utilization_limit <= 100
        or not math.isfinite(args.gpu_memory_limit_percent)
        or not 0 <= args.gpu_memory_limit_percent <= 100
    ):
        ap.error("GPU utilization and memory limits must be finite percentages from 0 to 100")
    if (args.input_mean is None) != (args.input_std is None):
        ap.error("--input-mean and --input-std must be given together")
    if not math.isfinite(args.input_scale):
        ap.error("--input-scale must be finite")

    try:
        models, hf_hub_download = discover_models(args.dataset, args.model)
    except (ImportError, RuntimeError, ValueError) as error:
        ap.error(str(error))
    if args.limit is not None:
        models = models[:args.limit]

    repeats = 1 if args.export_only else args.benchmark_repeats
    campaign_dir = args.results_dir
    if repeats > 1 and models:
        campaign_dir.mkdir(parents=True, exist_ok=True)
        campaign_dir = Path(tempfile.mkdtemp(prefix="benchmark-", dir=campaign_dir))
        print(f"[SETUP] Repeat reports: {campaign_dir}")
    schedule = []
    for repeat in range(repeats):
        offset = repeat % len(models) if models else 0
        schedule.extend((repeat, model) for model in models[offset:] + models[:offset])

    print(f"[SETUP] {len(schedule)} benchmark(s), dataset={args.dataset}")
    completed = 0
    failed = []
    failure_reasons = {}
    exported = set()
    for index, (repeat, model) in enumerate(schedule, 1):
        if repeats > 1:
            args.results_dir = campaign_dir / f"repeat-{repeat + 1:03d}"
        name = model["nn"]
        run_label = f"{name} (repeat {repeat + 1})" if repeats > 1 else name
        print(f"\n[{index}/{len(schedule)}] {run_label}", flush=True)
        model_path = args.onnx_dir / args.dataset / f"{name}.onnx"
        manifest_path = model_path.with_suffix(".preprocess.json")
        if args.force and name not in exported:
            model_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
        try:
            preprocessing_manifest = _build_preprocessing_manifest(
                model,
                input_scale=args.input_scale,
                input_mean=args.input_mean,
                input_std=args.input_std,
            )
            if args.preserve_batchnorm and model_path.exists():
                raise FileExistsError(f"Choose a fresh --onnx-dir for the unfused export: {model_path}")
            if not model_path.exists():
                export_model(
                    model, model_path, hf_hub_download, preserve_batchnorm=args.preserve_batchnorm
                )
            temporary_manifest_path = manifest_path.with_suffix(
                manifest_path.suffix + ".tmp"
            )
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_manifest_path.write_text(
                json.dumps(preprocessing_manifest, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary_manifest_path.replace(manifest_path)
            exported.add(name)
            if args.export_only:
                completed += 1
                print(f"[EXPORTED] {model_path}")
                continue
            inference_parameters = _inference_parameters(args)
            cache_key = _benchmark_cache_key(model_path, args, inference_parameters)
            if not args.force and _has_complete_record(name, args, cache_key):
                _write_nn_stat_exports(
                    _report_path(name, args), name, nn_stat_export=args.nn_stat_export
                )
                print(f"[SKIP] {name}: saved report matches this benchmark")
                completed += 1
                continue
            profile = profile_model(
                model,
                model_path,
                hf_hub_download,
                iterations=args.iterations,
                warmup_runs=args.warmup_runs,
                gpu_utilization_limit=args.gpu_utilization_limit,
                gpu_memory_limit_percent=args.gpu_memory_limit_percent,
                gpu_busy_policy=args.gpu_busy_policy,
                cpu_affinity=args.cpu_affinity,
                onnx_num_threads=args.onnx_num_threads,
            )
            for warning in profile["gpu_preflight"]["warnings"]:
                print(f"[WARN] {name}: {warning}", flush=True)
            if profile["gpu_preflight"]["busy"] and args.gpu_busy_policy == "fail":
                print(f"[FAIL] {name}: GPU became busy before CUDA profiling", flush=True)
                failed.append(run_label)
                continue
            # Give this run its own report so it never picks up an old result.
            with tempfile.TemporaryDirectory(prefix="nn-bot-ros-report-") as run_directory:
                run_result = _run_model(
                    model_path, name, args, inference_parameters,
                    Path(run_directory) / "report.json",
                )
            if isinstance(run_result, str):
                failed.append(run_label)
                failure_reasons[run_label] = str(run_result)
                print(f"[FAIL] {name}: {run_result}", flush=True)
                continue
            if (
                run_result.get("preprocessing") != preprocessing_manifest
                or _model_sha256(model_path) != cache_key["model_sha256"]
            ):
                raise RuntimeError("The ONNX model or preprocessing changed during the benchmark")
            if _merge_profile(name, args, profile, cache_key=cache_key, record=run_result):
                completed += 1
            else:
                failed.append(run_label)
        except Exception as error:
            print(f"[FAIL] {name}: {error}", flush=True)
            failed.append(run_label)

    print(f"\n[SUMMARY] successful={completed}, failed={len(failed)}")
    if failed:
        print("Failed models: " + ", ".join(failed))
        for name in failed:
            if name in failure_reasons:
                print(f"[FAILURE] {name}: {failure_reasons[name]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
