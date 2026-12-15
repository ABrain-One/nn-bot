import unittest
import json
import csv
import importlib
import subprocess
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import socket
from unittest.mock import Mock, patch

import numpy as np

from ab.bot.dataset_pipeline import (
	_benchmark_cache_key,
	_build_preprocessing_manifest,
	_camera_emulator_command,
	_inference_command,
	_inference_failure_message,
	_inference_parameters,
	_has_complete_record,
	_merge_profile,
	_replace_adaptive_avg_pools,
	_run_model,
	_wait_for_inference_readiness,
	_write_nn_stat_exports,
	assess_gpu_load,
	infer_shapes,
	parser,
)
from ab.bot.runtime import preprocess_image


class DatasetPipelineTests(unittest.TestCase):
	def test_infers_standard_image_shapes(self):
		self.assertEqual(infer_shapes("cifar-100", ""), ((1, 3, 32, 32), (100,)))
		self.assertEqual(infer_shapes("mnist", ""), ((1, 1, 28, 28), (10,)))
		self.assertEqual(infer_shapes("cifar-10", "echo_128"), ((1, 3, 128, 128), (10,)))

	def test_cli_requires_one_model_selection(self):
		with self.assertRaises(SystemExit):
			parser().parse_args([])

	def test_cli_accepts_one_model_or_all_models(self):
		self.assertEqual(parser().parse_args(["--model", "AirNet"]).model, "AirNet")
		self.assertTrue(parser().parse_args(["--all-models"]).all_models)

	def test_cli_saves_results_under_stats_by_default(self):
		self.assertEqual(parser().parse_args(["--model", "AirNet"]).results_dir, Path("stats"))
		args = parser().parse_args(["--model", "AirNet"])
		self.assertEqual((args.warmup_runs, args.iterations), (10, 500))
		self.assertEqual(args.deadline_ms, 33.0)
		self.assertIsNone(args.cpu_affinity)
		self.assertEqual(args.onnx_num_threads, 1)
		self.assertFalse(args.enable_onnx_profiling)
		self.assertEqual(args.camera_data_timeout, 90.0)
		self.assertEqual(args.output_normalization, "none")
		self.assertEqual(
			parser().parse_args(
				["--model", "AirNet", "--output-normalization", "l2"]
			).output_normalization,
			"l2",
		)
		self.assertEqual(
			parser().parse_args(
				["--model", "AirNet", "--camera-data-timeout", "45"]
			).camera_data_timeout,
			45.0,
		)

	def test_preprocessing_manifest_matches_nn_dataset_norm_transform(self):
		try:
			from PIL import Image
			transform_module = importlib.import_module("ab.nn.transform.norm_128")
		except (ImportError, RuntimeError) as error:
			self.skipTest(str(error))

		model = {
			"nn": "TestNet",
			"dataset": "cifar-10",
			"prm": {"transform": "norm_128"},
		}
		manifest = _build_preprocessing_manifest(model)
		image = np.random.default_rng(42).integers(0, 256, (40, 60, 3), dtype=np.uint8)
		reference = transform_module.transform(
			(
				(0.4914, 0.4822, 0.4465),
				(0.2470, 0.2435, 0.2616),
			)
		)(Image.fromarray(image)).numpy()[None, ...]

		actual = preprocess_image(
			image,
			(1, 3, 128, 128),
			operations=manifest["operations"],
		)

		np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-6)

	def test_complete_record_requires_matching_model_and_measurement_settings(self):
		with TemporaryDirectory() as directory:
			root = Path(directory)
			args = parser().parse_args(["--model", "AirNet", "--emulate-camera"])
			args.results_dir = root / "stats"
			args.onnx_dir = root / "onnx"
			manifest = {
				"version": 1,
				"transform": "norm_128",
				"operations": [{"type": "to_tensor", "scale": 1 / 255}],
			}
			manifest_path = args.onnx_dir / args.dataset / "AirNet.preprocess.json"
			manifest_path.parent.mkdir(parents=True)
			manifest_path.write_text(json.dumps(manifest))
			model_path = manifest_path.with_name("AirNet.onnx")
			model_path.write_bytes(b"onnx export")

			def cache_key():
				return _benchmark_cache_key(model_path, args, _inference_parameters(args))

			report_path = (
				args.results_dir / "AirNet"
				/ f"robot_{args.dataset}_{socket.gethostname()}.json"
			)
			report_path.parent.mkdir(parents=True)
			report = {
				"valid": True,
				"dataset": args.dataset,
				"profile_version": 8,
				"onnxruntime_execution_mode": "auto",
				"run_complete": True,
				"onnxruntime_latency_ns": {"avg": 123.0},
				"performance_measurement_valid": True,
				"inference_correctness_valid": True,
				"preprocessing_provenance_valid": True,
				"preprocessing": manifest,
				"output_normalization": "none",
			}
			report_path.write_text(json.dumps(report))
			self.assertFalse(_has_complete_record("AirNet", args, cache_key()))
			report["benchmark_cache_key"] = cache_key()
			report_path.write_text(json.dumps(report))
			self.assertTrue(_has_complete_record("AirNet", args, cache_key()))
			for setting, value in {
				"onnx_provider": "cpu",
				"output_normalization": "l2",
				"camera_rate_hz": args.camera_rate_hz + 1,
				"deadline_ms": 40.0,
				"warmup_runs": 20,
				"iterations": 120,
				"onnx_num_threads": 4,
				"min_measurement_seconds": 2.0,
			}.items():
				with self.subTest(setting=setting):
					with patch.object(args, setting, value):
						self.assertFalse(_has_complete_record("AirNet", args, cache_key()))
			model_path.write_bytes(b"new export!")
			self.assertFalse(_has_complete_record("AirNet", args, cache_key()))
			model_path.write_bytes(b"onnx export")
			self.assertTrue(_has_complete_record("AirNet", args, cache_key()))
			manifest_path.write_text(json.dumps({**manifest, "transform": "norm_160"}))
			self.assertFalse(_has_complete_record("AirNet", args, cache_key()))
			manifest_path.write_text(json.dumps(manifest))
			report.pop("onnxruntime_latency_ns")
			report_path.write_text(json.dumps(report))
			self.assertFalse(_has_complete_record("AirNet", args, cache_key()))

	def test_run_without_new_ros_report_cannot_reuse_old_report(self):
		with TemporaryDirectory() as directory:
			root = Path(directory)
			args = parser().parse_args(["--model", "AirNet"])
			args.results_dir = root
			existing = root / "AirNet" / f"robot_{args.dataset}_{socket.gethostname()}.json"
			existing.parent.mkdir()
			existing.write_text('{"valid": true}')
			process = Mock(wait=Mock(return_value=0), poll=Mock(return_value=0))
			with patch("ab.bot.dataset_pipeline._inference_command", return_value=["ros-node"]), patch(
				"ab.bot.dataset_pipeline.subprocess.Popen", return_value=process,
			):
				outcome = _run_model(
					root / "AirNet.onnx", "AirNet", args, _inference_parameters(args),
					root / "new-report.json",
				)
			self.assertIn("without producing a new benchmark report", outcome)
			self.assertEqual(json.loads(existing.read_text()), {"valid": True})

	def test_cli_supports_export_only(self):
		self.assertTrue(parser().parse_args(["--model", "AirNet", "--export-only"]).export_only)

	def test_nn_stat_csv_is_opt_in(self):
		command = ["--model", "AirNet"]
		self.assertEqual(parser().parse_args(command).nn_stat_export, "no")
		self.assertEqual(parser().parse_args(command + ["--nn-stat-export", "yes"]).nn_stat_export, "yes")
		self.assertEqual(parser().parse_args(command + ["--nn_stat_export", "no"]).nn_stat_export, "no")

	def test_cli_configures_gpu_load_policy(self):
		defaults = parser().parse_args(["--model", "AirNet"])
		strict = parser().parse_args(["--model", "AirNet", "--gpu-busy-policy", "fail"])

		self.assertEqual(defaults.gpu_busy_policy, "warn")
		self.assertEqual(defaults.gpu_utilization_limit, 20.0)
		self.assertEqual(defaults.gpu_memory_limit_percent, 20.0)
		self.assertEqual(strict.gpu_busy_policy, "fail")

	def test_cli_supports_diagnostic_onnx_profiling(self):
		args = parser().parse_args(["--model", "AirNet", "--enable-onnx-profiling"])

		self.assertTrue(args.enable_onnx_profiling)

	def test_cli_selects_strict_onnx_provider(self):
		for mode in ("cpu", "cuda", "tensorrt", "openvino"):
			with self.subTest(mode=mode):
				args = parser().parse_args(["--model", "AirNet", "--onnx-provider", mode])
				self.assertEqual(_inference_parameters(args)["onnx_execution_mode"], mode)

	def test_cli_supports_camera_emulation_and_rate(self):
		args = parser().parse_args(["--model", "AirNet", "--emulate-camera", "--camera-rate-hz", "24"])

		self.assertTrue(args.emulate_camera)
		self.assertEqual(args.camera_rate_hz, 24.0)
		with TemporaryDirectory() as prefix:
			camera_executable = Path(prefix) / "lib" / "image_tools" / "cam2image"
			camera_executable.parent.mkdir(parents=True)
			camera_executable.touch()
			with patch("ament_index_python.packages.get_package_prefix", return_value=prefix) as lookup:
				command = _camera_emulator_command(args)
			lookup.assert_called_once_with("image_tools")

		self.assertEqual(
			command,
			[
				str(camera_executable),
				"--ros-args",
				"--log-level",
				"WARN",
				"-p",
				"burger_mode:=true",
				"-p",
				"frequency:=24.0",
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
				"/image:=/camera/image_raw",
			],
		)

	def test_gpu_preflight_detects_utilization_and_memory_contention(self):
		assessment = assess_gpu_load(
			[{
				"index": 0,
				"name": "Test GPU",
				"memory_total_mb": 10000,
				"memory_used_mb": 5000,
				"util_percent": 93,
			}]
		)

		self.assertTrue(assessment["available"])
		self.assertTrue(assessment["busy"])
		self.assertEqual(assessment["devices"][0]["memory_used_percent"], 50.0)
		self.assertEqual(len(assessment["warnings"]), 2)

	def test_gpu_preflight_reports_unavailable_sampler(self):
		assessment = assess_gpu_load(None)

		self.assertFalse(assessment["available"])
		self.assertFalse(assessment["busy"])
		self.assertTrue(assessment["warnings"])

	def test_pipeline_uses_current_python_for_ros_node(self):
		self.assertEqual(_inference_command()[1:], ["-m", "ab.bot.port", "--ros-args"])

	@patch("ab.bot.dataset_pipeline.subprocess.Popen")
	def test_readiness_wait_ends_when_inference_exits(self, popen):
		ready_process = popen.return_value.__enter__.return_value
		ready_process.communicate.side_effect = subprocess.TimeoutExpired("ros2", 0.1)
		ready_process.poll.return_value = None
		inference_process = Mock()
		inference_process.poll.side_effect = [None, 1]

		self.assertEqual(
			_wait_for_inference_readiness(inference_process, "/nn_bot/ready", 30.0),
			"Inference process exited before camera startup (status 1)",
		)
		ready_process.communicate.assert_called_once_with(timeout=0.1)
		ready_process.kill.assert_called_once_with()
		popen.return_value.__exit__.assert_called_once()

	def test_camera_timeout_has_actionable_failure_message(self):
		from ab.bot.runtime import CAMERA_DATA_TIMEOUT_EXIT_CODE

		self.assertEqual(
			_inference_failure_message(CAMERA_DATA_TIMEOUT_EXIT_CODE, "/camera/raw"),
			"No images received on /camera/raw. Start a camera publisher "
			"or use --emulate-camera.",
		)
		self.assertIsNone(_inference_failure_message(0, "/camera/raw"))

	def test_adaptive_average_pool_exports_and_matches_torch(self):
		try:
			import onnxruntime
			import torch
		except ImportError as error:
			self.skipTest(str(error))

		model = torch.nn.Sequential(
			torch.nn.AdaptiveAvgPool2d((6, 6)),
			torch.nn.Flatten(),
			torch.nn.Linear(3 * 6 * 6, 2),
		).eval()
		example = torch.randn(1, 3, 8, 8)
		expected = model(example).detach().numpy()
		_replace_adaptive_avg_pools(model, torch)

		with TemporaryDirectory() as directory:
			model_path = Path(directory) / "adaptive_pool.onnx"
			torch.onnx.export(
				model,
				example,
				str(model_path),
				opset_version=17,
				input_names=["input"],
				output_names=["output"],
				dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
				dynamo=False,
			)
			session = onnxruntime.InferenceSession(
				str(model_path), providers=["CPUExecutionProvider"]
			)
			actual = session.run(None, {"input": example.numpy()})[0]

		self.assertTrue(
			torch.allclose(
				torch.from_numpy(actual), torch.from_numpy(expected), atol=1e-6
			)
		)

	def test_merge_profile_preserves_onnx_timing_and_adds_backend_metrics(self):
		with TemporaryDirectory() as directory:
			args = SimpleNamespace(results_dir=Path(directory), dataset="cifar-10")
			path = args.results_dir / "AirNet" / f"robot_cifar-10_{socket.gethostname()}.json"
			path.parent.mkdir(parents=True)
			path.write_text(json.dumps({
				"valid": True,
				"dataset": "cifar-10",
				"duration": 456,
				"unit": "Robot Hardware",
				"inference_time_scope": "image_preprocessing_through_output_publish",
				"latency_ns": {"avg": 456.0},
				"onnxruntime_latency_ns": {"avg": 123.0, "samples": [123.0]},
				"onnxruntime_inference_time_scope": "session_run_only",
				"measurement_conditions_valid": True,
				"run_complete": True,
				"preprocessing_provenance_valid": True,
				"performance_measurement_valid": True,
				"onnxruntime_profiling_enabled": False,
				"measurement_quality_errors": [],
				"device_analytics": {
					"timestamp": "ort-time",
					"onnxruntime_version": "test-ort",
					"providers": ["CPUExecutionProvider"],
				},
			}))
			profile = {
				"cpu_duration": 200, "cpu_min_duration": 190, "cpu_max_duration": 210,
				"cpu_median_duration": 200, "cpu_p95_duration": 209, "cpu_p99_duration": 209,
				"cpu_std_dev": 10.0, "cpu_runs": 20, "cpu_error": None,
				"cpu_runs_ns": [200] * 20,
				"gpu_duration": 100, "gpu_min_duration": 95, "gpu_max_duration": 105,
				"gpu_median_duration": 100, "gpu_p95_duration": 105, "gpu_p99_duration": 105,
				"gpu_std_dev": 5.0, "gpu_runs": 20, "gpu_error": None,
				"gpu_runs_ns": [100] * 20,
				"npu_duration": None, "npu_min_duration": None, "npu_max_duration": None,
				"npu_std_dev": None, "npu_runs": 0, "npu_error": None,
				"duration": 100, "unit": "Test GPU", "iterations": 20,
				"warmup_runs": 10, "torch_cpu_threads": 4, "torch_gpu_name": "Test GPU",
				"cpu_finite": True, "gpu_finite": True, "cpu_gpu_match": True,
				"cpu_gpu_max_abs_error": 0.0, "cpu_gpu_top1_match": True,
				"cpu_gpu_rtol": 1e-2, "cpu_gpu_atol": 2e-3,
				"pytorch_onnx_match": True, "pytorch_onnx_max_abs_error": 0.0,
				"gpu_onnx_match": True, "gpu_onnx_max_abs_error": 0.0,
				"total_ram_kb": 100, "free_ram_kb": 40, "available_ram_kb": 50,
				"cached_kb": 10, "in_dim_0": 1, "in_dim_1": 3,
				"in_dim_2": 32, "in_dim_3": 32, "torch_version": "test-torch",
				"task": "img-classification", "metric": "accuracy",
				"training_accuracy": 0.9, "checkpoint_repository": "test-repo",
				"checkpoint_epoch": 50,
				"device_analytics": {"cpu_info": {}, "gpu_info": {}, "timeline": [], "profile": {}},
				"onnxruntime_consistency_providers": ["CPUExecutionProvider"],
				"gpu_preflight_snapshot": [{"index": 0, "util_percent": 2}],
				"gpu_preflight": {"available": True, "busy": False, "warnings": []},
			}
			self.assertTrue(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertEqual(
				record["onnxruntime_latency_ns"], {"avg": 123.0, "samples": [123.0]}
			)
			self.assertEqual(record["latency_ns"], {"avg": 456.0})
			self.assertEqual(record["cpu_duration"], 200)
			self.assertEqual(record["cpu_p99_duration"], 209)
			self.assertEqual(record["gpu_duration"], 100)
			self.assertEqual(record["pytorch_cpu_runs"], 20)
			self.assertEqual(record["pytorch_cuda_runs"], 20)
			self.assertEqual(record["pytorch_cpu_backend"], "PyTorch CPU")
			self.assertEqual(record["pytorch_cuda_backend"], "PyTorch CUDA")
			self.assertEqual(record["gpu_p95_duration"], 105)
			self.assertEqual(record["gpu_p99_duration"], 105)
			self.assertIsNone(record["npu_duration"])
			self.assertEqual(record["npu_runs"], 0)
			self.assertEqual(record["duration"], 456)
			self.assertEqual(record["unit"], "Robot Hardware")
			self.assertEqual(
				record["inference_time_scope"],
				"image_preprocessing_through_output_publish",
			)
			self.assertEqual(record["pytorch_duration"], 100)
			self.assertEqual(record["pytorch_unit"], "Test GPU")
			self.assertEqual(
				record["pytorch_inference_time_scope"], "pytorch_cuda_forward_only"
			)
			self.assertEqual(record["onnxruntime_provider"], "CPUExecutionProvider")
			self.assertEqual(record["profile_version"], 8)
			self.assertEqual(
				record["onnxruntime_active_providers"], ["CPUExecutionProvider"]
			)
			self.assertEqual(
				record["onnxruntime_consistency_providers"],
				["CPUExecutionProvider"],
			)
			self.assertEqual(len(record["gpu_runs_ns"]), 20)
			self.assertEqual(
				record["gpu_preflight"]["pytorch"]["assessment"]["busy"],
				False,
			)
			self.assertTrue(record["measurement_conditions_valid"])
			self.assertTrue(record["inference_correctness_valid"])
			self.assertTrue(record["performance_measurement_valid"])
			self.assertTrue(record["preprocessing_provenance_valid"])
			self.assertEqual(record["device_analytics"]["onnxruntime_timestamp"], "ort-time")
			self.assertEqual(
				record["nn_stat"],
				{
					"task": "img-classification",
					"dataset": "cifar-10",
					"epoch": 50,
					"metric": "acc",
					"accuracy": 0.9,
					"duration": 123 / 1_000_000_000,
					"nn": "AirNet",
					"accuracy_source": "checkpoint_training_accuracy",
					"duration_unit": "seconds_per_inference",
					"duration_source": "session_run_only",
				},
			)
			nn_stat_csv = path.with_name(f"{path.stem}_nn_stat.csv")
			self.assertFalse(nn_stat_csv.exists())
			args.nn_stat_export = "yes"
			self.assertTrue(_merge_profile("AirNet", args, profile))
			with nn_stat_csv.open(newline="", encoding="utf-8") as csv_file:
				nn_stat_row = next(csv.DictReader(csv_file))
			self.assertEqual(
				{key: nn_stat_row[key] for key in (
					"task", "dataset", "epoch", "metric", "accuracy", "nn"
				)},
				{
					"task": "img-classification",
					"dataset": "cifar-10",
					"epoch": "50",
					"metric": "acc",
					"accuracy": "0.9",
					"nn": "AirNet",
				},
			)
			self.assertTrue(record["valid"])
			self.assertEqual(
				record["nn_stat"]["duration"], 123 / 1_000_000_000
			)

			record["warmup_convergence"] = {"converged": False}
			record["measurement_conditions_valid"] = True
			record["measurement_quality_errors"] = []
			path.write_text(json.dumps(record))
			self.assertFalse(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertIn(
				"Warm-up convergence check did not converge",
				record["measurement_quality_errors"],
			)

			record["warmup_convergence"] = {"converged": True}
			record["measurement_conditions_valid"] = True
			record["measurement_quality_errors"] = []
			path.write_text(json.dumps(record))
			self.assertTrue(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())

			record["deadline_ms"] = 33.0
			record["end_to_end_latency_ns"] = {"p99": 59_000_000.0}
			record["measurement_conditions_valid"] = True
			record["measurement_quality_errors"] = []
			path.write_text(json.dumps(record))
			self.assertFalse(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertIn(
				"end-to-end p99 59.000 ms exceeds deadline 33.000 ms",
				record["measurement_quality_errors"],
			)

			record["end_to_end_latency_ns"] = {"p99": 30_000_000.0}
			record["measurement_conditions_valid"] = True
			record["measurement_quality_errors"] = []
			path.write_text(json.dumps(record))
			self.assertTrue(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())

			record["device_analytics"]["providers"] = [
				"CUDAExecutionProvider",
				"CPUExecutionProvider",
			]
			path.write_text(json.dumps(record))
			self.assertTrue(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertIsNone(record["onnxruntime_provider"])
			self.assertEqual(
				record["onnxruntime_active_providers"],
				["CUDAExecutionProvider", "CPUExecutionProvider"],
			)
			for mode, provider, status in (
				("cuda", "CUDAExecutionProvider", "strict CUDA execution; CPU EP fallback disabled"),
				("tensorrt", "TensorrtExecutionProvider", "strict TensorRT execution; CPU EP fallback disabled"),
				("openvino", "OpenVINOExecutionProvider", "strict OpenVINO CPU execution; ONNX Runtime CPU EP fallback disabled"),
			):
				with self.subTest(mode=mode):
					record["onnxruntime_execution_mode"] = mode
					record["onnxruntime_requested_providers"] = [provider]
					record["device_analytics"]["providers"] = [provider, "CPUExecutionProvider"]
					path.write_text(json.dumps(record))
					self.assertTrue(_merge_profile("AirNet", args, profile))
					record = json.loads(path.read_text())
					self.assertEqual(record["onnxruntime_provider"], provider)
					self.assertEqual(record["onnxruntime_provider_status"], status)
					self.assertEqual(record["onnxruntime_consistency_providers"], ["CPUExecutionProvider"])
			record["onnxruntime_execution_mode"] = "auto"
			path.write_text(json.dumps(record))

			record.pop("nn_stat")
			path.write_text(json.dumps(record))
			nn_stat_csv.unlink()
			_write_nn_stat_exports(path, "AirNet")
			self.assertIn("nn_stat", json.loads(path.read_text()))
			self.assertFalse(nn_stat_csv.exists())
			_write_nn_stat_exports(path, "AirNet", nn_stat_export="yes")
			self.assertIn("nn_stat", json.loads(path.read_text()))
			self.assertTrue(nn_stat_csv.is_file())
			_write_nn_stat_exports(path, "AirNet", record, nn_stat_export="no")
			self.assertIn("nn_stat", json.loads(path.read_text()))
			self.assertFalse(nn_stat_csv.exists())

			profile["cpu_finite"] = False
			profile["pytorch_onnx_match"] = False
			self.assertTrue(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertTrue(record["valid"])
			self.assertEqual(record["duration"], 456)
			self.assertEqual(record["unit"], "Robot Hardware")
			self.assertEqual(record["pytorch_duration"], 100)
			self.assertEqual(record["pytorch_unit"], "Test GPU")
			profile["gpu_preflight"]["busy"] = True
			self.assertFalse(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertIn("GPU preflight detected a busy GPU", record["error_message"])
			self.assertFalse(nn_stat_csv.exists())
			profile["gpu_preflight"]["busy"] = False
			record.update({"valid": True, "synthetic_input": True, "dropped_frames": 5})
			path.write_text(json.dumps(record))
			self.assertFalse(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertIn(
				"5 estimated synthetic camera frame(s) exceeded the 0.500% loss tolerance",
				record["error_message"],
			)
			self.assertFalse(nn_stat_csv.exists())
			record.update(
				{
					"valid": True,
					"synthetic_input": False,
					"dropped_frames": None,
					"measurement_conditions_valid": True,
					"measurement_quality_errors": [],
					"onnxruntime_profiling_enabled": True,
				}
			)
			path.write_text(json.dumps(record))
			self.assertFalse(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertTrue(record["measurement_conditions_valid"])
			self.assertTrue(record["inference_correctness_valid"])
			self.assertFalse(record["performance_measurement_valid"])
			self.assertIn(
				"ONNX Runtime profiling is enabled",
				record["performance_quality_errors"][-1],
			)
			record.update(
				{
					"valid": True,
					"onnxruntime_profiling_enabled": False,
					"preprocessing_provenance_valid": False,
					"measurement_conditions_valid": True,
					"measurement_quality_errors": [],
				}
			)
			path.write_text(json.dumps(record))
			self.assertFalse(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertTrue(record["measurement_conditions_valid"])
			self.assertTrue(record["inference_correctness_valid"])
			self.assertFalse(record["performance_measurement_valid"])
			self.assertIn(
				"Preprocessing manifest is missing",
				record["performance_quality_errors"][-1],
			)

	def test_merge_profile_accepts_correct_cpu_without_cuda(self):
		with TemporaryDirectory() as directory:
			args = SimpleNamespace(results_dir=Path(directory), dataset="cifar-10")
			path = args.results_dir / "AirNet" / f"robot_cifar-10_{socket.gethostname()}.json"
			path.parent.mkdir(parents=True)
			path.write_text(json.dumps({
				"valid": True,
				"dataset": "cifar-10",
				"duration": 123,
				"unit": "Robot Hardware",
				"inference_time_scope": "image_preprocessing_through_output_publish",
				"onnxruntime_latency_ns": {"avg": 123.0, "samples": [123.0]},
				"onnxruntime_inference_time_scope": "session_run_only",
				"measurement_conditions_valid": False,
				"run_complete": True,
				"preprocessing_provenance_valid": True,
				"measurement_quality_errors": [],
				"failed_frames": 2,
				"clock_inconsistency_frames": 0,
				"last_frame_error": "RuntimeError: dropped frame",
				"latency_ns": {"avg": 123.0},
				"device_analytics": {"providers": ["CPUExecutionProvider"]},
			}))
			profile = {
				"cpu_duration": 200, "cpu_min_duration": 190, "cpu_max_duration": 210,
				"cpu_median_duration": 200, "cpu_p95_duration": 209, "cpu_p99_duration": 209,
				"cpu_std_dev": 10.0, "cpu_runs": 20, "cpu_error": None,
				"cpu_runs_ns": [200] * 20,
				"gpu_duration": None, "gpu_min_duration": None, "gpu_max_duration": None,
				"gpu_median_duration": None, "gpu_p95_duration": None, "gpu_p99_duration": None,
				"gpu_std_dev": None, "gpu_runs": 0, "gpu_error": "CUDA is not available",
				"gpu_runs_ns": [],
				"npu_duration": None, "npu_min_duration": None, "npu_max_duration": None,
				"npu_std_dev": None, "npu_runs": 0, "npu_error": None,
				"duration": 200, "unit": "CPU", "iterations": 20,
				"warmup_runs": 10, "torch_cpu_threads": 4, "torch_gpu_name": None,
				"cpu_finite": True, "gpu_finite": None, "cpu_gpu_match": None,
				"cpu_gpu_max_abs_error": None, "cpu_gpu_top1_match": None,
				"cpu_gpu_rtol": 1e-2, "cpu_gpu_atol": 2e-3,
				"pytorch_onnx_match": True, "pytorch_onnx_max_abs_error": 0.0,
				"gpu_onnx_match": None, "gpu_onnx_max_abs_error": None,
				"total_ram_kb": 100, "free_ram_kb": 40, "available_ram_kb": 50,
				"cached_kb": 10, "in_dim_0": 1, "in_dim_1": 3,
				"in_dim_2": 32, "in_dim_3": 32, "torch_version": "test-torch",
				"task": "img-classification", "metric": "accuracy",
				"training_accuracy": 0.9, "checkpoint_repository": "test-repo",
				"checkpoint_epoch": 50,
				"device_analytics": {"cpu_info": {}, "gpu_info": {}, "timeline": [], "profile": {}},
				"onnxruntime_consistency_providers": ["CPUExecutionProvider"],
				"gpu_preflight_snapshot": None,
				"gpu_preflight": {"available": False, "busy": False, "warnings": []},
			}
			self.assertFalse(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertFalse(record["valid"])
			self.assertEqual(
				record["inference_time_scope"],
				"image_preprocessing_through_output_publish",
			)
			self.assertIn("CUDA is not available", record["error_message"])
			self.assertIn("2 image frame(s) failed", record["error_message"])
			self.assertEqual(record["failed_frames"], 2)

			record["failed_frames"] = 0
			record["measurement_conditions_valid"] = True
			record["measurement_quality_errors"] = []
			record["valid"] = True
			record["clock_inconsistency_frames"] = 1
			path.write_text(json.dumps(record))
			self.assertFalse(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertFalse(record["valid"])
			self.assertIn("1 image frame(s) had inconsistent ROS clocks", record["error_message"])

			record["clock_inconsistency_frames"] = 0
			record["measurement_conditions_valid"] = True
			record["measurement_quality_errors"] = []
			record["valid"] = True
			path.write_text(json.dumps(record))
			self.assertTrue(_merge_profile("AirNet", args, profile))
			record = json.loads(path.read_text())
			self.assertTrue(record["valid"])
			self.assertEqual(record["duration"], 123)
			self.assertEqual(record["unit"], "Robot Hardware")
			self.assertEqual(record["pytorch_duration"], 200)
			self.assertEqual(record["pytorch_unit"], "CPU")
			self.assertEqual(
				record["pytorch_inference_time_scope"], "pytorch_cpu_forward_only"
			)
			self.assertIsNone(record["error_message"])


if __name__ == "__main__":
	unittest.main()
