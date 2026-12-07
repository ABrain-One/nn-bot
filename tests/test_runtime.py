import unittest

import numpy as np

from types import SimpleNamespace

from ab.bot.runtime import (
    CpuTelemetryMonitor,
    device_name,
    dropped_frame_fraction,
    dropped_frames_between,
    dropped_frames_within_tolerance,
    get_cpu_affinity,
    header_to_publish_latency_ns,
    l2_normalize,
    load_preprocessing_manifest,
    message_stamp_ns,
    measurement_condition_warnings,
    preprocess_image,
    process_model_output,
    resolve_onnx_providers,
    sample_cpu_frequencies,
    sample_temperatures,
    set_cpu_affinity,
    summarize_onnxruntime_profile,
    synthetic_rgb_frame,
    timing_stats,
)


class RuntimeTests(unittest.TestCase):
    def test_resolves_strict_onnx_provider_modes(self):
        explicit_providers = {
            "cpu": "CPUExecutionProvider",
            "cuda": "CUDAExecutionProvider",
            "tensorrt": "TensorrtExecutionProvider",
            "openvino": "OpenVINOExecutionProvider",
        }
        for mode, provider in explicit_providers.items():
            with self.subTest(mode=mode):
                self.assertEqual(
                    resolve_onnx_providers(mode, explicit_providers.values()),
                    [provider],
                )

    def test_onnx_provider_mode_fails_when_requested_device_is_unavailable(self):
        with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider is unavailable"):
            resolve_onnx_providers("cuda", ["CPUExecutionProvider"])

    def test_auto_onnx_provider_mode_keeps_configured_priority(self):
        self.assertEqual(
            resolve_onnx_providers(
                "auto",
                ["CPUExecutionProvider"],
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            ["CPUExecutionProvider"],
        )

    def test_summarizes_onnx_node_execution_providers(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(json.dumps([
                {
                    "cat": "Node",
                    "name": "Conv_0_kernel_time",
                    "args": {"provider": "CUDAExecutionProvider", "op_name": "Conv"},
                },
                {
                    "cat": "Node",
                    "name": "Relu_1_kernel_time",
                    "args": {"provider": "CPUExecutionProvider", "op_name": "Relu"},
                },
                {"cat": "Session", "name": "session", "args": {}},
            ]))

            summary = summarize_onnxruntime_profile(path)

        self.assertEqual(
            summary["node_execution_event_counts"],
            {"CUDAExecutionProvider": 1, "CPUExecutionProvider": 1},
        )
        self.assertEqual(
            summary["unique_node_counts_by_provider"],
            {"CUDAExecutionProvider": 1, "CPUExecutionProvider": 1},
        )
        self.assertEqual(
            summary["operator_event_counts_by_provider"]["CUDAExecutionProvider"],
            {"Conv": 1},
        )

    def test_profile_summary_rejects_trace_without_provider_node_events(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(json.dumps([{"cat": "Session", "args": {}}]))

            with self.assertRaisesRegex(ValueError, "no provider-tagged node events"):
                summarize_onnxruntime_profile(path)

    def test_measurement_conditions_keep_governor_and_temperature_checks(self):
        warnings = measurement_condition_warnings(
            {
                "scaling_governor": "powersave",
                "cur_freq_mhz": 2250,
                "max_freq_mhz": 5050,
            },
            {"coretemp": [{"label": "Tctl", "current_c": 87.9}]},
        )

        self.assertEqual(
            warnings,
            [
                "CPU scaling governor is powersave",
                "Tctl temperature is at least 85 C",
            ],
        )

    def test_system_average_clock_does_not_invalidate_performance_governor_run(self):
        warnings = measurement_condition_warnings(
            {
                "scaling_governor": "performance",
                "cur_freq_mhz": 1500,
                "max_freq_mhz": 5050,
            },
            None,
        )

        self.assertEqual(warnings, [])

    def test_cpu_telemetry_monitor_samples_per_core_during_window(self):
        import time

        monitor = CpuTelemetryMonitor(sampling_interval_seconds=0.01)
        monitor.start()
        time.sleep(0.04)
        report = monitor.stop_and_report()

        self.assertGreaterEqual(report["sample_count"], 2)
        self.assertTrue(report["frequency_samples_are_diagnostic_only"])
        self.assertIsNotNone(report["measurement_window_seconds"])
        self.assertIsInstance(report["samples"][0]["per_core"], list)
        self.assertIsNotNone(report["samples"][0]["per_core"][0]["frequency_mhz"])

    def test_preprocesses_nchw_input_and_resizes(self):
        image = np.full((4, 6, 3), 255, dtype=np.uint8)

        result = preprocess_image(image, [1, 3, 2, 3])

        self.assertEqual(result.shape, (1, 3, 2, 3))
        np.testing.assert_array_equal(result, np.ones((1, 3, 2, 3), dtype=np.float32))

    def test_preprocesses_nhwc_input_with_normalization(self):
        image = np.full((2, 2, 3), 128, dtype=np.uint8)

        result = preprocess_image(image, [1, 2, 2, 3], scale=1.0, mean=[1, 2, 3])

        self.assertEqual(result.shape, (1, 2, 2, 3))
        np.testing.assert_array_equal(result[0, 0, 0], [127, 126, 125])

    def test_preprocesses_with_manifest_resize_and_normalization(self):
        image = np.full((2, 4, 3), 255, dtype=np.uint8)
        operations = [
            {"type": "resize", "size": 2, "mode": "shorter", "interpolation": "bilinear"},
            {"type": "center_crop", "size": 2},
            {"type": "to_tensor", "scale": 1.0 / 255.0},
            {"type": "normalize", "mean": [0.5] * 3, "std": [0.25] * 3},
        ]

        result = preprocess_image(image, [1, 3, 2, 2], operations=operations)

        np.testing.assert_array_equal(result, np.full((1, 3, 2, 2), 2.0, dtype=np.float32))

    def test_manifest_loader_rejects_unsupported_version(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.preprocess.json"
            path.write_text(json.dumps({"version": 99, "operations": []}))

            with self.assertRaisesRegex(ValueError, "Unsupported preprocessing manifest version"):
                load_preprocessing_manifest(path)

    def test_rejects_ambiguous_model_input_shape(self):
        with self.assertRaises(ValueError):
            preprocess_image(np.zeros((2, 2, 3)), [1, 7, 8, 9])

    def test_l2_normalizes_output(self):
        result = l2_normalize(np.array([[3.0, 4.0]], dtype=np.float32))

        np.testing.assert_allclose(result, [[0.6, 0.8]])
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0)

    def test_l2_normalization_preserves_zero_output(self):
        result = l2_normalize(np.zeros((1, 3), dtype=np.float32))

        np.testing.assert_array_equal(result, np.zeros((1, 3), dtype=np.float32))

    def test_model_output_is_raw_by_default_and_l2_is_opt_in(self):
        output = np.array([[3.0, 4.0]], dtype=np.float32)

        np.testing.assert_array_equal(process_model_output(output), output)
        np.testing.assert_allclose(process_model_output(output, "l2"), [[0.6, 0.8]])

    def test_timing_statistics_use_nanoseconds(self):
        stats = timing_stats([10, 20, 30], deadline_ns=25)
        self.assertEqual(stats["avg"], 20.0)
        self.assertEqual(stats["median"], 20.0)
        self.assertEqual(stats["p95"], 29.0)
        self.assertAlmostEqual(stats["p99"], 29.8)
        self.assertEqual(stats["min"], 10.0)
        self.assertEqual(stats["max"], 30.0)
        self.assertAlmostEqual(stats["std"], float(np.std([10, 20, 30])))
        self.assertEqual(stats["samples"], [10.0, 20.0, 30.0])
        self.assertEqual(stats["deadline_misses"], 1)

    def test_timing_statistics_handle_one_sample(self):
        self.assertEqual(
            timing_stats([10]),
            {
                "avg": 10.0,
                "median": 10.0,
                "p95": 10.0,
                "p99": 10.0,
                "min": 10.0,
                "max": 10.0,
                "std": 0.0,
                "samples": [10.0],
            },
        )

    def test_timing_statistics_keep_samples_and_report_percentiles(self):
        stats = timing_stats(list(range(1, 101)))

        self.assertEqual(len(stats["samples"]), 100)
        self.assertEqual(stats["median"], 50.5)
        self.assertAlmostEqual(stats["p95"], 95.05)
        self.assertAlmostEqual(stats["p99"], 99.01)
        self.assertEqual(stats["max"], 100.0)

    def test_cpu_affinity_helpers(self):
        affinity = get_cpu_affinity()
        if affinity is not None:
            self.assertIsInstance(affinity, list)
            self.assertTrue(len(affinity) > 0)
            # Setting to first available core should succeed
            self.assertTrue(set_cpu_affinity([affinity[0]]))
            self.assertIn(affinity[0], get_cpu_affinity())

    def test_sample_cpu_frequencies_and_temperatures(self):
        # Functions should execute without crashing and return dict or None
        freqs = sample_cpu_frequencies()
        self.assertTrue(freqs is None or isinstance(freqs, dict))
        temps = sample_temperatures()
        self.assertTrue(temps is None or isinstance(temps, dict))

    def test_device_name_is_not_empty(self):
        self.assertTrue(device_name())

    def test_synthetic_rgb_frame_has_camera_dimensions_and_changes(self):
        first = synthetic_rgb_frame(64, 48)
        next_frame = synthetic_rgb_frame(64, 48, frame_index=1)

        self.assertEqual(first.shape, (48, 64, 3))
        self.assertEqual(first.dtype, np.uint8)
        self.assertEqual(first[0, -1, 0], 255)
        self.assertEqual(first[-1, 0, 1], 255)
        self.assertFalse(np.array_equal(first, next_frame))

    def test_synthetic_rgb_frame_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            synthetic_rgb_frame(0, 48)

    def test_message_stamp_is_reported_in_nanoseconds(self):
        message = SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=34))
        )

        self.assertEqual(message_stamp_ns(message), 12_000_000_034)

    def test_header_latency_uses_only_consistent_ros_timestamps(self):
        self.assertEqual(header_to_publish_latency_ns(100, 110, 150), 50)

    def test_header_latency_is_missing_when_message_stamp_is_unset(self):
        self.assertIsNone(header_to_publish_latency_ns(0, 110, 150))

    def test_header_latency_rejects_timestamp_after_callback_or_publish(self):
        with self.assertRaisesRegex(ValueError, "clock domains may be inconsistent"):
            header_to_publish_latency_ns(120, 110, 150)
        with self.assertRaisesRegex(ValueError, "clock domains may be inconsistent"):
            header_to_publish_latency_ns(160, 150, 155)

    def test_dropped_frames_counts_gaps_at_configured_rate(self):
        period_ns = round(1_000_000_000 / 30)

        self.assertEqual(
            dropped_frames_between(1_000_000_000, 1_000_000_000 + period_ns, 30),
            0,
        )
        self.assertEqual(
            dropped_frames_between(1_000_000_000, 1_000_000_000 + 3 * period_ns, 30),
            2,
        )

    def test_dropped_frames_rejects_non_increasing_timestamps(self):
        with self.assertRaisesRegex(ValueError, "not increasing"):
            dropped_frames_between(100, 100, 30)

    def test_small_estimated_frame_loss_is_reported_but_within_tolerance(self):
        self.assertAlmostEqual(dropped_frame_fraction(1, 510), 1 / 511)
        self.assertTrue(dropped_frames_within_tolerance(1, 510))
        self.assertFalse(dropped_frames_within_tolerance(3, 510))


if __name__ == "__main__":
    unittest.main()
