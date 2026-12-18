# AirNet four-backend replay protocol

## Question and outcome

Does selecting the backend with the lowest inference p99 also minimize
camera-to-subscriber deadline misses under load? The primary outcome is the
difference between the two selection rules in held-out subscriber deadline
miss rate with the tracker on. Count a frame as a miss if the subscriber
receives its result more than 33 ms after the image timestamp or records no
receipt. Divide misses by all scored source frames. Report inference p99
around `session.run()` and subscriber p99 among received results as
secondary outcomes.

## Inputs and trial order

Use the AirNet ONNX export and preprocessing manifest from the output
agreement study. Replay OpenCV's `vtest.avi` on a reserved workstation with
ROS 2 Humble, Fast DDS, four physical CPU cores, and four ONNX Runtime
threads. Use strict CPU, OpenVINO CPU, CUDA with TF32 disabled, and TensorRT
with the repository's pinned environment. Record the CPU, GPU, driver,
software versions, and Git revision. Use the documented command with
`--first-scored-frame 121` and a fresh output directory.
[Run command](../../README.md#compare-all-four-inference-backends) ·
[Output agreement study](backend-parity/README.md) ·
[OpenCV sample video](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) ·
[Archived clip hash](openvino-tensorrt-delivery/protocol.json)

Run six rounds of eight trials. Each trial plays 480 frames at 30 Hz,
warms up for 30 inferences, and scores source frames 121–360 inclusive.
In odd rounds, run CPU, OpenVINO, CUDA, and TensorRT with the OpenCV
tracker off, then in the same backend order with it on. Reverse the
entire sequence in even rounds. Record background GPU activity throughout.
[Tracker implementation](../../ab/bot/replay_worker.py)

## Selection, exclusions, and reporting

- **Select on rounds 1–3.** Across both tracker conditions, pick the lowest
  median per-trial inference p99 and the lowest pooled subscriber deadline
  miss rate. Break miss-rate ties by median subscriber p99. Remaining ties
  use the backend name, as implemented in the selector.
- **Evaluate on rounds 4–6.** Report the primary difference in percentage
  points (inference-based choice minus miss-rate-based choice), the counts
  and rates for both tracker conditions, and per-round results for all four
  backends. If both rules select the same backend, report that agreement.
- **Retain late and missing frames.** Keep scorable trials with high miss
  counts and carry their node quality warnings into the report. Rerun the
  session in a new directory if the harness cannot score a planned trial,
  the provider or precision setting is wrong, or monitoring finds unrelated
  GPU compute. Keep the original attempt, the reason for the rerun, and any
  delivery counts from trials without valid inference timings.
- **Archive the run.** Retain `protocol.json`, `comparison.json`, all
  per-trial reports and raw traces, GPU activity logs, and `failures.json`
  where generated. Use the saved input hashes to identify the exact model,
  manifest, and recording. Scope the result to this workstation and clip.
