# AirNet replay with OpenVINO and TensorRT

On 12 December 2026, NN-Bot processed the same recorded clip through both
backends in ROS 2 Humble on one workstation. OpenVINO ran on a Ryzen 7 7800X3D
with ONNX Runtime 1.23.0. TensorRT ran on an RTX 4090 with ONNX Runtime 1.23.2.
Both configurations used the same AirNet export, preprocessing manifest, and
four CPU cores.

Each of the six rounds ran both backends with the OpenCV tracker off and on.
The replay published at 30 Hz and scored source frames 61–300 against a 33 ms
subscriber deadline. The first three rounds were used for selection. The
table covers the last three rounds, with the median of the three per-trial
p99 values for each condition.

| Workload | Backend | Inference p99 | Subscriber p99 | Deadline misses |
| --- | --- | ---: | ---: | ---: |
| Tracker off | OpenVINO | 6.93 ms | 10.31 ms | 5 / 720 |
| Tracker off | TensorRT | 0.44 ms | 3.94 ms | 0 / 720 |
| Tracker on | OpenVINO | 10.50 ms | 14.32 ms | 1 / 720 |
| Tracker on | TensorRT | 0.45 ms | 6.67 ms | 5 / 720 |

Both calibration rules selected TensorRT. In the held-out rounds, TensorRT
had lower inference and subscriber p99 in both conditions. OpenVINO missed
fewer deadlines with the tracker on. All 11 held-out misses occurred in the
final round, and the missing frames never reached the inference callback.

All 24 GPU preflights passed. The monitor recorded 104 samples and observed
no outside GPU compute processes. An [earlier attempt](failed-attempt/README.md)
ended in round 4 after an idle OpenVINO trial lost 144 of 240 scored frames
before the inference callback. It produced no inference timing report.
The table covers only the fresh, complete rerun. These results cover recorded
input with a workstation tracking workload. Physical-robot delivery and
model accuracy remain separate tests.

[Protocol](protocol.json) records the inputs, hashes, versions, and trial
order. Checkout paths are relative to the repo and `$OPENVINO_PYTHON` stands for
the OpenVINO environment's interpreter. [Trial results](trials.csv) include
the active provider and GPU preflight from each node report.
[Comparison](comparison.json) and [GPU samples](gpu-state.jsonl) are copied
from the run. The raw traces and ROS logs are kept with the local run.
