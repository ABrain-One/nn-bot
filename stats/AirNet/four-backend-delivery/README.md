# AirNet four-backend replay results

The campaign completed all 48 trials in the [four-backend protocol](../four-backend-protocol.md)
on one Ryzen 7 7800X3D and RTX 4090 workstation. Each trial replayed
`vtest.avi` at 30 Hz, used four physical CPU cores and four ONNX Runtime
intra-op threads, and scored source frames 121–360 against a 33 ms subscriber
deadline. CUDA ran with TF32 disabled. Rounds 1–3 selected the backends and
rounds 4–6 evaluated those choices.

Both selection rules chose TensorRT. CUDA and TensorRT each missed 4 of
1,440 frames in calibration. TensorRT won the miss-rate tie with a median
subscriber p99 of 5.368 ms, compared with CUDA's 5.373 ms. TensorRT missed
0 of 1,440 held-out frames, so the two selection rules had a difference of
0 percentage points in the held-out tracking condition.

| Held-out workload | Backend | Inference p99 | Subscriber p99 | Deadline misses |
| --- | --- | ---: | ---: | ---: |
| Idle | CPU | 12.63 ms | 17.57 ms | 4 / 720 |
| Idle | OpenVINO | 6.02 ms | 9.41 ms | 5 / 720 |
| Idle | CUDA | 0.59 ms | 4.50 ms | 1 / 720 |
| Idle | TensorRT | 0.45 ms | 4.08 ms | 0 / 720 |
| Tracking | CPU | 18.29 ms | 22.29 ms | 74 / 720 |
| Tracking | OpenVINO | 10.02 ms | 13.75 ms | 1 / 720 |
| Tracking | CUDA | 0.66 ms | 6.92 ms | 0 / 720 |
| Tracking | TensorRT | 0.46 ms | 6.36 ms | 0 / 720 |

Each p99 in the table is the median of three per-trial p99 values. Subscriber
p99 describes received results. Deadline counts include missing results and
use all scored source frames. Every held-out miss in this campaign was a
missing result. The results describe local ROS 2 replay on this workstation
with this clip.

In the delivery curve with tracking active, CPU reached 646 of 720 source
frames (89.72%) by 33 ms. CUDA and TensorRT each reached 720 of 720.
The paired report records zero differences in each held-out round because
both rules selected TensorRT. This agreement gives no comparison between
different backends chosen by the rules. In the [BagNet follow-up](../../BagNet/tf32-off-delivery/README.md)
the two rules chose different backends.
[Paired effects](analysis/paired-effects.json) ·
[Delivery curve data](analysis/delivery-curve.csv) ·
[AirNet delivery curve](analysis/delivery-curve.svg)

[Trial data](trials.csv) includes per-trial provider, timing, delivery stages,
and node quality warnings. [Comparison](comparison.json) contains the
calibration and held-out selection results. [Protocol](protocol.json) records
the input hashes and execution settings. The GPU monitor took 194 samples
approximately five seconds apart and identified no unrelated GPU compute
processes. [GPU samples](gpu-state.jsonl)

The [trace bundle](traces.zip) supports [offline rescoring](../../held-out-replay/README.md).
The complete ROS reports, logs, and commands are in the local
`nn-bot-results/airnet-four-backend-ZK0Wga/replay/` run directory.
