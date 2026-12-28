# BagNet replay on a separate street-camera clip

The transfer check ran 36 trials with BagNet across strict CPU, OpenVINO,
and TensorRT on the same workstation as the [AirNet study](../../AirNet/four-backend-delivery/README.md).
The three-backend matrix reflects BagNet's available strict providers. Its
CUDA-only initialization rejected operators assigned to CPU.

This session used the default TensorRT precision policy. In a later
[output check](../backend-parity/README.md), TensorRT retained top-1
agreement but exceeded the logit tolerance on 140 of 148 inputs.
We repeated the [36 trials with TF32 disabled](../tf32-off-delivery/README.md)
and report those timings separately.

The replay used the first 480 frames of *Street traffic.webm*, credited to
[Editor](https://www.youtube.com/user/Editor). We resized and padded the
frames to 768×576 and encoded the derived replay as MJPEG. The same 30 Hz
rate, four physical CPU cores, four inference threads, 33 ms subscriber
deadline, and frames 121–360 were used as in the AirNet study.
[Source video](https://commons.wikimedia.org/wiki/File:Street_traffic.webm) ·
[CC BY 3.0 license](https://creativecommons.org/licenses/by/3.0/) ·
[Clip preparation and hashes](clip-provenance.json)

In rounds 1–3, the inference-p99 rule chose CPU at 0.435 ms and the
deadline-based rule chose TensorRT with 0 of 1,440 misses. CPU recorded
13 of 1,440 calibration misses. In rounds 4–6 with tracking active, both
choices had 0 of 720 deadline misses, a difference of 0 percentage points.
TensorRT had a subscriber p99 of 5.79 ms and CPU had a subscriber p99 of
8.67 ms in that condition. With tracking off, CPU missed 1 frame and
TensorRT missed 5.

| Held-out workload | Backend | Inference p99 | Subscriber p99 | Deadline misses |
| --- | --- | ---: | ---: | ---: |
| Idle | CPU | 0.42 ms | 6.10 ms | 1 / 720 |
| Idle | OpenVINO | 0.58 ms | 3.65 ms | 1 / 720 |
| Idle | TensorRT | 0.44 ms | 3.45 ms | 5 / 720 |
| Tracking | CPU | 0.44 ms | 8.67 ms | 0 / 720 |
| Tracking | OpenVINO | 2.66 ms | 6.14 ms | 1 / 720 |
| Tracking | TensorRT | 0.45 ms | 5.79 ms | 0 / 720 |

The p99 values are medians across the three held-out trials. Subscriber p99
describes received results. Deadline counts include missing results and use
all scored source frames. The transfer check changed the model and recording
together, so the results describe their joint workload on this workstation.

Across the three held-out tracking rounds, the deadline-miss difference was
0 percentage points in each round. CPU's subscriber p99 exceeded TensorRT's
by 2.47, 3.30, and 3.46 ms. With tracking off, CPU's pooled miss rate was
0.56 percentage points lower. These are descriptive estimates from three
pairs, too few for a finite 95% confidence interval with the median method.
They come from one session. The tracking tie cannot establish equivalence
of the selection rules across independent sessions.
[Paired effects](analysis/paired-effects.json) ·
[Delivery curve data](analysis/delivery-curve.csv) ·
[BagNet delivery curve](analysis/delivery-curve.svg)

[Trial data](trials.csv) includes per-trial timing, delivery stages, and node
quality warnings. [Comparison](comparison.json) contains both selection
results. [Protocol](protocol.json) records the inputs and execution settings.
The GPU monitor took 160 samples and identified no unrelated GPU compute
processes. [GPU samples](gpu-state.jsonl)

The [trace bundle](traces.zip) supports [offline rescoring](../../held-out-replay/README.md).
The complete ROS reports, logs, and commands are in the local
`nn-bot-results/bagnet-street-transfer-FUWqU8/replay/` run directory.
