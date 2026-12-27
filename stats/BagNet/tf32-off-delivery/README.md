# BagNet delivery with TensorRT TF32 disabled

With tracking active, CPU missed **0 of 720** frames and TensorRT missed
**2 of 720**. The inference-p99 rule chose CPU and the deadline rule chose
TensorRT. The primary difference was **−0.28 percentage points** (CPU minus
TensorRT). Both misses occurred in round 5. This session provides no
evidence of an advantage for the deadline rule on the primary outcome.

On 27 December 2026, we ran the [follow-up protocol](protocol.md) on a
Ryzen 7 7800X3D and RTX 4090 workstation using ROS 2 Humble and Fast DDS.
We used the [same street recording](../three-backend-delivery/clip-provenance.json),
BagNet export and preprocessing manifest as the [earlier replay](../three-backend-delivery/README.md).
We set `NVIDIA_TF32_OVERRIDE=0` for the whole session after the
[output comparison](../backend-parity/README.md). Every TensorRT trial
logged that TF32 was disabled. The sessions also differ in collection time,
ROS domain and benchmark revision. The newer runner supports a variable
holdout length. Both sessions used three held-out rounds. We report them
separately and cannot attribute the delivery differences to TF32.

## Selection and held-out delivery

Across both workloads in rounds 1–3, the median inference p99 was
0.4335 ms on CPU, 0.4366 ms on TensorRT and 0.9902 ms on OpenVINO.
The three backends missed 5, 0 and 4 of 1,440 frames respectively.
We fixed both choices before evaluating rounds 4–6.

| Workload | Backend | Inference p99 | Subscriber p99 | Misses by round (4, 5, 6) | Total missed | Miss rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tracking | CPU | 0.44 ms | 9.15 ms | 0, 0, 0 | 0 / 720 | 0.00% |
| Tracking | OpenVINO CPU | 2.62 ms | 6.54 ms | 1, 1, 0 | 2 / 720 | 0.28% |
| Tracking | TensorRT | 0.45 ms | 6.23 ms | 0, 2, 0 | 2 / 720 | 0.28% |
| Idle | CPU | 0.42 ms | 6.51 ms | 3, 163, 0 | 166 / 720 | 23.06% |
| Idle | OpenVINO CPU | 0.86 ms | 4.65 ms | 1, 1, 1 | 3 / 720 | 0.42% |
| Idle | TensorRT | 0.43 ms | 3.48 ms | 1, 0, 0 | 1 / 720 | 0.14% |

Each p99 is the median of three trial p99 values. Inference timing covers
`session.run()`. Subscriber timing covers the interval from the image
stamp to the first result callback for frames with results. Each trial
scored all 240 source frames numbered 121–360. A missing result or a first
receipt after 33 ms counts as a miss.

The tracking miss-rate differences by round were 0, −0.83 and 0 percentage
points. Their median is zero, while the pooled difference is −0.28 points.
These are three consecutive pairs in one session. We cannot estimate how
the choices would perform across independent recalibrations from this run.
[Paired effects](analysis/paired-effects.json) ·
[Delivery curve](analysis/delivery-curve.svg) · [Curve data](analysis/delivery-curve.csv)

## Why the idle result needs care

The idle difference was **+22.92 percentage points**. One CPU trial
accounted for 163 of its 166 misses. In that trial the publisher logged
all 480 source frames. The scored window averaged 30.001 Hz. Only 77 of
240 frame keys appeared at the inference callback, and all 77 reached the
subscriber within 9.42 ms. The longest gap was 13 consecutive frames.
The traces locate the loss before callback entry. They cannot identify
its cause.

The node flagged estimated frame loss and low callback rate for this trial.
It failed the standalone performance checks. The replay still had a complete
source log, valid timing coverage and a measurable delivery outcome. We
retained the trial under the [scoring rules](../../AirNet/four-backend-protocol.md#selection-exclusions-and-reporting).
The node's loss estimates cover a longer window than the replay score.

Recompute this trial from the archived traces in the repository root.

```bash
trial=stats/BagNet/tf32-off-delivery/round-5-idle-cpu
python -m ab.bot.frame_trace summarize "$trial/source.jsonl" "$trial/subscriber.jsonl" \
    --inference-log "$trial/inference.jsonl" --first-frame 121 --last-frame 360 --deadline-ms 33
```

## Verification and reproduction

Rescoring all 36 trials from the raw logs reproduced the [trial table](trials.csv)
and [selection results](comparison.json). Of 8,640 scored source frames
including calibration, 183 were missing before the inference callback.
No received result was late or duplicated. All 36 GPU preflights reported
an available, idle GPU. None of the [159 monitor samples](gpu-state.jsonl)
showed unrelated GPU compute. Sampling at roughly five-second intervals
can miss short bursts. Eight trials had node performance warnings, retained
in the trial table.

The [recorded protocol](protocol.json) contains the file hashes, runtime
versions, schedule and original local paths. For another session, prepare
the [CPU](../../../README.md#set-up-ros-and-python),
[OpenVINO](../../../README.md#openvino-setup) and
[TensorRT](../../../README.md#tensorrt-setup) environments. Source ROS 2,
export the TensorRT library path and choose an unused ROS domain. Record
GPU activity separately throughout the run.

```bash
export ROS_DOMAIN_ID=129 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
NVIDIA_TF32_OVERRIDE=0 taskset -c 0-3 _work/venv-tensorrt/bin/python -m ab.bot.replay_benchmark \
    --model _work/onnx/cifar-10/BagNet.onnx \
    --video _work/delivery-under-load/street-traffic/street-traffic-768x576.avi \
    --providers cpu openvino tensorrt \
    --provider-python cpu "$PWD/.venv/bin/python" \
    --provider-python openvino "$PWD/_work/venv-openvino/bin/python" \
    --threads 4 --first-scored-frame 121 --output nn-bot-results/bagnet-tf32-off-replay
```

The [analysis command](../../../README.md#analyze-paired-rounds-and-delivery)
can reproduce the paired report using this archive alone. The complete raw
traces, timing reports, launch commands and logs remain in the local
`nn-bot-results/bagnet-tf32-off-2026-12-27/session-46y9kczw/replay/` directory.
