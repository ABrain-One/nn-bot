# AirNet replay stopped in round 4 on 11 December 2026

The first 15 trials missed 12 of 3,600 scored frames. In trial 16,
OpenVINO with tracking off, **144 of 240 frames were missing** at the
inference callback. The node produced no timing report and the runner
stopped. Rounds 5 and 6 never ran. The [completed study](../README.md)
used a fresh session on 12 December and excluded this entire attempt.

The model, video, preprocessing and runner hashes match the
[rerun protocol](../protocol.json). Rescoring all 16 trials reproduced
their original delivery summaries. The [trial table](delivery.csv) lists
the trials in execution order. All missing frames were absent at callback
entry and no received result was late. The 70 GPU monitor samples recorded
no outside compute. The traces cannot establish the cause of the losses.

## What happened in trial 16

The publisher logged all 480 frames. Only 184 generated inference
callbacks. The runner requested 30 warm-up inferences and 300 measured
inferences. The 30th callback occurred at frame 87, so warm-up overlapped
the scoring window and only 154 callbacks remained for measurement.

For source frames 61–300, the replay rate was 30.000 Hz when rounded to
three decimals. The same 96 frame keys appeared at callback entry,
publication and subscriber receipt. Subscriber p99 was 11.92 ms among
those receipts. The longest gap was 12 consecutive misses. These counts
describe delivery during the failed attempt. They cannot supply the
missing inference p99 or a complete comparison of selection rules.

From the repository root, recompute the [original summary](replay-to-subscriber.json)
using the three unmodified trial logs.

```bash
trial=stats/AirNet/openvino-tensorrt-delivery/failed-attempt
python -m ab.bot.frame_trace summarize "$trial/source.jsonl" "$trial/subscriber.jsonl" \
    --inference-log "$trial/inference.jsonl" --first-frame 61 --last-frame 300 --deadline-ms 33
```
