# When a low subscriber p99 hides missing results

Both inference p99 and subscriber p99 were below 33 ms in all 60 held-out
trials. In **seven trials** fewer than 99% of published images produced a
result by that deadline. The 99% threshold was chosen after seeing the
initial data. This is an exploratory check across all backends and workloads.
The [primary outcome](../../README.md#evaluation-evidence) compares two
selection rules in the tracking condition only.

![Subscriber latency versus misses in the three held-out studies](held-out-trials.svg)

Each point represents one trial of 240 source frames. Some points overlap.
The vertical line marks 33 ms. The horizontal line marks a 1% miss rate.
Orange diamonds identify trials with three or more misses. The vertical
scale is linear through three misses and logarithmic above that. All
held-out misses in these studies were missing at inference callback entry.
Subscriber p99 includes only frames with a recorded receipt.

| Study | Trials below 99% on time | Misses / source frames | Maximum scheduling lateness | Minimum tracker coverage |
| --- | ---: | ---: | ---: | ---: |
| [AirNet, vtest](../AirNet/four-backend-delivery/README.md) | 4 / 24 | 85 / 5,760 | 2.21 ms | 197 / 240 |
| [BagNet, street](../BagNet/three-backend-delivery/README.md) | 1 / 18 | 8 / 4,320 | 1.66 ms | 238 / 240 |
| [BagNet, street, TF32 disabled](../BagNet/tf32-off-delivery/README.md) | 2 / 18 | 174 / 4,320 | 1.58 ms | 238 / 240 |

Scheduling lateness is the delay relative to the replay schedule just
before stamping an image. It falls outside the subscriber latency metric.
Tracker coverage counts the scored frame keys processed by the separate
tracking subscriber when active. Its minimum was 82.1% for AirNet. The
amount of tracking work varied across trials. In the last study,
[one idle CPU trial](../BagNet/tf32-off-delivery/README.md#why-the-idle-result-needs-care)
accounted for 163 of 174 held-out misses. These data describe separate
sessions, with different models, clips, candidate sets or precision policies.
Do not treat the trials as independent replications of a backend effect.

## Rebuild from a checkout

Run from the repository root with Python 3.10, NumPy, OpenCV, ONNX Runtime
CPU and Matplotlib. The tested versions were 1.26.4, 4.5.4, 1.23.2 and
3.5.1 respectively. The scorer imports the benchmark module but runs
offline without ROS, model files, a GPU or the original videos.

```bash
python -m scripts.reproduce_replays --output nn-bot-results/rebuilt --plot
```

Choose a new directory. Omit `--plot` to skip Matplotlib. The command
checks each SHA-256 digest and protocol, then recomputes all 120 trials
from the source, inference, subscriber and tracker streams plus the original
host timing samples matched by source stamp. It checks each result and
delivery summary before rerunning selection, validating the comparison
and rebuilding the paired reports and delivery curves. It compares
the regenerated CSV tables and paired JSON with the checked-in files.
The [summary](summary.csv) and figure above use the held-out halves only.
SVG rendering can vary with Matplotlib and fonts.

The archiver checks the GPU monitor logs for outside processes and
coverage. Across the three archived runs there were 513 samples. The
longest gap within a run was 5.08 seconds or less.

The three ZIP files preserve unmodified per-trial JSONL streams, original
trial scores, delivery summaries and the protocol. Each `node/robot_timing.json`
contains only the node fields needed for scoring. Full machine telemetry,
ROS logs, images and model weights are excluded.

| Study | Evidence | Checksum |
| --- | --- | --- |
| AirNet | [Traces](../AirNet/four-backend-delivery/traces.zip) | [SHA-256](../AirNet/four-backend-delivery/traces.sha256) |
| BagNet | [Traces](../BagNet/three-backend-delivery/traces.zip) | [SHA-256](../BagNet/three-backend-delivery/traces.sha256) |
| BagNet with TF32 disabled | [Traces](../BagNet/tf32-off-delivery/traces.zip) | [SHA-256](../BagNet/tf32-off-delivery/traces.sha256) |

The [interrupted OpenVINO attempt](../AirNet/openvino-tensorrt-delivery/failed-attempt/README.md)
used an earlier two-backend design. Its available delivery observations
remain separate from these complete campaigns.
