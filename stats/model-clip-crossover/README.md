# AirNet and BagNet crossover

The [protocol](protocol.md) crosses two models with two clips on CPU,
OpenVINO CPU and TensorRT. It uses the TF32-disabled settings tested on
the same 148 inputs for [AirNet](../AirNet/backend-parity/README.md)
and [BagNet](../BagNet/backend-parity/README.md). Only the three common
backends enter the comparison.

On 28 December 2026 the input checks passed. The first GPU check found
four other compute processes and 99% utilization. The launcher stopped
before publishing any frames. **No controlled crossover trials completed
in this attempt.** The [session manifest](preflight-2026-12-28/session.json)
and [preflight sample](preflight-2026-12-28/gpu-state.jsonl) record the
attempt. The [26 December pilots](pilot-2026-12-26/README.md) used a shared
GPU and are excluded from timing comparisons.

## Collect one session

Prepare the [CPU](../../README.md#set-up-ros-and-python),
[OpenVINO](../../README.md#openvino-setup) and [TensorRT](../../README.md#tensorrt-setup)
environments and export the TensorRT library path. Place the two ONNX
exports and manifests in `_work/onnx/cifar-10/`. Place the two matching
recordings in `_work/delivery-under-load/vtest.avi` and
`_work/delivery-under-load/street-traffic/street-traffic-768x576.avi`.
[Street clip preparation](../BagNet/three-backend-delivery/clip-provenance.json) ·
[OpenCV recording](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi)

Reserve the workstation, choose an unused ROS domain and a new output
directory, and run from the repository root. The following command runs
four campaigns serially for 144 trials total.

```bash
source /opt/ros/humble/setup.bash
session=nn-bot-results/crossover-01
_work/venv-tensorrt/bin/python -m scripts.run_crossover \
    --domain 130 --openvino-python "$PWD/_work/venv-openvino/bin/python" \
    --output "$session"
```

The launcher verifies both models, both manifests and both recordings
against the numerical checks. It samples GPU activity before each campaign
and roughly every five seconds during collection. Monitoring cannot detect
all short bursts or guarantee isolation from CPU load. A stopped attempt
keeps its logs and completed trials. Use a fresh directory for a new attempt.
For a compatibility check only, `--pilot` runs one round per pair without
selection. Use `--reverse` for the separately scheduled second session.

## Verify and archive

```bash
.venv/bin/python -m scripts.archive_replay "$session" --crossover \
    --output nn-bot-results/archive-01 --include-traces --plot
```

The archive requires four complete monitored campaigns from the same
session. The archiver checks that UTC samples begin by the first source
frame and extend to within ten seconds of the last, with no gaps longer
than ten seconds (two polling periods). The per-pair files contain the trials, calibration choices,
held-out differences and delivery curves. Each row of `contrasts.csv`
fixes one backend and workload, then subtracts the starting pair's miss
rate from the ending pair's rate in percentage points. Positive changes
mean more misses on the ending pair. The 24 contrasts are descriptive.
The archive can be [rescored offline](../held-out-replay/README.md#rebuild-from-a-checkout).
Pass its four pair directories as arguments to `scripts.reproduce_replays`.

For replication, check the session manifests and workload isolation before
using [independent-session analysis](../../README.md#uncertainty-and-independent-sessions)
on matching pair directories only.
