# AirNet and BagNet crossover pilots

On 26 December 2026, both previously untested model and clip combinations
completed all planned trials. AirNet replayed the derived street traffic clip.
BagNet replayed OpenCV's `vtest.avi`. SHA-256 hashes for both models, both
preprocessing manifests, and both clips matched the earlier archives.
[AirNet archive](../../AirNet/four-backend-delivery/README.md) ·
[BagNet archive](../../BagNet/three-backend-delivery/README.md)

Each pairing ran once per backend with the tracker off and once with it on.
The trials used strict CPU, OpenVINO, and TensorRT on the same Ryzen 7 7800X3D
and RTX 4090 workstation, with four physical CPU cores and four inference
threads. ROS 2 Humble used Fast DDS and local discovery. The source published
480 frames at 30 Hz. The scorer evaluated frames 121–360 against a 33 ms
subscriber deadline.

| Model and clip | Workload | CPU misses | OpenVINO misses | TensorRT misses |
| --- | --- | ---: | ---: | ---: |
| AirNet and street traffic | Idle | 31 / 240 | 3 / 240 | 2 / 240 |
| AirNet and street traffic | Tracking | 78 / 240 | 3 / 240 | 16 / 240 |
| BagNet and `vtest.avi` | Idle | 5 / 240 | 1 / 240 | 2 / 240 |
| BagNet and `vtest.avi` | Tracking | 12 / 240 | 11 / 240 | 8 / 240 |

Recomputing delivery from the source and subscriber traces reproduced all 12
miss counts. All 172 missed frames were missing before the inference callback.
Every GPU preflight flagged a busy GPU, and all 57 GPU monitor samples showed
compute processes outside the replay. The trials establish that both pairings
run and score with all three backends under shared workstation load. Backend
performance comparisons require a controlled rerun.

After both pilots, 12 GPU checks over approximately three minutes still
showed unrelated compute. The controlled four-pair rerun and qualification
of a higher-contention setting remain pending.

[Trial records](trials.csv) · [GPU summary](gpu-summary.json) ·
[AirNet protocol](airnet-street-protocol.json) · [BagNet protocol](bagnet-vtest-protocol.json)

The raw frame traces, ROS reports, launch commands, and GPU samples are in the
local `nn-bot-results/crossover-2026-12-26/baseline/` directory.
