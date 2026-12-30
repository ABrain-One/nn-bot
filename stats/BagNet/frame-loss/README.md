# Does buffering prevent frame loss when the executor stalls?

Increasing the image history depth from 1 to 5 recovered many results
during forced 110 ms stalls. **It did not improve delivery by the 33 ms
deadline during those stalls.** The deeper queue retained older images,
so a larger share of results arrived late.

## Observations

Each row combines two trials. The 96-frame column group covers the three
source frames immediately following each of 32 probe callbacks. We verified
that these were exactly the frames stamped during the measured sleeps.
Controls used the same source offsets with no injected sleep.

| Sleep | Depth | Missing / 96 | Late / 96 | On time / 96 | Missing / 480 | Late / 480 | All misses / 480 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 ms | 1 | 4 | 0 | 92 | 22 | 0 | 22 |
| 0 ms | 5 | 1 | 0 | 95 | 9 | 0 | 9 |
| 110 ms | 1 | 64 | 2 | 30 | 111 | 2 | 113 |
| 110 ms | 5 | 5 | 65 | 26 | 45 | 65 | 110 |

At depth 1, **30 of 32 stalls** had the same sequence. The first two
frames never appeared at callback entry and the third arrived on time.
At depth 5, **26 of 32 stalls** yielded two late results followed by one
on time. The first two images have already aged more than 33 ms by
the end of a typical pause. The sequence is consistent with the shallow
queue replacing pending images and the deeper queue processing a backlog.
We did not instrument DDS cache evictions directly.

Across all 1,920 scored frames, every missing key disappeared before
callback entry. Every callback produced a publication and every publication
reached the subscriber. Outside the forced pauses, the stalled trials
still lost 47 of 384 frames at depth 1 and 40 of 384 at depth 5.
The whole-trial miss counts under stalls were similar at the two depths
(57 vs 57 in round 1 and 56 vs 53 in round 2).

## Limits

All eight trials flagged a busy GPU and a CPU temperature reading of at
least 85 °C. These are exploratory CPU experiments on a shared workstation.
We retained all trials, including those with performance quality warnings.
The probes demonstrate one way to produce pre-callback loss. The
[historical 163-frame loss](../tf32-off-delivery/README.md#why-the-idle-result-needs-care)
remains unexplained. Its traces cannot distinguish middleware loss,
executor scheduling delays or queue replacement. Keep the default queue
depth pending isolated repetitions with reader-side reception and
executor timing recorded separately.

## Design

On 29 December 2026 we replayed the same BagNet model, preprocessing
manifest and street recording as the [outlier session](../tf32-off-delivery/README.md).
The runner checks all three SHA-256 digests. Each of eight fresh ROS 2 Humble
trials used CPU inference with four ONNX threads, logical CPUs 0–3, Fast DDS,
best-effort image delivery, no tracker, 480 source frames at 30 Hz and
a 33 ms receipt deadline. We scored frames 121–360, including missing keys.
Depth 1 is the normal live image subscription setting. Depth 5 changes
only the length of its KEEP_LAST history.

The experimental node sleeps **after** the trigger callback publishes,
blocking its single-threaded executor while the separate publisher continues.
It triggers on the first callback at or beyond 4.2 s from the first observed
source stamp and then at 0.5 s increments, 16 times. Control callbacks log
the same markers without sleeping. We reversed the four-cell order in the
second round to balance linear drift. The two rounds share one workstation
session and are descriptive repeats.

The exploratory window analysis takes the next three source frames after
each trigger, since 110 ms spans about three frame intervals. Indexing the
source log retains frames never observed at callback entry. The full trial
includes another 192 frames outside those windows. A missing frame has no
subscriber receipt. A late frame has a first receipt more than 33 ms after
its source stamp. Each counts once as a deadline miss.

## Reproduction

From the repository root with the [CPU environment](../../../README.md#set-up-ros-and-python),
use the archived [traces](traces.zip) to verify the [counts](trials.csv)
without ROS processes or the original input files.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_frame_loss.py
```

For a new session, prepare the files listed in [protocol.json](protocol.json),
choose an unused ROS domain and new output paths, and run

```bash
source /opt/ros/humble/setup.bash
taskset -c 0-3 .venv/bin/python -m scripts.frame_loss --domain 136 --output nn-bot-results/loss-new
.venv/bin/python -m scripts.analyze_frame_loss nn-bot-results/loss-new --output nn-bot-results/loss-archive
```

Each ZIP directory contains source, inference and subscriber traces, the
trial result with quality warnings, and probe triples in nanoseconds
(trigger source stamp, pause start, pause end). The archiver checks
the actual queue depth and recomputes scores against raw timing reports
before writing the smaller archive.
