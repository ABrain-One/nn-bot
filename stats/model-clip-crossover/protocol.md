# Controlled replay of AirNet and BagNet on two clips

Plan written 28 December 2026 after the [shared-GPU pilots](pilot-2026-12-26/README.md)
and before starting the controlled crossover. This is a descriptive replication
on one workstation. The pilots establish compatibility only.

## Outcomes and scope

For each model and clip, compare the two rules on **tracking** in rounds 4–6.
Divide each selected backend's total deadline misses by its 720 scored source
frames. Subtract the deadline choice's rate from the inference choice's rate
and multiply by 100. A positive value favors the deadline rule. Report counts
and percentage points (pp), keeping shared choices and tied outcomes.
Use **1 pp** as a practical reference difference for this study, equivalent
to one more timely result per 100 published images. This is a reporting
choice, independent of any robot safety or accuracy requirement.

For each backend and workload also report the change in miss rate from
vtest to street within each model, and from AirNet to BagNet within each
clip. Keep the four cells separate. For every held-out trial, check whether
both p99s meet 33 ms while fewer than 99% of source frames arrive on time.
This secondary check originated in an exploratory analysis of earlier runs.
Report publisher scheduling lateness, tracker coverage, and losses by stage.
Tracking adds a subscriber as well as computation. These observations cannot
isolate the effects of optical flow, middleware, or callback scheduling.

## Fixed design

1. Use a reserved Ryzen 7 7800X3D and RTX 4090, ROS 2 Humble, Fast DDS,
   local discovery, cores 0–3, four ONNX Runtime threads and strict CPU,
   OpenVINO CPU and TensorRT. Set `NVIDIA_TF32_OVERRIDE=0` for all processes
   including engine construction. Verify model, preprocessing and video
   hashes against the [AirNet](../AirNet/backend-parity/tf32-disabled.json)
   and [BagNet](../BagNet/backend-parity/tf32-disabled.json) output checks.
2. Run BagNet/street, AirNet/vtest, AirNet/street, BagNet/vtest in sequence.
   Reverse that order in a second separately scheduled session. Each session
   contains four campaigns of 36 trials. Do not select or repeat a cell
   based on its observed advantage. Do not increase contention in response
   to low miss counts. Qualify changes to load in a separate study.
3. Use the same [trial design](../AirNet/four-backend-protocol.md) with
   the three common backends. In odd rounds use CPU, OpenVINO, TensorRT at
   idle, then with tracking. Reverse the entire sequence in even rounds.
   Publish 480 images at 30 Hz, warm up for 30 inferences and score frames
   121–360. The image stamp follows decoding. A miss means no subscriber
   receipt or a first receipt more than 33 ms after that stamp.
4. Within each campaign rank on rounds 1–3 across both conditions. Use the
   smallest median per-trial inference p99 for one rule. Use the lowest
   pooled miss rate for the other, breaking ties by median subscriber p99.
   Break remaining ties by backend name. Apply those fixed choices to
   rounds 4–6 only. Keep the time-ordered split even though six rounds
   balance the sequence only across the full campaign.

## Failures and uncertainty

Sample GPU compute before each campaign and about every five seconds
during it. Stop on outside or unidentified GPU compute or monitor failure.
Save each attempt in a new directory. A blocked preflight contributes no
trials. Keep every available delivery summary and the reason for any stop.
If source coverage, provider, precision, scoring window or timing validation
fails, report the partial evidence separately and repeat the complete
session. Never merge partial sessions. Keep scorable high-loss trials and
all node warnings. A complete source log with an empty, functioning receipt
log gives 240 misses. An absent log leaves delivery unknown. With undefined
p99, report delivery separately and withhold the session's selection result.
Never replace missing timing with zero or silently remove a candidate.

Treat consecutive rounds and all four cells from one workstation session
as dependent. Repeat calibration on another day after checking for shared
load, changes to the system and carryover. A different day alone does not
guarantee independence. Plan two complete sessions to assess repeatability.
Only if independent, compare each matching cell using
[`--independent-session`](../../README.md#uncertainty-and-independent-sessions).
Never count frames or the four cells as independent sessions.

For equal session sizes the conservative 95% half-width is
`100 × sqrt(2 × ln(40) / n)` pp before clipping. At two sessions this is
192.06 pp. Achieving ±1 pp by this method would require 73,778 independent
sessions. The planned study cannot resolve effects at that scale. Report
the individual results and avoid claims of equivalence or general superiority.
