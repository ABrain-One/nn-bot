# BagNet replay with TF32 disabled

This follow-up uses the BagNet configuration that passed the fixed-image
output check. Use the same model, preprocessing, street recording and ROS 2
settings as the [first BagNet study](../three-backend-delivery/README.md).
Set `NVIDIA_TF32_OVERRIDE=0` for the whole campaign, including TensorRT engine
construction. The earlier session used the default precision policy. Report
the sessions separately.

Run six rounds of strict CPU, OpenVINO CPU and TensorRT on cores 0–3 with
four inference threads. In odd rounds use that order first at idle and
then with tracking. Reverse the sequence in even rounds. Publish 480 images
at 30 Hz and score frames 121–360. A miss means the first result arrived
more than 33 ms after the replay stamp or never arrived.

Select on rounds 1–3 across both conditions. Compare the smallest median
inference p99 with the fewest pooled deadline misses, breaking miss-rate
ties by median subscriber p99 and remaining ties by backend name.
The primary result is the pooled **tracking** miss rate of the inference
choice minus that of the deadline choice, in percentage points, on rounds
4–6. Report the two counts, agreement of choices, idle delivery and p99
latencies. Treat the six consecutive rounds as one workstation session.
Use descriptive estimates and retain ties and adverse results.

Record background GPU activity about every five seconds. Retain the trial
counts and any quality warnings. Flag outside GPU compute, faulty input,
incorrect provider or precision, and incomplete trials. Save failed
attempts separately with their available delivery counts.
