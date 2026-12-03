# NN-Bot

NN-Bot runs and benchmarks ONNX vision models in ROS 2. The inference node
reads images from a camera topic, preprocesses them, and runs the model with
ONNX Runtime. It publishes the model's first output on a result topic.

Benchmark reports break down inference and ROS processing time so you can
compare CPU and CUDA runs and count deadline misses. Frame tracing follows
each image from the camera publisher to the results subscriber and shows
where frames were lost. [Benchmark report guide](#read-a-benchmark-report)

Start with an existing ONNX file or use the NN-Dataset pipeline to export a
trained model with its preprocessing settings and verify the export against
PyTorch. You can benchmark against a live camera or use a synthetic camera to
try the pipeline without a robot. The same ROS 2 demo runs directly on Linux
and in Docker, with either CPU or NVIDIA CUDA inference.

[Native Linux demo](#run-the-demo-directly-on-linux) ·
[Docker demo](#run-the-demo-in-docker) ·
[Use a live camera](#run-one-onnx-model) · [Tests](#tests)

## Evaluation evidence

One ROS 2 Humble Docker run used AirNet on an RTX 4090 and measured 120
synthetic frames at about 30 Hz over 3.97 seconds. The committed report
records these results. [AirNet Docker CUDA report](stats/AirNet/docker-cuda/robot_cifar-10_nn-bot-docker-cuda.json)

| Metric | Result |
| --- | ---: |
| Host-side ONNX Runtime call, p99 / maximum | 0.511 / 0.579 ms |
| Synthetic image stamp to result publication, p99 / maximum | 5.049 / 5.664 ms |
| Source-to-publication deadline misses at 33 ms | 0 of 120 measured frames |

The recorded run passed the node's performance checks. Model correctness
validation is pending in that report. The demo writes a separate
`camera-to-subscriber.json` for subscriber timing. Physical-robot operation
remains unverified.

## Setup

### Run the demo in Docker

The Docker demo runs a synthetic 30 Hz camera, AirNet inference on CPU, and
a results subscriber in one container. [ROS official Docker image guide](https://github.com/docker-library/docs/tree/master/ros#how-to-use-this-image)

From the repository root, make sure `_work/onnx/cifar-10/` contains
`AirNet.onnx` and `AirNet.preprocess.json`. If you need both files, follow the
[AirNet export steps](#run-nn-dataset-models) with `--export-only`.

```bash
docker build -t nn-bot:humble-demo .
mkdir -p nn-bot-results
docker run --rm --init --network none \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$PWD/_work/onnx/cifar-10,dst=/models,readonly" \
    --mount "type=bind,src=$PWD/nn-bot-results,dst=/results" \
    nn-bot:humble-demo
```

The demo publishes 160×120 `rgb8` images at 30 Hz, skips five startup frames,
warms up for ten inferences, and measures 120 inferences. It prints a sample
ROS result, the inference p99, and the p99 from the synthetic image stamp to
diagnostic subscriber callback entry. Check `deadline_missed_frames` in the
trace summary for the 33 ms deadline result. The source window spans the
first and last measured inference timestamps. Each run saves its logs and
JSON reports in a fresh `nn-bot-results/run-*` directory.

#### Run the demo on an NVIDIA GPU

Install and configure the NVIDIA Container Toolkit on the Linux host. Check
that `docker run --rm --runtime=nvidia --gpus all ubuntu:22.04 nvidia-smi -L`
lists your GPU before running the demo. [NVIDIA setup guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

From the repository root, use the same AirNet files as the CPU demo.

```bash
docker build --target cuda -t nn-bot:humble-demo-cuda .
mkdir -p nn-bot-results
docker run --rm --init --runtime=nvidia --gpus all --network none \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$PWD/_work/onnx/cifar-10,dst=/models,readonly" \
    --mount "type=bind,src=$PWD/nn-bot-results,dst=/results" \
    nn-bot:humble-demo-cuda
```

The CUDA target packages ONNX Runtime GPU and its CUDA dependencies. It
starts the same demo with `--onnx-provider cuda`, which requires the CUDA
provider and disables CPU execution-provider fallback for graph placement.
Check `onnxruntime_provider` for `CUDAExecutionProvider` in the saved AirNet
report. ROS message handling and preprocessing run on the CPU. The inference
timing measures the host-side ONNX Runtime call.

#### Where Docker sits

Docker Engine starts the ROS 2 processes inside the container. The image
packages ROS 2 Humble, Python, NN-Bot, and ONNX Runtime. The host's Linux
kernel schedules the processes on the workstation's CPU and manages memory
and I/O, so host load and CPU limits can affect the timings.
[Docker container model](https://docs.docker.com/learn/content/what-is-a-container/) ·
[Docker resource constraints](https://docs.docker.com/engine/containers/resource_constraints/)

```mermaid
flowchart TB
    subgraph Demo[NN-Bot container]
        Camera[Synthetic camera] -->|ROS 2 image topic| Inference[NN-Bot inference node]
        Inference -->|Model call| Runtime[ONNX Runtime]
        Inference -->|ROS 2 result topic| Subscriber[Results subscriber]
    end
    Docker[Docker Engine] -. Starts .-> Demo
    Demo --> Kernel[Shared workstation Linux kernel]
    Kernel --> Hardware[Workstation CPU and memory]
```

ROS 2 middleware delivers the images and results between processes inside
the container. The demo's `--network none` setting leaves only a loopback
network interface, so the measured path stays on one workstation. The
container reads the ONNX model and preprocessing manifest from the mounted
`/models` directory and writes reports to the mounted `/results` directory.
[Docker network isolation](https://docs.docker.com/engine/network/drivers/none/)

#### Reporting the container demo

Use the container to reproduce the **local ROS 2 baseline**. Keep the
`run-*` directory, including `camera-to-subscriber.json`, `source.jsonl`,
`inference.jsonl`, and `subscriber.jsonl`. Save the built image with
`docker image save` or record its registry digest. Record the Git revision,
the SHA-256 hashes of `AirNet.onnx` and `AirNet.preprocess.json`, and the exact
run command. Include the host CPU, GPU and driver where applicable, kernel,
container resource limits, network mode, input rate, and ONNX Runtime
settings. Rebuilding the same tag can pull in newer dependencies.
[Docker image digests](https://docs.docker.com/dhi/explore/security-concepts/digests/)

Report p99 and maximum latency for both the ONNX Runtime call and the
image-stamp-to-subscriber path. Report how many source frames were late or
missing. Check the raw receipt log for duplicate frame keys when evaluating
one result per input. To measure Docker's effect,
compare native and container runs on the same host with the same software
versions, input, and CPU allocation. For robot-level timing, measure again on
the target hardware with its camera, network, and normal workload.
[Benchmark report fields](#read-a-benchmark-report)

### Install the VM tools on the workstation

For an Ubuntu 22.04 VM demo, install the QEMU and libvirt packages on the
x86-64 Ubuntu workstation. Run this from the repository root.

```bash
sudo apt update
xargs -r -a requirements-vm-apt.txt sudo apt install
```

In the guest, follow the ROS and Python setup below. [Ubuntu virtualization guide](https://ubuntu.com/server/docs/how-to/virtualisation/libvirt/)

### Set up ROS and Python

These commands assume Ubuntu 22.04, ROS 2 Humble, and the system Python 3.10.
The node uses `rclpy`, `sensor_msgs`, `std_msgs`, and `cv_bridge`. The dataset
pipeline needs `image_tools` when it starts its own camera.

If you still need ROS, the install script sets up Humble Desktop and the
development tools. It uses `sudo` to configure apt and upgrade system
packages. [install-ros.sh](install-ros.sh)

Run the following from the repo root. Keep `--system-site-packages` so the
virtual environment can import ROS. This example installs the CPU runtime.

```bash
sudo apt install python3-venv ros-humble-cv-bridge
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In each new terminal, source `/opt/ros/humble/setup.bash` and then
`.venv/bin/activate`. The `python -m` examples run straight from the repo. If
you want a ROS package build, install `python3-colcon-common-extensions` and
run these two commands as well.

```bash
colcon build --symlink-install
source install/setup.bash
```

Package installs also provide `nn-bot`, `nn-bot-pipeline`, and
`nn-bot-camera-emulator`.

### CUDA setup

For native CUDA inference, use a separate virtual environment with the NVIDIA
driver installed. `requirements.txt` lists the CPU ONNX Runtime wheel, so
install the shared requirements and the GPU wheel as follows in Bash.

```bash
nvidia-smi
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages _work/venv-cuda
source _work/venv-cuda/bin/activate
python -m pip install -r <(sed '/^onnxruntime>=/d' requirements.txt) \
    -r requirements-gpu.txt
```

Provider enumeration with `onnxruntime.get_available_providers()` checks wheel
capabilities. Run in explicit `cuda` mode to check initialization with your
model, then confirm `onnxruntime_provider` in the report. On Jetson, use a
wheel that matches your JetPack and CUDA versions. Package installs can use
`pip install '.[cpu]'` or `pip install '.[gpu]'` in separate environments.

### Run the demo directly on Linux

Activate the [CPU environment](#set-up-ros-and-python) or the
[CUDA environment](#cuda-setup). Place `AirNet.onnx` and
`AirNet.preprocess.json` together in `_work/onnx/cifar-10/`. The
[export steps](#run-nn-dataset-models) generate both files.

```bash
python -m ab.bot.demo --model "$PWD/_work/onnx/cifar-10/AirNet.onnx" \
    --onnx-provider cpu --results-dir "$PWD/nn-bot-results/native-cpu"
```

For the NVIDIA run, use `--onnx-provider cuda` and a separate results directory
such as `nn-bot-results/native-cuda`. Both runs start the synthetic camera and
diagnostic subscriber and save the same report files as the Docker demo.

### NN-Dataset setup

Install the dataset dependencies together so pip resolves PyTorch,
torchvision, and NumPy against NN-Dataset's requirements. On a CPU-only machine,
include the PyTorch CPU wheel index.

```bash
python -m pip install -r requirements-dataset.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
```

On a CUDA machine, run `python -m pip install -r requirements-dataset.txt` and
use a CUDA-enabled PyTorch build compatible with your NN-Dataset version.
Use this environment for model export and a separate inference environment to
run the exported ONNX model. NN-Dataset can install the CPU `onnxruntime`
distribution. For a CUDA benchmark through the dataset pipeline, install the
dataset dependencies first, then replace the ONNX Runtime distributions with
the GPU wheel.

```bash
python -m pip uninstall -y onnxruntime onnxruntime-gpu
python -m pip install -r requirements-gpu.txt
```

If ROS Humble reports `_ARRAY_API not found` or
`numpy.core.multiarray failed to import` from `cv_bridge` or OpenCV, restore
the project's NumPy 1.x and `ml-dtypes` versions in the active virtual
environment.

```bash
python -m pip install 'numpy>=1.24.4,<2' 'ml-dtypes>=0.5.4,<0.6'
```

The pipeline loads model classes from a checkout of NN-Dataset and fetches
epoch-50 checkpoints and metadata from Hugging Face. Clone NN-Dataset next to
this repo once, then set `PYTHONPATH` in each shell that runs the pipeline.

```bash
git clone --depth 1 https://github.com/ABrain-One/nn-dataset.git ../nn-dataset
export PYTHONPATH="$PWD:$PWD/../nn-dataset${PYTHONPATH:+:$PYTHONPATH}"
```

## Run one ONNX model

Start your camera driver and point the node at its `sensor_msgs/msg/Image`
topic. Use an encoding that `cv_bridge` can convert to `rgb8`, such as `rgb8`
or `bgr8`. The node subscribes with best-effort, volatile, keep-last QoS at
depth one. The ONNX model needs one rank-4 image input that supports batch
size one.

```bash
python -m ab.bot.port --ros-args \
    -p model_path:=/path/to/model.onnx \
    -p input_topic:=/camera/image_raw \
    -p output_topic:=/nn_bot/output \
    -p onnx_execution_mode:=cpu
```

Use `onnx_execution_mode:=cuda` with the GPU environment. If the driver is
configured for 30 Hz, set `-p camera_rate_hz:=30.0` to enable input-rate and
timestamp-gap checks. Set the camera's actual publish rate through the driver.
Look for a `std_msgs/Float32MultiArray` on `/nn_bot/output`. With the defaults,
the node skips 10 frames, runs 10 warm-up inferences, then measures 500.
It writes `stats/<model>/robot_<dataset>_<hostname>.json` and keeps publishing
until you press Ctrl+C. The dataset label defaults to `custom`. Set
`exit_after_benchmark:=true` if you want it to stop after writing the report.

Put `<model>.preprocess.json` next to the ONNX file, or set
`preprocessing_manifest` to point elsewhere. Without the file, the node
uses nearest-neighbor resize and scales RGB values by `1/255` by default.
`input_scale`, `input_mean`, and `input_std` control that fallback. The node
takes NCHW or NHWC inputs and publishes raw values. Set
`output_normalization:=l2` if your subscriber expects L2-normalized values.

## Run NN-Dataset models

Once the dataset environment is ready, try AirNet with a synthetic camera.
[NN-Dataset setup](#nn-dataset-setup)

```bash
python -m ab.bot.dataset_pipeline --model AirNet \
    --dataset cifar-10 \
    --emulate-camera \
    --camera-rate-hz 30
```

Look under `_work/onnx/<dataset>/` for the ONNX file and its preprocessing
manifest. The pipeline checks the export against PyTorch on one transformed
sample, so the first run may need to download the dataset. By default, each
available PyTorch backend gets 10 warm-ups and 500 timed runs. ROS skips 10
startup frames, warms up for 10 inferences, then measures 500.

`--emulate-camera` runs `image_tools/cam2image` in burger-pattern mode at
640×480 RGB, with reliable QoS and a keep-last depth of five. For a real
camera, drop that flag and set `--input-topic` to the camera's topic. The node
uses best-effort QoS for that subscription. If you know the camera's frame
rate, pass it with `--live-camera-rate-hz` to check the rate and estimate drops.

If you just need the exported model for deployment, use `--export-only`.

```bash
python -m ab.bot.dataset_pipeline --model AirNet \
    --dataset cifar-10 \
    --export-only
```

Then point the inference node at that export.

```bash
python -m ab.bot.port --ros-args \
    -p model_path:="$PWD/_work/onnx/cifar-10/AirNet.onnx" \
    -p input_topic:=/camera/image_raw \
    -p output_topic:=/nn_bot/output \
    -p dataset:=cifar-10
```

Use `--limit 3` to try the first three matching models. Omit the flag to run
the full set.

```bash
python -m ab.bot.dataset_pipeline --all-models --dataset cifar-10 --limit 3
```

When you rerun a command, the pipeline can reuse a complete, valid report
that matches its cache checks. Use a fresh `--results-dir` when changing
benchmark settings such as rate, deadline, iteration count, or thread count.
The reuse checks cover only part of the benchmark configuration. Use
`--force` to export and benchmark again in the existing directory.
`--benchmark-repeats 3` gives each model a fresh inference process per round.
The model order rotates, and the reports go under `benchmark-*/repeat-*/`.

### Preprocessing and correctness

The manifest records how the ROS node prepares images for the model. The
pipeline records supported torchvision transforms, skips random horizontal
flips, and raises an error for unsupported transforms. Use `--input-scale`
to set pixel scaling or pass `--input-mean` and `--input-std` together to set
normalization. The node applies operations in file order. Resize can target
the shorter edge (`shorter`) or exact dimensions (`exact`). The manifest can
also include a `grayscale` step.

```json
{
  "version": 1,
  "operations": [
    {"type": "resize", "size": 128, "mode": "shorter", "interpolation": "bilinear"},
    {"type": "center_crop", "size": 128},
    {"type": "to_tensor", "scale": 0.00392156862745098},
    {"type": "normalize", "mean": [0.4914, 0.4822, 0.4465], "std": [0.247, 0.2435, 0.2616]}
  ]
}
```

On one transformed dataset sample, the pipeline compares PyTorch CPU and
CUDA outputs when CUDA is available (`rtol=0.01, atol=0.002`). It also
compares the PyTorch CPU output with ONNX Runtime's CPU output
(`rtol=0.001, atol=0.0001`). The report includes finiteness checks and, for
classification-shaped outputs, PyTorch CPU/CUDA top-class agreement. These
checks describe numerical agreement on that sample. Evaluate classifier
accuracy separately on labeled images from the target camera.

## Read a benchmark report

| Field | What it measures in frame mode |
| --- | --- |
| `onnxruntime_latency_ns` | Host time for `session.run()`. With CUDA I/O binding it covers binding, transfers, and inference. |
| `latency_ns` | From the start of image conversion until the node publishes the result. |
| `callback_latency_ns` | From the start of the callback until the node publishes. |
| `end_to_end_latency_ns` | From the image header timestamp until the node publishes. |
| `source_to_callback_latency_ns` | From the image header timestamp until the inference callback starts. |
| `camera_to_consumer_latency_ns` | From the image header timestamp until the listener gets the result. Find this in the trace summary. |

Header-based timings require timestamps in a common clock domain. A physical
capture-to-consumer measurement also requires a driver header stamp that
represents image acquisition. The report skips frames with missing timestamps
and counts timestamps ahead of callback or publish time in
`clock_inconsistency_frames`.

The default deadline is 33 ms. In the ROS report, `deadline_missed_frames`
counts measured pipeline times over the deadline.
`source_to_publish_deadline_missed_frames` uses the image header timestamp as
the start and result publication as the end. In the trace summary,
`deadline_missed_frames` counts both late and missing receipts in the selected
source window. Subscriber latency is calculated from the earliest receipt for
each matched frame key.

Before comparing two runs, check `measurement_conditions_valid`. If it failed,
look at `error_message` and `measurement_quality_errors` for the reason. The
node uses gaps between image timestamps to estimate drops when it knows the
expected rate. It allows up to 0.5% estimated loss and checks that the input
reaches 95% of the expected wall-clock rate. It also checks clocks, CPU and GPU
conditions, warm-up, and node-side p99 against the deadline. Check the trace
for subscriber delivery and the individual deadline miss counts.

`performance_measurement_valid` requires passing those checks, loading a
preprocessing manifest, and running with ONNX profiling off. The ROS
inference node can publish with legacy preprocessing, in which case
`preprocessing_provenance_valid` is false. The node leaves
`inference_correctness_valid` pending. The dataset pipeline fills it in after
comparing PyTorch and ONNX outputs and sets `valid` once both checks pass.

Use `input_shape` for the ONNX tensor layout. The four `in_dim_*` fields use
NN-Lite's batch, height, width, channels order. The `pytorch_cpu_*` and
`pytorch_cuda_*` fields come from the validation runs, as do the older
`cpu_runs` and `gpu_runs` fields.

### NN-Stat export

Valid pipeline runs include `nn_stat` in the benchmark JSON. The CSV export
defaults to `--nn-stat-export no`. Pass `--nn-stat-export yes` to write a
companion `_nn_stat.csv` for each valid benchmark.

```bash
python -m ab.bot.dataset_pipeline --model AirNet --dataset cifar-10 \
    --emulate-camera --nn-stat-export yes
```

Use the same model, provider, and results directory to export a CSV from a
compatible saved report. The pipeline can reuse that report without
rerunning inference. A cached run with export disabled keeps any CSV already
written for that report. A fresh benchmark replaces its previous output.

The CSV includes `task`, `dataset`, `epoch`,
`metric`, `accuracy`, `duration`, and `nn`, plus source and unit columns.
For `metric=acc`, the accuracy comes from the checkpoint metadata. In the
CSV, `duration` is mean ONNX Runtime host time in seconds per image. In the
main JSON, `duration` covers the ROS pipeline.

With the NN-Stat Python package and pandas installed, aggregate the CSV with
`process_data`.

```python
import pandas as pd
from ab.stat.util.process_data import process_data

aggregated = process_data(pd.read_csv(
    "stats/AirNet/robot_cifar-10_<hostname>_nn_stat.csv"
))
```

## Benchmark controls

### Compare CPU and CUDA

Run each command in its corresponding CPU or CUDA environment with the
[NN-Dataset dependencies](#nn-dataset-setup). Give the runs different
directories so you can compare the reports side by side.

```bash
python -m ab.bot.dataset_pipeline --model AirNet --dataset cifar-10 \
    --emulate-camera --onnx-provider cpu --results-dir _work/provider-runs/cpu

python -m ab.bot.dataset_pipeline --model AirNet --dataset cifar-10 \
    --emulate-camera --onnx-provider cuda --results-dir _work/provider-runs/cuda
```

Pick the provider with `--onnx-provider` in the pipeline, demo, or standalone
replay, and with `onnx_execution_mode` in the ROS inference node. `auto` tries
CUDA first and allows CPU fallback. `cpu` selects only the CPU provider.
`cuda` requires CUDA and disables CPU execution-provider fallback for graph
placement. ONNX Runtime can still list CPU as a registered provider.

In a MobileNetV3 benchmark with the synthetic camera set to 30 Hz, ONNX
Runtime p99 was 13.09 ms on CPU and 1.33 ms on CUDA. The first CUDA
run had four estimated frame drops, enough to exceed the 0.5% limit. The
comparison uses the repeat that passed the frame-loss check. [CPU/CUDA comparison report](stats/MobileNetV3/provider-comparison/comparison-report.json)

To see where individual graph nodes ran, turn on `--enable-onnx-profiling`
and open `onnxruntime_profile`. Do that in a separate run because profiling
adds overhead and the report marks those timings as diagnostic.

```bash
python -m ab.bot.dataset_pipeline --model MobileNetV3 \
    --dataset cifar-10 --emulate-camera --enable-onnx-profiling \
    --results-dir _work/provider-diagnostics
```

With CUDA mode and CUDA-enabled PyTorch, you can use `--cuda-io-binding`
(`cuda_io_binding:=true` in ROS). Read `onnxruntime_cuda_stream_latency_ns`
for CUDA event timing on the compute stream. The host measurement includes
transfers, which are also timed separately in `onnxruntime_cuda_input_upload_ns`
and `onnxruntime_cuda_output_download_ns`.

### Make runs comparable

- **Threads and affinity.** The pipeline defaults to one ONNX intra-op thread
  (`--onnx-num-threads`). The ROS node defaults to `onnx_num_threads:=0`,
  so ONNX Runtime picks the thread count. Pin inference with `--cpu-affinity`
  or `--cpu-affinity-cpus`. In frame mode, you can keep the synthetic camera
  on separate available cores with `--camera-cpu-affinity-cpus`.
  The report records the requested `--allow-spinning` setting. Verify the
  runtime behavior before using that setting in a comparison.
- **Warm-up and duration.** With `--warmup-convergence-window 5 --warmup-runs 15
  --warmup-max-runs 60`, the node checks three consecutive five-sample medians
  after the first 15 warm-ups. If they still haven't settled by the 60th
  warm-up, the report records a quality error. `--min-measurement-seconds 30`
  keeps timing until at least 30 seconds and the iteration target are reached.
  The current report can mark the run incomplete when the duration target
  causes it to collect extra samples. As a workaround, leave the duration
  option at its default, choose an iteration target for the intended run
  length, and check `measurement_elapsed_seconds` afterward. Set
  `--model-timeout` to cover startup, warm-up, and measurement.
- **Frame and saturated modes.** In `frame` mode, the node measures inference
  as images arrive. `--measurement-mode saturated` runs ONNX back to back on
  a prepared input. In simulation, use `--use-sim-time` for the ROS simulation
  clock and `--real-time-factor` to record the requested factor. Look for
  `emulator` in the report for synthetic camera runs.
- **System load.** The GPU preflight checks for more than 20% utilization or
  memory use. Change the limits with `--gpu-utilization-limit` and
  `--gpu-memory-limit-percent`. With the default `--gpu-busy-policy warn`, the
  run continues and saves a report that flags the measurement as invalid.
  Use `--gpu-busy-policy fail` to skip profiling on a busy GPU.
  The report includes per-core CPU frequency and load,
  and can flag a `powersave` governor or a temperature of 85 °C or higher.
  If you request `--realtime-priority` or `--lock-memory`, check the report to
  see whether the OS granted it.

If you're checking how fast the camera can run, try 15, 20, 25, and 30 Hz in
separate directories. Keep the model, manifest, warm-up, iteration count,
and CPU/GPU settings the same. Start with `input_rate_target_met`,
`observed_input_rate_hz`, and `dropped_frames`, then compare latency.

### Set the CPU frequency governor on Linux

NN-Bot reads the governor from the system. Before you change it, check which
governors the machine supports and save the current policy.

```bash
cpupower frequency-info --governors
cpupower frequency-info --policy
```

If `performance` is available and every CPU policy currently uses
`powersave`, run this block in Bash from the activated virtual environment.
It restores `powersave` when the block exits.

```bash
(
    sudo cpupower frequency-set --governor performance || exit
    trap 'sudo cpupower frequency-set --governor powersave' EXIT
    python -m ab.bot.dataset_pipeline --model AirNet \
        --dataset cifar-10 --emulate-camera --camera-rate-hz 30
)
```

Check the governor on each CPU policy before and after the run.

```bash
grep -H . /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
```

If the CPU policies started with different governors, restore each policy
individually after the run.

## MobileNetV3 convolution and batch normalization experiment

Export MobileNetV3 with `--preserve-batchnorm` to test whether folding helps.
The fusion tool folds eligible Conv–BatchNormalization pairs and checks
that the outputs agree before saving a second ONNX file. Run these commands
from the dataset environment.
[NN-Dataset setup](#nn-dataset-setup)

```bash
mkdir -p _work
EXPERIMENT="$(mktemp -d _work/mobile-fusion-XXXXXX)"
mkdir -p "$EXPERIMENT/folded"
python -m ab.bot.dataset_pipeline --model MobileNetV3 --dataset cifar-10 \
    --export-only --preserve-batchnorm --onnx-dir "$EXPERIMENT/unfused"
python -m ab.bot.onnx_fusion "$EXPERIMENT/unfused/cifar-10/MobileNetV3.onnx" \
    "$EXPERIMENT/folded/MobileNetV3.onnx" \
    --threads 1 2 4 --samples 100 --repeats 3 > "$EXPERIMENT/fusion-comparison.json"
printf '%s\n' "$EXPERIMENT"
```

Open `fusion-comparison.json` to see how many pairs folded and the median of
the p99 timings across repeats. Compare folded and unfused rows at the same
thread count and optimization setting. When you move on to ROS, use the
same preprocessing manifest for both models.

## Frame tracing and replay

### Run a camera-to-consumer benchmark without a robot

Open three terminals at the repo root for inference, the results listener,
and the camera. Run this setup in each terminal. Set `MODEL_DIR` to the path
printed by the [MobileNetV3 export](#mobilenetv3-convolution-and-batch-normalization-experiment)
and use the same unused ROS domain and `RUN_DIR` in all three terminals.

```bash
source /opt/ros/humble/setup.bash
source .venv/bin/activate
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=114
MODEL_DIR=_work/mobile-fusion-REPLACE_ME
RUN_DIR="$MODEL_DIR/runs/round-1-baseline-folded-t1"
mkdir -p "$RUN_DIR"
```

Use a fresh `RUN_DIR` for each trial so the trace commands can create their
log files.

#### Terminal 1 — Inference node

Start the folded model first. Wait until you see `[NN_BOT_READY]`.

```bash
python -m ab.bot.port --ros-args \
    -p model_path:="$MODEL_DIR/folded/MobileNetV3.onnx" \
    -p preprocessing_manifest:="$MODEL_DIR/unfused/cifar-10/MobileNetV3.preprocess.json" \
    -p dataset:=cifar-10 -p results_dir:="$RUN_DIR" \
    -p input_topic:=/benchmark/camera -p output_topic:=/benchmark/results \
    -p onnx_execution_mode:=cpu -p onnx_num_threads:=1 \
    -p camera_rate_hz:=30.0 -p startup_drop_frames:=0 -p warmup_runs:=30 \
    -p iterations:=200 -p deadline_ms:=33.0 -p exit_after_benchmark:=false \
    -p trace_output_frames:=true -p inference_trace_path:="$RUN_DIR/inference.jsonl"
```

#### Terminal 2 — Results listener

Start the listener before the camera so it can catch the first results.

```bash
python -m ab.bot.frame_trace listen /benchmark/results "$RUN_DIR/consumer.jsonl"
```

#### Terminal 3 — Synthetic camera

Now start the camera. It sends 160×120 frames at 30 Hz and logs each frame
it publishes.

```bash
python -m ab.bot.synthetic_camera --ros-args \
    -p image_topic:=/benchmark/camera -p publish_rate_hz:=30.0 \
    -p width:=160 -p height:=120 \
    -p source_trace_path:="$RUN_DIR/source.jsonl"
```

#### Score the run

Give the camera at least 10 seconds and wait for the inference node to say it
saved the report. Press Ctrl+C in the camera tab first. Give any pending results
time to arrive, then stop the listener and inference node to close their logs.

Count frames from the source log so missing results are included in the score.
The command below scores rows 31 through 230, including both endpoints. Use
this window when the first 30 source frames covered all warm-ups and the log
has at least 230 rows. Run it after the processes have stopped.

```bash
python -m ab.bot.frame_trace summarize "$RUN_DIR/source.jsonl" "$RUN_DIR/consumer.jsonl" \
    --inference-log "$RUN_DIR/inference.jsonl" --first-frame 31 --last-frame 230 \
    --deadline-ms 33 > "$RUN_DIR/camera-to-consumer.json"
```

For the unfused run, point terminal 1 at
`"$MODEL_DIR/unfused/cifar-10/MobileNetV3.onnx"` and give all three tabs a fresh
`RUN_DIR`. Leave the camera, rate, deadline, and thread count as they were.
Use `onnxruntime_latency_ns.p99` from the ROS report to compare inference
times. Use `camera_to_consumer_latency_ns.p99` and `deadline_missed_frames`
from the trace summary to see what happened at the listener. The node saves
its timing report after the configured number of inferences and keeps
tracing. The trace summary covers the source rows you ask it to score.

### Compare with standalone inference

Run the same model and synthetic RGB sequence without ROS to get a workstation
baseline. The standalone command uses the same preprocessing, ONNX Runtime
settings, and output processing as the ROS node. It needs the Python runtime
dependencies from [Setup](#setup).

For the folded model above, use the same `MODEL_DIR` and `RUN_DIR`. Save
the standalone report after stopping the ROS processes. For a matched
inference comparison, check that the ROS node's `frame_observations` source
timestamps match source rows 31 through 230. An input lost before inference
can move the node's 200th measured frame past the trace window.

```bash
python -m ab.bot.standalone \
    --model "$MODEL_DIR/folded/MobileNetV3.onnx" \
    --preprocessing-manifest "$MODEL_DIR/unfused/cifar-10/MobileNetV3.preprocess.json" \
    --onnx-provider cpu --onnx-num-threads 1 \
    --width 160 --height 120 --frame-rate-hz 30 \
    --warmup-runs 30 --iterations 200 --deadline-ms 33 \
    > "$RUN_DIR/standalone.json"
```

Compare `onnxruntime_latency_ns` across matched runs. Report the standalone
`frame_to_result_latency_ns` and ROS `camera_to_consumer_latency_ns` with
their respective endpoints. The ROS path includes image message handling and
subscriber delivery. Use the same deadline and source frame window for both.
Standalone replay processes every frame in order. Its
`scheduled_to_result_latency_ns` also captures time spent falling behind the
requested cadence. The ROS trace counts missing results as deadline misses.

### Trace a replay or a physical camera

To match a result to its source frame, use `--trace-output-frames` in the
pipeline or `trace_output_frames:=true` in the ROS inference node. This adds
the source frame ID and timestamp to the first tensor dimension label.
Use a separate output topic for the benchmark if a subscriber needs the
original label. Set `inference_trace_path` to log arrivals and publishes
from the inference node. In frame mode, the pipeline picks a fresh trace
directory for you.

In the camera or replay publisher, call
`write_observation(stream, frame_key(image))` after a successful publish. At
the other end, use the listener above or record the time at callback entry
with `record_receipt(stream, message, received_ns)`. The source rows need
unique frame keys and positive timestamps. For a physical camera, verify the
driver's timestamp origin and clock alignment before scoring. If you log at
a relay, name the relay as the source for frame counts. For bag replay,
match the original stamps to a playback `/clock` or rebase them at replay
publication and report that endpoint. Pass `--use-sim-time` to the listener
when using the ROS simulation clock. For a multi-host run, use a shared ROS
domain, leave `ROS_LOCALHOST_ONLY` unset, and configure DDS discovery across
hosts.

Pass `--inference-log` to the summarizer to count frames lost before
inference, before publication, and after publication. Use the same logging
settings for runs you compare. Select the scored source rows independently of
inference arrivals for robot acceptance tests so missing frames at either
edge count toward the deadline.

### Compare configuration choices on held-out rounds

`ab.bot.replay_selection` picks configurations from rounds 1 and 2 and
compares them on rounds 3 and 4. One rule picks the lowest median host p99.
The other picks the lowest deadline miss rate and breaks ties with median
consumer p99.

For example, run folded and unfused MobileNetV3 at one and four threads
in each round under `baseline`. Each configuration needs a run for every
round and condition. Each run needs at least one received result for the
selector's consumer p99. The trace summary can still count misses when every
result is missing.

Keep each run in its own directory, such as `round-1-baseline-folded-t1`.
Use the snippet below to combine its ROS report and trace summary into
`result.json`. Change the round, condition, model variant, and thread count
to match the run.

```bash
python - "$RUN_DIR" 1 baseline folded 1 <<'PYTHON'
import json
from pathlib import Path
import sys

run_dir, round_number, condition, variant, threads = sys.argv[1:]
folder = Path(run_dir)
ros = json.loads(next(folder.glob("MobileNetV3/robot_*.json")).read_text())
trace = json.loads((folder / "camera-to-consumer.json").read_text())
record = {
    "round": int(round_number), "condition": condition, "variant": variant,
    "threads": int(threads), "frames": trace["source_frames"],
    "missing": trace["missing_frames"], "late": trace["late_received_frames"],
    "deadline_misses": trace["deadline_missed_frames"],
    "host_p99_ms": ros["onnxruntime_latency_ns"]["p99"] / 1e6,
    "consumer_p99_ms": trace["camera_to_consumer_latency_ns"]["p99"] / 1e6,
}
(folder / "result.json").write_text(json.dumps(record, indent=2) + "\n")
PYTHON
```

Once all four rounds are in place, run the comparison.

```bash
python -m ab.bot.replay_selection --calibration 1 2 --holdout 3 4 -- \
    "$MODEL_DIR"/runs/round-*/result.json > "$MODEL_DIR/selector-comparison.json"
```

### Compare CPU and CUDA delivery under load

Use the [CUDA environment](#cuda-setup) for both providers so the ONNX
Runtime build stays the same. Supply one video with at least 480 decodable
frames and the model with its preprocessing manifest. Choose an unused ROS
domain and adjust the CPU list to four physical cores on the test machine.

```bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
taskset -c 0-3 python -m ab.bot.replay_benchmark \
    --video "$VIDEO" --model _work/onnx/cifar-10/AirNet.onnx \
    --threads 4 --output nn-bot-results/delivery-under-load
```

Each of six rounds runs CPU and strict CUDA with and without a concurrent
ROS subscriber that tracks image features using OpenCV. The run order
reverses on alternating rounds. Every trial replays the same frames at
30 Hz and scores source frames 61–300 against a 33 ms deadline. Latency
starts at the image timestamp assigned immediately before replay
publication. The tracking node is a workstation proxy for concurrent
onboard perception. Repeat the experiment with the deployed robot workload
to measure that system.

`protocol.json` records the inputs and experiment settings. Each trial
saves its commands, ROS report, raw traces, and `result.json`. The latter
includes host-side ONNX Runtime p99 for completed inferences in the scored
source window. Subscriber deadline misses count late and missing results.
`comparison.json` uses rounds 1–3 to select providers with the two
rules above, then reports rounds 4–6 for both providers by load condition.
Compare miss counts across providers even if both calibration rules
selected the same one.

In the AirNet workstation study, both calibration rules selected CUDA.
With tracking active, held-out CPU runs missed 99 of 720 source frames and
CUDA runs missed 1 of 720. All of these misses occurred before the
inference callback. The median subscriber p99 for CPU under tracking load
was 25.95 ms, even though 99 source frames had no result.
[Comparison](stats/AirNet/held-out-delivery/comparison.json) ·
[Per-trial results](stats/AirNet/held-out-delivery/trials.csv) ·
[Protocol](stats/AirNet/held-out-delivery/protocol.json)

For the stationary robot smoke test, predefine two views with centered
toy airplane and automobile targets. Record the camera setup and expected
AirNet top-1 label for each view before the run. After warm-up, score 120
consecutive source frames per view with the live camera and onboard
computer. Confirm one on-time result per source frame and check the top-1
result for a preselected frame in each view. Use a separate labeled camera
dataset for an accuracy claim.

## Run in the background

The launcher uses the repository's `.venv`, keeps a benchmark running after
the shell closes, and writes its PID file and log to `_work/background/`.

```bash
NN_DATASET_ROOT="$PWD/../nn-dataset" bash scripts/run-background.sh \
    --model AirNet --dataset cifar-10 --input-topic /camera/image_raw
```

Follow the printed log path with `tail -f`. To stop the job, pass the PID in
the printed PID file to `kill`. The launcher tries to keep the machine awake
with a systemd lid and sleep inhibitor. If it can't get one, suspend can
pause the run. Put `--require-lid-inhibitor` before the pipeline arguments
to make the inhibitor a requirement.

## Tests

Source ROS and activate the CPU virtual environment before running pytest.
The suite needs `image_tools` for the camera-emulator command check and
`onnx` for generated test models. Install the optional
[NN-Dataset dependencies](#nn-dataset-setup) to cover the PyTorch export and
NN-Dataset preprocessing checks. `-rs` reports skipped tests.

```bash
sudo apt install ros-humble-image-tools
python -m pip install pytest onnx
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs
```

To include the ROS integration test, pick an unused local ROS domain. The
test drops an input and a result, sends an invalid image, and delays two more
results. It checks for five misses, with three in a row.

```bash
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=108 NN_BOT_RUN_ROS_TESTS=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs
```

Add `tests/test_frame_trace_ros.py` to run only the ROS integration test. It
generates its own ONNX model and runs on CPU. When running as a mapped user in
a container, set `ROS_LOG_DIR` to a writable directory such as
`/tmp/nn-bot-ros-log`.

## Repository layout

- [ab/bot/](ab/bot/) has the ROS nodes, export pipeline, and benchmark tools.
- [tests/](tests/) has the unit tests and ROS integration test.
- [stats/](stats/) has saved JSON reports, NN-Stat CSVs, and provider traces.
  Look in `_work/` for local model exports and temporary runs.
