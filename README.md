# NN-Bot

NN-Bot runs and benchmarks ONNX vision models in ROS 2. It preprocesses
images from a camera topic, runs the model with ONNX Runtime, and publishes
the model's first output on a result topic.

Benchmark reports break down inference and ROS processing time. Frame traces
track each image through to the results subscriber and count subscriber
deadline misses, including lost frames. [Benchmark report guide](#read-a-benchmark-report)

Use an existing ONNX file or export a trained NN-Dataset model with its
preprocessing settings and check the export against PyTorch. Benchmarks can
use live or synthetic camera input. The ROS 2 demo supports ONNX Runtime CPU,
OpenVINO on CPU, and CUDA or TensorRT on NVIDIA GPUs.

[Native Linux demo](#run-the-demo-directly-on-linux) ·
[Docker demo](#run-the-demo-in-docker) ·
[Use a live camera](#run-one-onnx-model) · [Tests](#tests)

## Evaluation evidence

### Does a low inference p99 predict on-time delivery?

On the Ryzen 7 7800X3D and RTX 4090 workstation, the AirNet CPU trials
with tracking had a median inference p99 of 18.29 ms. Among results that
arrived, the median subscriber p99 was 22.29 ms. Only 646 of 720 scored
source frames (89.72%) reached the subscriber within 33 ms. The 74 missing
frames never reached the inference callback. Timing starts immediately
before the replay publisher sends each image and ends at subscriber
callback entry. [AirNet delivery curve](stats/AirNet/four-backend-delivery/analysis/delivery-curve.svg)

Each study used rounds 1–3 to select backends. The table shows the choices
and their misses over 720 scored frames with tracking in rounds 4–6.
The difference subtracts the deadline choice's miss rate from the
inference choice's miss rate in percentage points (pp).

| Study | Inference-p99 choice | Deadline choice | Observed difference |
| --- | --- | --- | ---: |
| [AirNet on vtest](stats/AirNet/four-backend-delivery/README.md) | TensorRT, 0 | TensorRT, 0 | 0 pp |
| [BagNet on street traffic, default TensorRT](stats/BagNet/three-backend-delivery/README.md) | CPU, 0 | TensorRT, 0 | 0 pp |
| [BagNet on street traffic, TF32 disabled](stats/BagNet/tf32-off-delivery/README.md) | CPU, 0 | TensorRT, 2 | −0.28 pp |

AirNet's two rules selected the same backend. BagNet's rules chose
different backends that tied in the first session. In a separate
[numerical check](stats/BagNet/backend-parity/README.md), default TensorRT
matched the PyTorch top-1 class on 148/148 inputs but met the logit
tolerance on only 8. With TF32 disabled, all three backends passed both
checks on 148/148 inputs. We repeated the replay with that setting.
Both tracking misses for TensorRT occurred in one held-out round.

An exploratory check included every backend and both workloads in rounds
4–6. Both p99 values were below 33 ms in every trial. Yet fewer than 99%
of scored source frames arrived on time in [4 of 24 AirNet trials](stats/AirNet/four-backend-delivery/trials.csv),
[1 of 18 original BagNet trials](stats/BagNet/three-backend-delivery/trials.csv)
and [2 of 18 BagNet trials with TF32 disabled](stats/BagNet/tf32-off-delivery/trials.csv).
Each such trial missed at least 3 of 240 frames.

Latency percentiles can hide missing frames. Each study covers one
workstation session, leaving the general advantage of either selection
rule unresolved. Both models passed the numerical checks on both clips
with TF32 disabled. The [controlled crossover](stats/model-clip-crossover/README.md)
still requires a workstation free of other GPU jobs.

In a separate [BagNet queue experiment](stats/BagNet/frame-loss/README.md),
increasing image history depth from 1 to 5 reduced missing results during
forced executor pauses from 64 to 5 of 96 frames. Late results rose from
2 to 65. All eight CPU trials had thermal and GPU activity warnings.

### Reproduce the replay studies offline

The [held-out results](stats/held-out-replay/README.md) include frame
traces, timing samples and checksums for all 120 trials. In the CPU
environment, run the following command from a checkout. Add `--plot`
with Matplotlib installed to regenerate the figures.

```bash
python -m scripts.reproduce_replays --output nn-bot-results/rebuilt
```

The command recomputes calibration and holdout results without running ROS
or inference. See the [trial figure](stats/held-out-replay/held-out-trials.svg)
for all 60 held-out trials. For a new campaign, use
`python -m scripts.archive_replay RAW_REPLAY_DIR --output NEW_DIR --include-traces`.
This verifies the trial scores and checks `gpu-state.jsonl` if present
beside the replay directory. A missing monitor log leaves GPU isolation
unverified.

### Other runs

In one ROS 2 Humble Docker run on an RTX 4090, AirNet processed 120 synthetic
frames at about 30 Hz over 3.97 seconds. [AirNet Docker CUDA report](stats/AirNet/docker-cuda/robot_cifar-10_nn-bot-docker-cuda.json)

| Metric | Result |
| --- | ---: |
| Inference p99 / maximum | 0.511 / 0.579 ms |
| Synthetic image stamp to result publication, p99 / maximum | 5.049 / 5.664 ms |
| Source-to-publication deadline misses at 33 ms | 0 of 120 measured frames |

The run passed the node's performance checks. The report lists model
correctness as pending. The demo saves subscriber timing separately in
`camera-to-subscriber.json`. Physical-robot operation remains unverified.

The OpenVINO and TensorRT backends also completed a 24-trial AirNet replay.
With the tracker running, TensorRT had lower inference p99 and OpenVINO had
fewer subscriber deadline misses. [OpenVINO and TensorRT results](stats/AirNet/openvino-tensorrt-delivery/README.md)

## Setup

### Demo checklist for OpenVINO and TensorRT

From the repository root in Bash, set up [ROS 2 Humble](#set-up-ros-and-python)
and the [OpenVINO](#openvino-setup) and [TensorRT](#tensorrt-setup) environments.
Put `AirNet.onnx` and `AirNet.preprocess.json` in `_work/onnx/cifar-10/`.
Run the two native smoke tests in separate subshells.

```bash
source /opt/ros/humble/setup.bash
MODEL="$PWD/_work/onnx/cifar-10/AirNet.onnx"
(
    source _work/venv-openvino/bin/activate
    python -m ab.bot.demo --model "$MODEL" --onnx-provider openvino \
        --results-dir "$PWD/nn-bot-results/openvino"
)
(
    source _work/venv-tensorrt/bin/activate
    trt_libs="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/tensorrt_libs")')"
    export LD_LIBRARY_PATH="$trt_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    nvidia-smi
    python -m ab.bot.demo --model "$MODEL" --onnx-provider tensorrt \
        --results-dir "$PWD/nn-bot-results/native-tensorrt"
)
```

Check the `ONNX Runtime provider` line and the 33 ms subscriber deadline
miss count printed by each demo. For the full comparison, follow the
[paired replay commands](#compare-cpu-and-cuda-delivery-under-load) and set
`VIDEO` to a recording with at least 480 decodable frames. The archived run
used `vtest.avi`, identified in its [protocol](stats/AirNet/openvino-tensorrt-delivery/protocol.json).
The [TensorRT Docker commands](#run-the-demo-with-tensorrt) and
[QEMU guest commands](#check-an-ubuntu-2204-guest-with-qemu-tcg) cover the
other deployment paths.

### Run the demo in Docker

The Docker demo runs a synthetic 30 Hz camera, AirNet inference on CPU, and
a results subscriber in one container. [ROS official Docker image guide](https://github.com/docker-library/docs/tree/master/ros#how-to-use-this-image)

Run from the repository root with `AirNet.onnx` and `AirNet.preprocess.json`
in `_work/onnx/cifar-10/`. Generate both files with `--export-only` if needed.
[AirNet export steps](#run-nn-dataset-models)

```bash
docker build -t nn-bot:humble-demo .
mkdir -p nn-bot-results
docker run --rm --init --network none \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$PWD/_work/onnx/cifar-10,dst=/models,readonly" \
    --mount "type=bind,src=$PWD/nn-bot-results,dst=/results" \
    nn-bot:humble-demo
```

The demo publishes 160×120 `rgb8` images at 30 Hz. It skips five startup
frames, runs ten warm-up inferences, and measures 120 inferences. The
console shows a sample ROS result, inference p99, and subscriber p99. Each
run saves logs and JSON reports in a new `nn-bot-results/run-*` directory.
The trace summary counts 33 ms subscriber deadline misses between the first
and last measured inference timestamps in `deadline_missed_frames`.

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

The CUDA target includes ONNX Runtime GPU and its CUDA dependencies. The
demo runs with `--onnx-provider cuda`, which requires the CUDA provider and
disables CPU fallback for graph placement. Check `onnxruntime_provider` for
`CUDAExecutionProvider` in the AirNet report. ROS message handling and
preprocessing run on the CPU. Inference p99 comes from the host-side ONNX
Runtime call timings.

#### Run the demo with TensorRT

On a Linux x86-64 host, use the same NVIDIA Container Toolkit setup and
AirNet files as the CUDA demo. The TensorRT target pins ONNX Runtime 1.23.2,
TensorRT 10.9.0.34, and CUDA 12.8 runtime libraries.
[ONNX Runtime TensorRT provider](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) ·
[TensorRT 10.9 compatibility](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.9.0.html)

```bash
docker build --target tensorrt -t nn-bot:humble-demo-tensorrt .
mkdir -p nn-bot-results/tensorrt
docker run --rm --init --runtime=nvidia --gpus all --network none \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$PWD/_work/onnx/cifar-10,dst=/models,readonly" \
    --mount "type=bind,src=$PWD/nn-bot-results/tensorrt,dst=/results" \
    nn-bot:humble-demo-tensorrt
```

The demo selects `tensorrt` at default precision and requires TensorRT to
run the inference graph. A model that needs CPU or CUDA graph fallback fails
in this mode. TensorRT may build an engine at startup or on the first input.
Check for `TensorrtExecutionProvider` in the report's
`onnxruntime_provider` field. The demo reports latency after warm-up.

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

To reproduce the local ROS 2 baseline, keep the `run-*` directory, including
`camera-to-subscriber.json`, `source.jsonl`, `inference.jsonl`, and
`subscriber.jsonl`. Save the image with `docker image save` or record its
registry digest. Record the Git revision, the SHA-256 hashes of
`AirNet.onnx` and `AirNet.preprocess.json`, and the exact run command.
Include the host CPU, GPU and driver where applicable, kernel,
container resource limits, network mode, input rate, and ONNX Runtime
settings. Rebuilding the same tag can pull in newer dependencies.
[Docker image digests](https://docs.docker.com/dhi/explore/security-concepts/digests/)

Report inference p99 and subscriber p99, the maximum latency for each, and
the counts of late and missing results. Check the raw receipt log for
duplicate frame keys to verify one result per input. To measure Docker's
effect, compare native and container runs with the same host, software
versions, input, and CPU allocation. For robot-level timing, use the
target hardware, camera, network, and normal workload.
[Benchmark report fields](#read-a-benchmark-report)

### Install the VM tools on the workstation

For an Ubuntu 22.04 VM demo, install QEMU and libvirt on the x86-64 Ubuntu
workstation. Run from the repository root.

```bash
sudo apt update
xargs -r -a requirements-vm-apt.txt sudo apt install
```

In the guest, follow the ROS and Python setup below. [Ubuntu virtualization guide](https://ubuntu.com/server/docs/how-to/virtualisation/libvirt/)

#### Check an Ubuntu 22.04 guest with QEMU TCG

Download the Ubuntu 22.04.5 server AMD64 ISO and its `SHA256SUMS` file. On the
workstation, verify the ISO and create a fresh disk for the first boot. The
command selects QEMU's TCG software CPU emulator. [Ubuntu installation images](https://releases.ubuntu.com/22.04/) · [QEMU invocation](https://www.qemu.org/docs/master/system/invocation.html)

```bash
sha256sum --ignore-missing --check SHA256SUMS
qemu-img create -f qcow2 nn-bot-humble.qcow2 40G
qemu-system-x86_64 -accel tcg -cpu max -smp 4 -m 8192 \
    -drive file=nn-bot-humble.qcow2,if=virtio,format=qcow2 \
    -cdrom ubuntu-22.04.5-live-server-amd64.iso -boot once=d \
    -nic user,model=virtio-net-pci
```

Install Ubuntu onto the virtual disk. On subsequent cold boots, use the same
QEMU command without the `-cdrom` and `-boot once=d` options. In the guest,
confirm `uname -m` reports `x86_64`, install ROS 2 Humble, and run the
[OpenVINO demo](#openvino-setup) with the model and manifest copied into the
guest. Verify that the report names `OpenVINOExecutionProvider` and the
subscriber trace contains results. Save the report, traces, QEMU version,
guest CPU flags from `lscpu`, and the QEMU command.

Use TCG runs to check installation, inference, and ROS delivery in an
emulated x86-64 environment. QEMU added AVX and AVX2 to x86 TCG in 7.2.
OpenVINO 2026's CPU runtime requires AVX2, so the pinned 2025.3 runtime
also serves older TCG setups. [QEMU 7.2 release](https://www.qemu.org/2022/12/14/qemu-7-2-0/) · [OpenVINO release notes](https://docs.openvino.ai/2025/about-openvino/release-notes-openvino.html)

On an x86-64 Linux host with access to
`/dev/kvm`, `-accel kvm -cpu host` runs the guest with hardware
virtualization. Report those measurements as VM results and use native
measurements on the target machine for performance conclusions.
[QEMU CPU models for KVM](https://www.qemu.org/docs/master/system/i386/cpu.html)

### Set up ROS and Python

These commands assume Ubuntu 22.04, ROS 2 Humble, and the system Python 3.10.
The node uses `rclpy`, `sensor_msgs`, `std_msgs`, and `cv_bridge`. The dataset
pipeline needs `image_tools` when it starts its own camera.

On an up-to-date Ubuntu 22.04 system, run `bash install-ros.sh` to install
Humble Desktop and the ROS development tools. The script reuses a working
Humble apt source or installs the official `ros2-apt-source` package for a
fresh setup. If apt reports a ROS repository signing error, follow the
signing key migration guide before rerunning the script.
[Install script](install-ros.sh) · [ROS 2 Humble installation guide](https://github.com/ros2/ros2_documentation/blob/humble/source/Installation/Ubuntu-Install-Debs.rst) · [ROS signing key migration guide](https://discourse.openrobotics.org/t/ros-signing-key-migration-guide/43937)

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
`.venv/bin/activate`. Run the `python -m` examples from the repo root. For a
ROS package build, install `python3-colcon-common-extensions`. Run colcon
with the virtual environment's Python so the installed commands use the
same Python dependencies.

```bash
python "$(command -v colcon)" build --paths .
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

Use `onnxruntime.get_available_providers()` to see what the wheel supports.
To verify CUDA initializes with your model, run in `cuda` mode and check
`onnxruntime_provider` in the report. On Jetson, use a wheel that matches
your JetPack and CUDA versions. Package installs can use
`pip install '.[cpu]'` or `pip install '.[gpu]'` in separate environments.

### TensorRT setup

On a Linux x86-64 host with an NVIDIA driver that supports CUDA 12.8, create
a separate environment for the pinned TensorRT dependencies. Add the
TensorRT wheel's library directory to the loader path in each shell that
runs NN-Bot with TensorRT.

```bash
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages _work/venv-tensorrt
source _work/venv-tensorrt/bin/activate
python -m pip install -r <(sed '/^onnxruntime>=/d' requirements.txt) \
    -r requirements-tensorrt.txt
trt_libs="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/tensorrt_libs")')"
export LD_LIBRARY_PATH="$trt_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

### Run the demo directly on Linux

Place `AirNet.onnx` and `AirNet.preprocess.json` together in
`_work/onnx/cifar-10/`. The [export steps](#run-nn-dataset-models) generate both
files. Run either block below from the repository root in a fresh terminal.

For CPU, use the [CPU environment](#set-up-ros-and-python).

```bash
source /opt/ros/humble/setup.bash
source .venv/bin/activate
python -m ab.bot.demo --model "$PWD/_work/onnx/cifar-10/AirNet.onnx" \
    --onnx-provider cpu --results-dir "$PWD/nn-bot-results/native-cpu"
```

For NVIDIA CUDA, use the [CUDA environment](#cuda-setup).

```bash
source /opt/ros/humble/setup.bash
source _work/venv-cuda/bin/activate
python -m ab.bot.demo --model "$PWD/_work/onnx/cifar-10/AirNet.onnx" \
    --onnx-provider cuda --results-dir "$PWD/nn-bot-results/native-cuda"
```

Both runs start the synthetic camera and diagnostic subscriber and save the
same report files as the Docker demo.

For TensorRT, activate the [TensorRT environment](#tensorrt-setup) and run
the same demo with `--onnx-provider tensorrt` and
`--results-dir "$PWD/nn-bot-results/native-tensorrt"`.

### OpenVINO setup

For Ubuntu 22.04 x86-64 with Humble's Python 3.10, use a separate virtual
environment with NumPy 1.x and the pinned legacy `onnxruntime-openvino` wheel.
Version 1.23.0 has a CPython 3.10 build and bundles the OpenVINO 2025.3
runtime. ONNX Runtime upstream recommends its standalone plugin for new
integrations. [Python 3.10 wheel](https://pypi.org/project/onnxruntime-openvino/1.23.0/#files) · [ONNX Runtime OpenVINO documentation](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html)

With the system ROS dependencies from [Set up ROS and Python](#set-up-ros-and-python),
run from the repository root in Bash.

```bash
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages _work/venv-openvino
source _work/venv-openvino/bin/activate
python -m pip install -r <(sed '/^onnxruntime>=/d' requirements.txt) \
    -r requirements-openvino.txt
python -c 'import numpy, onnxruntime as ort; print(numpy.__version__, ort.__version__, ort.get_available_providers())'
```

Check that the provider list includes `OpenVINOExecutionProvider`. With
`AirNet.onnx` and `AirNet.preprocess.json` in the same model directory, run the
synthetic demo.

```bash
python -m ab.bot.demo --model "$PWD/_work/onnx/cifar-10/AirNet.onnx" \
    --onnx-provider openvino --results-dir "$PWD/nn-bot-results/openvino"
```

For an existing ROS image topic, select the same backend on the inference
node with `onnx_execution_mode:=openvino`.

```bash
python -m ab.bot.port --ros-args \
    -p model_path:="$PWD/_work/onnx/cifar-10/AirNet.onnx" \
    -p dataset:=cifar-10 -p input_topic:=/camera/image_raw \
    -p onnx_execution_mode:=openvino
```

OpenVINO mode uses the OpenVINO CPU device and disables ONNX Runtime CPU
fallback for graph placement. Check `onnxruntime_provider` in the run report
to confirm the provider used for the model.

For a [paired replay comparison](#compare-cpu-and-cuda-delivery-under-load),
run both providers in this environment. Set `VIDEO` to a recording with at
least 480 frames and adjust the CPU list to match the workstation.

```bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
taskset -c 0-3 python -m ab.bot.replay_benchmark \
    --video "$VIDEO" --model _work/onnx/cifar-10/AirNet.onnx \
    --providers cpu openvino --threads 4 \
    --output nn-bot-results/delivery-cpu-openvino
```

### NN-Dataset setup

Install the dataset dependencies together so pip resolves PyTorch,
torchvision, and NumPy against NN-Dataset's requirements. On a CPU-only
machine, include the PyTorch CPU wheel index.

```bash
python -m pip install -r requirements-dataset.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
```

On a CUDA machine, run `python -m pip install -r requirements-dataset.txt` and
use a CUDA-enabled PyTorch build compatible with your NN-Dataset version.
Export models in the dataset environment and run the exported ONNX models
in the inference environment. NN-Dataset can install the CPU `onnxruntime`
wheel. To benchmark with CUDA through the dataset pipeline, install the
dataset dependencies first, then switch to the GPU wheel.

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
or `bgr8`. The node uses best-effort, volatile, keep-last QoS with depth one
by default. The ONNX model needs one rank-4 image input that supports batch
size one.

```bash
python -m ab.bot.port --ros-args \
    -p model_path:=/path/to/model.onnx \
    -p input_topic:=/camera/image_raw \
    -p output_topic:=/nn_bot/output \
    -p onnx_execution_mode:=cpu
```

Use `onnx_execution_mode:=cuda` in the CUDA environment or
`onnx_execution_mode:=tensorrt` in the TensorRT environment. Set the publish
rate in the camera driver. If it is 30 Hz, pass `-p camera_rate_hz:=30.0` to enable
rate and timestamp-gap checks. Look for a `std_msgs/Float32MultiArray` on
`/nn_bot/output`.

To test more buffering, set `-p image_subscription_queue_depth:=2` at
startup and compare missing and late results. Use `0` for the default depth
of one on a camera topic or five with the dataset runner's reliable
synthetic publisher.

By default, the node skips 10 frames, runs 10 warm-up inferences, and measures
500 inferences. It writes `stats/<model>/robot_<dataset>_<hostname>.json`, with
`custom` as the default dataset label. The file groups the backend results
for that model, dataset, and host. The node keeps publishing until you press
Ctrl+C. Set `exit_after_benchmark:=true` to stop after writing the report.

Put `<model>.preprocess.json` next to the ONNX file, or set
`preprocessing_manifest` to point elsewhere. Without the file, the node
uses nearest-neighbor resize and scales RGB values by `1/255` by default.
`input_scale`, `input_mean`, and `input_std` control that fallback. The node
takes NCHW or NHWC inputs and publishes raw values. Set
`output_normalization:=l2` if your subscriber expects L2-normalized values.

## Run NN-Dataset models

Run AirNet with a synthetic camera in the dataset environment.
[NN-Dataset setup](#nn-dataset-setup)

```bash
python -m ab.bot.dataset_pipeline --model AirNet \
    --dataset cifar-10 \
    --emulate-camera \
    --camera-rate-hz 30
```

The pipeline saves the model and preprocessing manifest in
`_work/onnx/<dataset>/`. It checks the export against PyTorch on one
transformed sample and downloads the dataset if needed. By default, each
available PyTorch backend gets 10 warm-up runs and 500 timed runs. ROS skips
10 startup frames, runs 10 warm-up inferences, and measures 500 inferences.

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

Rerunning the same benchmark reuses the saved report if it passed validation
and the model hash, preprocessing manifest, and settings still match. A
report without a cache key triggers a fresh run. A new measurement updates
the entry for that backend. Use a different `--results-dir` to retain runs
with different settings for the same backend. `--force` re-exports the model
and benchmarks it again in the same directory.
With `--benchmark-repeats 3`, each round starts a new inference process for
each model, rotates the model order, and saves reports in `benchmark-*/repeat-*/`.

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

The pipeline checks numerical agreement on one transformed dataset sample.
It compares PyTorch CPU with ONNX Runtime CPU (`rtol=0.001, atol=0.0001`),
and PyTorch CPU with PyTorch CUDA when available (`rtol=0.01, atol=0.002`).
The report checks that outputs are finite and records PyTorch CPU/CUDA
top-class agreement for classification-shaped outputs. Evaluate classifier
accuracy on labeled images from the target camera.

## Read a benchmark report

| Field | What it measures in frame mode |
| --- | --- |
| `onnxruntime_latency_ns` | Host time for `session.run()`. Its `p99` is the inference p99. With CUDA I/O binding the timing covers binding, transfers, and inference. |
| `latency_ns` | From the start of image conversion until the node publishes the result. |
| `callback_latency_ns` | From the start of the callback until the node publishes. |
| `end_to_end_latency_ns` | From the image header timestamp until the node publishes. |
| `source_to_callback_latency_ns` | From the image header timestamp until the inference callback starts. |
| `camera_to_consumer_latency_ns` | From the image header timestamp to the subscriber callback. Its `p99` is the subscriber p99. Find it in the trace summary. |

Header-based timings require timestamps in a common clock domain. To measure
from physical capture to the subscriber, verify that the camera driver stamps
each image at acquisition. The report skips missing timestamps and counts
stamps ahead of callback or publish time in `clock_inconsistency_frames`.

The default deadline is 33 ms. In the ROS report, `deadline_missed_frames`
counts measured pipeline times over the deadline.
`source_to_publish_deadline_missed_frames` uses the image header timestamp as
the start and result publication as the end. In the trace summary,
`deadline_missed_frames` counts subscriber deadline misses in the selected
source window, including late and missing results. Subscriber latency uses
the earliest receipt for each matched frame key.

Check `measurement_conditions_valid` before comparing runs. If false, see
`error_message` and `measurement_quality_errors`. With an expected rate, the
node estimates drops from gaps in image timestamps. It allows up to 0.5%
estimated loss and requires at least 95% of the expected wall-clock rate.
It also checks clocks, CPU and GPU conditions, warm-up, and whether inference
p99 and source-to-publication p99 meet the deadline. Use the trace for
subscriber p99 and subscriber deadline misses.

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

### NN-Stat data

Like NN-Lite, the benchmark stores backend results together in one JSON per
model, dataset, and host in the selected results directory. The
`backend_reports` object holds each backend's latest measurement, including
separate entries for CUDA with TF32 disabled, CUDA I/O binding, and profiling.
The top-level fields describe the latest write for readers of the earlier
format. [NN-Lite report format](https://github.com/ABrain-One/nn-lite#quick-start)

Each valid dataset pipeline result includes an `nn_stat` object with
`task`, `dataset`, `epoch`, `metric`, `accuracy`, `duration`, and `nn`,
plus the source and unit fields. For `metric=acc`, the accuracy comes from
checkpoint metadata. The duration inside `nn_stat` is mean ONNX Runtime host
time in seconds per image. The benchmark record's `duration` covers the ROS
pipeline in nanoseconds.

With the NN-Stat Python package and pandas installed, load the embedded rows
into `process_data`.

```python
import json
from pathlib import Path

import pandas as pd
from ab.stat.util.process_data import process_data

report = json.loads(Path("stats/AirNet/robot_cifar-10_<hostname>.json").read_text())
records = report.get("backend_reports", {"default": report})
rows = [record["nn_stat"] for record in records.values() if "nn_stat" in record]
aggregated = process_data(pd.DataFrame(rows))
```

## Benchmark controls

### Compare CPU and CUDA

Use the corresponding CPU or CUDA environment and the same results directory
to group both measurements in one file. Both environments need the dataset
dependencies.
[NN-Dataset setup](#nn-dataset-setup)

```bash
python -m ab.bot.dataset_pipeline --model AirNet --dataset cifar-10 \
    --emulate-camera --onnx-provider cpu --results-dir _work/provider-runs

python -m ab.bot.dataset_pipeline --model AirNet --dataset cifar-10 \
    --emulate-camera --onnx-provider cuda --results-dir _work/provider-runs
```

Pick the provider with `--onnx-provider` in the pipeline, demo, or standalone
replay, and with `onnx_execution_mode` in the ROS inference node. `auto` tries
CUDA first and allows CPU fallback. `cpu` selects only the CPU provider.
`cuda` requires CUDA and disables CPU execution-provider fallback for graph
placement. ONNX Runtime can still list CPU as a registered provider.
`tensorrt` requires TensorRT for graph execution and disables CPU and CUDA
fallback. `openvino` requires the OpenVINO CPU backend.
[TensorRT setup](#tensorrt-setup) · [OpenVINO setup](#openvino-setup)

In a MobileNetV3 benchmark with the synthetic camera set to 30 Hz, inference
p99 was 13.09 ms on CPU and 1.33 ms on CUDA. The first CUDA
run had four estimated frame drops, enough to exceed the 0.5% limit. The
comparison uses the repeat that passed the frame-loss check. [CPU/CUDA comparison report](stats/MobileNetV3/provider-comparison/comparison-report.json)

To see where graph nodes ran, use `--enable-onnx-profiling` in a separate run
and check `onnxruntime_profile`. Profiling adds overhead. The report marks
those timings as diagnostic.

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
  The report shows the actual sample count in `measured_iterations` and
  the elapsed time in `measurement_elapsed_seconds`. Set `--model-timeout`
  to cover startup, warm-up, and measurement.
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

`fusion-comparison.json` records how many pairs were folded and the median
inference p99 across repeats. Compare folded and unfused rows at the same
thread count and optimization setting. Use the same preprocessing manifest
for both models in ROS.

## Frame tracing and replay

### Run a camera-to-consumer benchmark without a robot

Open three terminals at the repo root and run this setup in each one. Set
`MODEL_DIR` to the printed export path. Use the same unused ROS domain and
`RUN_DIR` in all three terminals. [MobileNetV3 export](#mobilenetv3-convolution-and-batch-normalization-experiment)

```bash
source /opt/ros/humble/setup.bash
source .venv/bin/activate
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=114
MODEL_DIR=_work/mobile-fusion-REPLACE_ME
RUN_DIR="$MODEL_DIR/runs/round-1-baseline-folded-t1"
mkdir -p "$RUN_DIR"
```

Use a fresh `RUN_DIR` for each trial.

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

Start the camera. It publishes and logs 160×120 frames at 30 Hz.

```bash
python -m ab.bot.synthetic_camera --ros-args \
    -p image_topic:=/benchmark/camera -p publish_rate_hz:=30.0 \
    -p width:=160 -p height:=120 \
    -p source_trace_path:="$RUN_DIR/source.jsonl"
```

#### Score the run

Run the camera for at least 10 seconds and wait for the inference node to
save its report. Stop the camera with Ctrl+C, let pending results arrive,
then stop the listener and inference node to close their logs.

Score the source log so missing results count. The command scores rows 31
through 230 inclusive. Use this window if the first 30 source frames covered
all warm-ups and the log has at least 230 rows.

```bash
python -m ab.bot.frame_trace summarize "$RUN_DIR/source.jsonl" "$RUN_DIR/consumer.jsonl" \
    --inference-log "$RUN_DIR/inference.jsonl" --first-frame 31 --last-frame 230 \
    --deadline-ms 33 > "$RUN_DIR/camera-to-consumer.json"
```

For the unfused run, point terminal 1 at
`"$MODEL_DIR/unfused/cifar-10/MobileNetV3.onnx"` and use a fresh `RUN_DIR` in all
three terminals. Keep the camera, rate, deadline, and thread count the same.
Read inference p99 from `onnxruntime_latency_ns.p99` in the ROS report. The
trace summary gives subscriber p99 in `camera_to_consumer_latency_ns.p99`
and subscriber deadline misses in `deadline_missed_frames`. The node saves
its timing report after the configured number of inferences and keeps
tracing. The trace summary uses the source window you selected.

### Compare with standalone inference

For a workstation baseline without ROS, run the same model and synthetic RGB
sequence with the standalone command. It uses the same preprocessing, ONNX
Runtime settings, and output processing as the ROS node and needs the Python
runtime dependencies. [Setup](#setup)

For the folded model above, use the same `MODEL_DIR` and `RUN_DIR` and stop
the ROS processes before starting the standalone run. Check that the source
timestamps in the ROS node's `frame_observations` match source rows 31
through 230. A lost input can move the 200th measured inference past the
trace window.

```bash
python -m ab.bot.standalone \
    --model "$MODEL_DIR/folded/MobileNetV3.onnx" \
    --preprocessing-manifest "$MODEL_DIR/unfused/cifar-10/MobileNetV3.preprocess.json" \
    --onnx-provider cpu --onnx-num-threads 1 \
    --width 160 --height 120 --frame-rate-hz 30 \
    --warmup-runs 30 --iterations 200 --deadline-ms 33 \
    > "$RUN_DIR/standalone.json"
```

Compare inference p99 (`onnxruntime_latency_ns.p99`) across matched runs.
Report the standalone `frame_to_result_latency_ns` and ROS
`camera_to_consumer_latency_ns` with their respective endpoints. The ROS
path includes image message handling and subscriber delivery. Use the same
deadline and source frame window for both. Standalone replay processes every
frame in order. Its `scheduled_to_result_latency_ns` also captures time
spent falling behind the requested cadence. The ROS trace counts missing
results as subscriber deadline misses.

### Trace a replay or a physical camera

Set `--trace-output-frames` in the pipeline or `trace_output_frames:=true`
in the ROS inference node to add the source frame ID and timestamp to the
first tensor dimension label. Use a separate output topic if a subscriber
needs the original label. Set `inference_trace_path` to log arrivals and
result publications. In frame mode, the pipeline creates a trace directory.

In the camera or replay publisher, call
`write_observation(stream, frame_key(image))` after each successful publish.
Use the results listener above or record the time at subscriber callback
entry with `record_receipt(stream, message, received_ns)`. Source rows need
unique frame keys and positive timestamps. For a physical camera, verify the
driver's timestamp origin and clock alignment before scoring. If you log at
a relay, name it as the source for frame counts.

For bag replay, match the original stamps to a playback `/clock` or rebase
them at replay publication and report that endpoint. Pass `--use-sim-time`
to the listener when using the ROS simulation clock. For a multi-host run,
use a shared ROS domain, leave `ROS_LOCALHOST_ONLY` unset, and configure DDS
discovery across hosts.

Pass `--inference-log` to the summarizer to count losses before inference,
before publication, and after publication. Keep the logging settings the
same across runs. For robot acceptance tests, choose the source window
independently of inference arrivals so losses at either edge count toward
the deadline.

### Compare configuration choices on held-out rounds

`ab.bot.replay_selection` picks configurations from rounds 1 and 2 and
compares them on rounds 3 and 4. One rule picks the lowest median inference
p99. The other picks the lowest subscriber deadline miss rate and breaks
ties with median subscriber p99.

For example, run folded and unfused MobileNetV3 at one and four threads
in each round under `baseline`. Each configuration needs a run for every
round and condition. Each run needs at least one received result for the
selector's subscriber p99. The trace summary can still count subscriber
deadline misses when every result is missing.

Keep each run in a separate directory, such as `round-1-baseline-folded-t1`.
Combine its ROS report and trace summary into `result.json` with the run's
round, condition, model variant, and thread count.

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

Use the same CUDA environment for both providers so they use the same ONNX
Runtime build. Supply a video with at least 480 decodable frames and a model
with its preprocessing manifest. Choose an unused ROS domain and set the
CPU list to four physical cores on the test machine. [CUDA setup](#cuda-setup)

```bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
taskset -c 0-3 python -m ab.bot.replay_benchmark \
    --video "$VIDEO" --model _work/onnx/cifar-10/AirNet.onnx \
    --threads 4 --output nn-bot-results/delivery-under-load
```

To compare CUDA with TensorRT, activate the TensorRT environment, pass
`--providers cuda tensorrt`, and choose a new output directory.
[TensorRT setup](#tensorrt-setup)

To compare OpenVINO with TensorRT, set up both environments and activate
TensorRT with the library path from its setup section. Give the replay tool
the OpenVINO environment's Python executable
so each inference node loads its own ONNX Runtime build.
[TensorRT setup](#tensorrt-setup) · [OpenVINO setup](#openvino-setup)

```bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
taskset -c 0-3 python -m ab.bot.replay_benchmark \
    --video "$VIDEO" --model _work/onnx/cifar-10/AirNet.onnx \
    --providers openvino tensorrt \
    --provider-python openvino "$PWD/_work/venv-openvino/bin/python" \
    --threads 4 --output nn-bot-results/delivery-openvino-tensorrt
```

Each round tests each backend with and without the OpenCV tracker. Even rounds
reverse the order. Each trial plays the same video at 30 Hz and checks frames 61–300
against a 33 ms deadline. The timer starts at the image stamp, set just before
publication. The tracker adds perception load on the workstation. Use the
robot's actual workload when you repeat the experiment on hardware.

`protocol.json` lists the inputs and settings. Each trial keeps its commands,
ROS report, and raw traces. In `result.json`, inference p99 covers completed
inferences in the scored window. Subscriber deadline misses include late
results and frames whose results never arrived. `comparison.json`
applies both selection rules to the first three rounds and uses the last
three to show how each provider performed with the tracker on and off.

The runner continues after a failed trial and records the reason and any
available delivery counts in `failures.json`. A run with failed trials
exits with status 1. `comparison.json` requires all scheduled trials to
complete. The trial directories keep the traces for inspection.

In the AirNet workstation study, both selection rules picked CUDA. In the
held-out rounds with tracking, CPU missed 99 of 720 source frames and CUDA
missed 1 of 720. Every missed frame was lost before the inference callback.
On CPU, the median subscriber p99 among received results was 25.95 ms.
[Comparison](stats/AirNet/held-out-delivery/comparison.json) ·
[Per-trial results](stats/AirNet/held-out-delivery/trials.csv) ·
[Protocol](stats/AirNet/held-out-delivery/protocol.json)

For a stationary robot smoke test, set up two views, one with a centered toy
airplane and one with a centered toy automobile. Record the camera setup and
expected AirNet top-1 label for each view before the run. After warm-up, use
the live camera and onboard computer to score 120 consecutive source frames
per view. Check for one on-time result per frame and verify the top-1 label
on a preselected frame from each view. Use a separate labeled camera dataset
to measure accuracy.

### Compare all four inference backends

[AirNet experiment protocol](stats/AirNet/four-backend-protocol.md) ·
[Completed 48-trial results](stats/AirNet/four-backend-delivery/README.md) ·
[BagNet transfer check on a second clip](stats/BagNet/three-backend-delivery/README.md) ·
[BagNet replay with TF32 disabled](stats/BagNet/tf32-off-delivery/README.md)

From the repository root, activate the [TensorRT environment](#tensorrt-setup)
and export its library path. The command uses the CPU, OpenVINO, and CUDA
environments from the setup sections above. Set `VIDEO` to a recording with
at least 480 decodable frames and choose a free ROS domain. Record GPU load
alongside the trial results. The pilot used `vtest.avi` from OpenCV's samples.
[OpenCV sample video](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi)

```bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
taskset -c 0-3 python -m ab.bot.replay_benchmark \
    --video "$VIDEO" --model _work/onnx/cifar-10/AirNet.onnx \
    --providers cpu openvino cuda tensorrt \
    --provider-python cpu "$PWD/.venv/bin/python" \
    --provider-python openvino "$PWD/_work/venv-openvino/bin/python" \
    --provider-python cuda "$PWD/_work/venv-cuda/bin/python" \
    --cuda-tf32 off \
    --threads 4 --first-scored-frame 121 --output nn-bot-results/airnet-four-backend
```

The full comparison runs 48 trials. Frame 121 starts the scoring window to
allow more warm-up time under load. Each trial scores frames 121–360. Add
`--pilot` and use a separate output directory for an eight-trial run.
`--cuda-tf32 off` selects the CUDA setting that met the AirNet logit
tolerance. The protocol records the requested setting and each CUDA trial
records the setting reported by the running inference node.
[AirNet output comparison](stats/AirNet/backend-parity/README.md)

### Analyze paired rounds and delivery

Run the analysis on a completed replay campaign. Add `--plot` in an
environment with Matplotlib to render the SVG.

```bash
python -m ab.bot.replay_analysis nn-bot-results/airnet-four-backend \
    --output nn-bot-results/airnet-four-backend-analysis --plot
```

The analysis reuses the calibration and holdout split in `protocol.json`.
`paired-effects.json` reports both choices in every held-out round. For
each workload, divide each choice's total misses by its total scored frames.
Subtract the deadline choice's rate from the inference choice's rate and
multiply by 100. A positive difference in percentage points (pp) favors
the deadline choice. `observed_comparison` distinguishes a shared choice
(zero by construction) from equal observed rates for two different choices.

`delivery-curve.csv` records the number of source frames whose first result
arrived at or before each threshold and the total number scored. A late
result enters the curve at its arrival time, and a frame with no result stays
in the denominator at every threshold. Each line pools held-out rounds for one
backend and workload. For an archived campaign with `trials.csv`, pass
`--traces RAW_REPLAY_DIR` to generate the curve alongside the paired report.
The archived trial table alone is enough for the paired report.
[AirNet delivery curve](stats/AirNet/four-backend-delivery/analysis/delivery-curve.svg) ·
[BagNet delivery curve](stats/BagNet/three-backend-delivery/analysis/delivery-curve.svg)

#### Uncertainty and independent sessions

For **fixed calibration choices**, the pooled rate interval requires
independently collected holdout blocks with prespecified frame counts.
If rounds 4–5 share one session and 6–7 another, record the grouping in
`protocol.json` as `"independent_holdout_blocks": [[4, 5], [6, 7]]`.
Each held-out round must appear exactly once. With no declaration, the
report gives observed differences and withholds both intervals. The
secondary order-statistic interval estimates the **median round difference**
under independent rounds with a common population median. It requires
at least six pairs, each declared as its own independent block. Increasing
`--holdout-rounds` alone cannot establish independence.
[Median interval method](https://mathweb.ucsd.edu/~eariasca/index_files/principles_of_statistical_analysis_free_v1.0.pdf#page=245)

To estimate the performance of **selection rules**, repeat the entire
campaign in independent sessions with the same design. Supply each raw
or archived campaign once. Each `--independent-session` adds a session
that you have verified is independent of the others.

```bash
python -m ab.bot.replay_analysis "$SESSION_1" \
    --independent-session "$SESSION_2" --independent-session "$SESSION_3" \
    --output nn-bot-results/repeated-selection
```

`session-effects.json` records the choices after fresh calibration in each
session. Sessions where the rules agree contribute to both totals. The
analysis checks input hashes, precision settings and schedules and rejects
duplicate observations. Verify workload isolation and hardware separately.

Both pooled analyses use a conservative 95% Hoeffding bound. Each independent
block contributes a paired difference with range width 100 times the sum
of its two shares of the total frame counts. The half-width in percentage
points is `sqrt(log(40) × sum(width²) / 2)`. Frames within a block can be
dependent. The interval is clipped to [−100, 100] pp and marked
`uninformative` when it spans that entire range. Even ten equal-sized
independent sessions give a half-width of 85.9 pp before clipping.
[Hoeffding's inequality](https://gubner.ece.wisc.edu/notes/HoeffdingInequality.pdf#page=3)

### Compare CUDA with TF32 enabled and disabled

Source ROS and activate the [CUDA environment](#cuda-setup). Use the same
video, model, scoring window, and CPU affinity as the four-backend run. Unset
`NVIDIA_TF32_OVERRIDE` so CUDA can enable TF32 in the corresponding trials.

```bash
unset NVIDIA_TF32_OVERRIDE
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
taskset -c 0-3 python -m ab.bot.replay_benchmark \
    --video "$VIDEO" --model _work/onnx/cifar-10/AirNet.onnx \
    --compare-cuda-tf32 --threads 4 --first-scored-frame 121 \
    --output nn-bot-results/airnet-cuda-tf32
```

The paired replay runs both precision settings with the tracker off and on.
`comparison.json` reports inference p99, subscriber p99, and 33 ms subscriber
deadline misses for each trial. Record other GPU workloads alongside the
timings.

## Run in the background

The launcher uses the repository's `.venv`, keeps a benchmark running after
the shell closes, and writes its PID file and log to `_work/background/`.

```bash
NN_DATASET_ROOT="$PWD/../nn-dataset" bash scripts/run-background.sh \
    --model AirNet --dataset cifar-10 --input-topic /camera/image_raw
```

Follow the printed log path with `tail -f`. To stop the job, pass the PID
from the printed PID file to `kill`. The launcher asks systemd to inhibit
lid-triggered sleep and suspend. If the inhibitor is unavailable, the run
can pause during suspend. Use `--require-lid-inhibitor` before the pipeline
arguments to require the inhibitor.

## Tests

Source ROS and activate the CPU virtual environment before running pytest.
The suite needs `onnx` for generated test models. Install the optional
[NN-Dataset dependencies](#nn-dataset-setup) to cover the PyTorch export and
NN-Dataset preprocessing checks. `-rs` reports skipped tests.

```bash
python -m pip install pytest onnx
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs tests
```

To include the ROS integration tests, pick an unused local ROS domain. The
frame trace test drops an input and a result, sends an invalid image, and
delays two more results. It checks for five misses, with three in a row.
The duration test checks that a successful run can exceed its sample target.

```bash
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=108 NN_BOT_RUN_ROS_TESTS=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs tests
```

GitHub Actions runs the CPU and ROS integration tests on pushes and pull
requests. PyTorch and NN-Dataset tests skip when those packages are absent.
If you run the tests in a container as a mapped user, set `ROS_LOG_DIR` to a
writable directory such as `/tmp/nn-bot-ros-log`.
[GitHub Actions workflow](.github/workflows/ros-humble.yml)

Run the [accelerator smoke workflow](.github/workflows/accelerator-smoke.yml)
manually from the Actions tab. Choose OpenVINO for a hosted CPU check.
Run the CUDA and TensorRT jobs from `main` on an Ubuntu 22.04 self-hosted
runner with ROS 2 Humble, `python3-venv`, `ros-humble-cv-bridge`, a compatible
NVIDIA driver, and the `nn-bot-nvidia` label. The smoke test generates a
small ONNX model, checks the active provider, and verifies the inference
result received by a ROS subscriber.

## Repository layout

- [ab/bot/](ab/bot/) has the ROS nodes, export pipeline, and benchmark tools.
- [tests/](tests/) has the unit and ROS integration tests.
- [stats/](stats/) has saved JSON reports, experiment summaries, and provider traces.
  Look in `_work/` for local model exports and temporary runs.
