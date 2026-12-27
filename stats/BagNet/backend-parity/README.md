# BagNet output agreement across inference backends

On 27 December 2026 we compared the BagNet export used in the street
replay with the NN-Dataset epoch-50 checkpoint in PyTorch on CPU. The
reference used evaluation mode and strict checkpoint loading. The ONNX
workers ran CPU, OpenVINO CPU and TensorRT separately with fallback
disabled for the accelerated providers. Strict CUDA could not run the
whole graph in the [original experiment](../three-backend-delivery/README.md).

The sample contains the first ten CIFAR-10 test images per class in test
set order, plus zero-based frames 0, 20, …, 460 from each replay clip.
The preprocessing manifest produces one RGB 32×32 FP32 tensor per input.
Each worker received the same 148 tensors one at a time. We applied the
[AirNet criterion](../../AirNet/backend-parity/README.md) to every logit,
requiring absolute error at most `1e-4 + 1e-3 × abs(reference)`. We also
required the highest-scoring class to agree with PyTorch.

| Backend and precision policy | CIFAR-10 within tolerance | vtest within tolerance | Street within tolerance | Top-1 agreement | Max absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU, both runs | 100/100 | 24/24 | 24/24 | 148/148 | 0.00001621 |
| OpenVINO, both runs | 100/100 | 24/24 | 24/24 | 148/148 | 0.00001192 |
| TensorRT, default | 7/100 | 1/24 | 0/24 | 148/148 | 0.00644302 |
| TensorRT, TF32 disabled | 100/100 | 24/24 | 24/24 | 148/148 | 0.00001144 |

With the default TensorRT policy, 140 images had at least one logit
outside tolerance. For the follow-up, we set `NVIDIA_TF32_OVERRIDE=0`
before building the engine and kept it set through inference. The inputs
and PyTorch reference were byte-identical across the two runs. All three
backends passed with this setting. The default policy permits TF32 and
TensorRT can choose different kernels during engine builds.
[TensorRT precision control](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html)

The results establish agreement on these inputs. Scene classification
accuracy requires labeled examples. The earlier delivery study used the
default policy. Use the [TF32-disabled follow-up](../tf32-off-delivery/README.md)
for timing with the configuration that passed the logit check.

## Check the archived outputs without a GPU

[Logits](logits.csv) contains one row per input and output class, with
zero-based sample and class indices. Reading the scores as FP32 recovers
the original values exactly. CPU and OpenVINO each have one column because
their outputs were identical across runs. TensorRT has one column for
each precision policy. The following test uses the saved scores to
recompute every group in both reports.

```bash
.venv/bin/python -m pytest -q tests/test_backend_parity.py -k archived_bagnet
```

## Reproduce both checks

Use the [NN-Dataset environment](../../../README.md#nn-dataset-setup)
and [TensorRT library path](../../../README.md#tensorrt-setup). Set
`CHECKPOINT_DIR` to the directory holding `BagNet.pth` and `all_models.json`.
Extract the CIFAR-10 Python test batch under `data/`. Use the OpenCV and
street recordings identified by the hashes in the reports.
[Checkpoint revision](https://huggingface.co/NN-Dataset/checkpoints-epoch-50/tree/a5146b512f556154fa54f5da1994af99f2eec623) ·
[Model source](https://github.com/ABrain-One/nn-dataset/blob/ffb4987bf0e898b964de19ad0a1ea6d2b671fb3a/ab/nn/nn/BagNet.py) ·
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) ·
[vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) ·
[Street clip preparation](../three-backend-delivery/clip-provenance.json)

From the repository root, use a fresh output directory for each run.

```bash
export PYTHONPATH="$PWD:$PWD/../nn-dataset${PYTHONPATH:+:$PYTHONPATH}"
bagnet_args=(
    --architecture BagNet --model _work/onnx/cifar-10/BagNet.onnx
    --checkpoint-dir "$CHECKPOINT_DIR" --cifar-root data
    --video _work/delivery-under-load/vtest.avi
    --video _work/delivery-under-load/street-traffic/street-traffic-768x576.avi
    --provider-python openvino "$PWD/_work/venv-openvino/bin/python"
    --provider-python tensorrt "$PWD/_work/venv-tensorrt/bin/python"
)
env -u NVIDIA_TF32_OVERRIDE .venv/bin/python -m scripts.airnet_parity \
    "${bagnet_args[@]}" --output nn-bot-results/bagnet-default
```

The command saves the tensors, logits and report, then exits with status 1
if any provider fails either numerical or top-1 agreement. The default run
exited with status 1. Run the follow-up separately.

```bash
NVIDIA_TF32_OVERRIDE=0 .venv/bin/python -m scripts.airnet_parity \
    "${bagnet_args[@]}" --output nn-bot-results/bagnet-tf32-off
```

Both runs used an RTX 4090 with driver 580.65.06 and TensorRT 10.9.0.34.
The script hashes differ because we added the architecture and environment
override to the report metadata after the default run. We verified that
the three added lines account for the entire script difference.
[Default report](report.json) · [TF32-disabled report](tf32-disabled.json)
