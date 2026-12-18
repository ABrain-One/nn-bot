# AirNet output agreement across inference backends

On 16 December 2026, we ran NN-Dataset's epoch-50 AirNet checkpoint in
PyTorch on CPU as the reference for the ONNX outputs. We used the first ten
test images per CIFAR-10 class in test-set order and 24 frames from
OpenCV's `vtest.avi` (frames 0, 20, …, 460). We preprocessed each image
once with the NN-Bot manifest and passed the same FP32 tensor to each
backend at batch size one.
[CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) ·
[Krizhevsky's 2009 technical report](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf) ·
[OpenCV sample video](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi)

A sample passes the numerical check when every logit differs from its
PyTorch reference by at most `1e-4 + 1e-3 × abs(reference)`. We also record
top-1 agreement with PyTorch. The GPU runs used an RTX 4090 with driver
580.65.06. The [report](report.json) records the inputs, sample indices,
software versions, and results by image source.

| Backend | Images within tolerance | Top-1 agreement | Maximum absolute logit difference |
| --- | ---: | ---: | ---: |
| CPU | 124/124 | 124/124 | 0.0000172 |
| OpenVINO | 124/124 | 124/124 | 0.0000248 |
| CUDA | 48/124 | 124/124 | 0.0070920 |
| TensorRT | 124/124 | 124/124 | 0.0000172 |

CUDA enables TF32 by default. In a follow-up with `NVIDIA_TF32_OVERRIDE=0`,
CUDA passed the same tolerance on 124/124 images and retained full top-1
agreement. Its largest absolute logit difference was 0.0000162. We kept
the default CUDA result above and recorded the follow-up separately.
[CUDA provider documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [Diagnostic results](cuda-tf32-disabled.json)

## Reproduce the comparison

Set up the [inference environments](../../../README.md#setup) and
[NN-Dataset](../../../README.md#nn-dataset-setup). From the repository root,
set the TensorRT library path as described in the
[TensorRT setup](../../../README.md#tensorrt-setup). Set `CHECKPOINT_DIR` to
the directory containing `AirNet.pth` and `all_models.json` from checkpoint
revision `a5146b512f556154fa54f5da1994af99f2eec623`. Set `VIDEO` to the input
clip and put the extracted CIFAR-10 Python dataset under `data/`.
[AirNet checkpoint](https://huggingface.co/NN-Dataset/checkpoints-epoch-50/tree/a5146b512f556154fa54f5da1994af99f2eec623)

```bash
export PYTHONPATH="$PWD:$PWD/../nn-dataset${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python -m scripts.airnet_parity \
    --model _work/onnx/cifar-10/AirNet.onnx --checkpoint-dir "$CHECKPOINT_DIR" \
    --cifar-root data --video "$VIDEO" --output nn-bot-results/airnet-parity \
    --provider-python openvino "$PWD/_work/venv-openvino/bin/python" \
    --provider-python cuda "$PWD/_work/venv-cuda/bin/python" \
    --provider-python tensorrt "$PWD/_work/venv-tensorrt/bin/python"
```

The command saves the input tensors and logits beside `report.json`. It
exits with status 1 when any backend misses the numerical or top-1 check.
To reproduce the CUDA diagnostic, use the saved tensors with the same CUDA
environment and the TF32 override.

```bash
NVIDIA_TF32_OVERRIDE=0 _work/venv-cuda/bin/python -m scripts.airnet_parity \
    --worker cuda _work/onnx/cifar-10/AirNet.onnx \
    nn-bot-results/airnet-parity/inputs.npy \
    nn-bot-results/airnet-parity/cuda-tf32-disabled.npz
```
