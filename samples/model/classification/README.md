# Classification Sample

This directory contains the classification C++ sample under `samples/model`.
The Python weight exporter lives in `samples/model/python/classification_gen_wts.py`.

For single-label classification in an application, use `irt::Classifier` or
`inferrt.Classifier` as shown in the [model guide](../../../docs/manual/components/model.md).
The sample also supports feature extraction and tensor dumps. For a two-dimensional
output matching the label count, it prints the raw `logit` and the full-row softmax
`score` separately. Other outputs are displayed as feature values. The dump contains
the original tensor data.

## Supported models

The sample uses the runtime model registry, so `--help` prints the full list built into the current binary. Major supported groups are:

- `alexnet`
- `googlenet`
- `mobilenet_v2`
- `mobilenet_v3_large`
- `mobilenet_v3_small`
- `vgg11`
- `vgg13`
- `vgg16`
- `vgg19`
- `resnet18`
- `resnet34`
- `resnet50`
- `resnet101`
- `resnet152`
- `wide_resnet50_2`
- `wide_resnet101_2`
- standard ViT keys such as `vit_base_patch16_224` and `vit_base_patch16_384`
- DINOv2 keys such as `dinov2_vits14`, `dinov2_vitb14_reg`, and timm aliases such as `vit_small_patch14_dinov2`
- DINOv3 keys such as `dinov3_vitb16`, `dinov3_vitl16plus`, and timm aliases such as `vit_base_patch16_dinov3`

## Build

```bash
cmake --build build --config Debug --target inferrt_sample_classification
```

## Generate weights

Run in a Python environment with `torch`, `torchvision`, and `opencv-python` installed:

```bash
python samples/model/python/classification_gen_wts.py -m alexnet
python samples/model/python/classification_gen_wts.py -m mobilenet_v2
python samples/model/python/classification_gen_wts.py -m mobilenet_v3_large
python samples/model/python/classification_gen_wts.py -m mobilenet_v3_small
python samples/model/python/classification_gen_wts.py -m resnet50
python samples/model/python/classification_gen_wts.py -m vgg16
```

For timm-backed ResNet and ViT variants:

```bash
python samples/model/python/classification_gen_wts.py -b timm -m resnet18
python samples/model/python/classification_gen_wts.py -b timm -m vit_base_patch16_384
python samples/model/python/dino_gen_wts.py -b timm -m vit_base_patch16_dinov3
```

For official DINO weights:

```bash
python samples/model/python/dino_gen_wts.py -b torchhub -m dinov2_vits14
python samples/model/python/dino_gen_wts.py -b torchhub -m dinov2_vits14 --hub-repo <local-dinov2-repo> --hub-source local
python samples/model/python/dino_gen_wts.py -b torchhub -m dinov2_vits14 --hub-repo <local-dinov2-repo> --hub-source local --hub-weights <dinov2-vits14-pretrain.pth>
python samples/model/python/dino_gen_wts.py -b transformers -m dinov3_vitb16
python samples/model/python/dino_gen_wts.py -b transformers -m dinov3_vitb16 --hf-model-id facebook/dinov3-vitb16-pretrain-lvd1689m
python samples/model/python/dino_gen_wts.py -b transformers -m dinov3_vitb16 --local-files-only
```

For native TensorRT, pass a single `.safetensors` file directly as `--weights-file`. This includes timm ResNet-18/50 and the original Hugging Face DINOv3 ViT-S/16 and ViT-B/16 checkpoints; choose the matching `--model`. Sharded index files are not supported. The sample caches its engine next to the weights, so copy read-only checkpoints into a writable directory first. See the [GPU parity tests](../../../tests/python/test_safetensors_parity.py).

DINO models export feature-vector backbones rather than 1000-class logits. Use `dino_gen_wts.py` and `dino_export_onnx.py` for DINO conversion.

List supported models for a backend:

```bash
python samples/model/python/classification_gen_wts.py -l
python samples/model/python/classification_gen_wts.py -b timm -l
python samples/model/python/dino_gen_wts.py -b transformers -l
```

## Run

```bash
build/bin/inferrt_sample_classification.exe --model <model_name> --weights-file <weights_or_model_file> [--runtime tensorrt:0|onnxruntime:cpu|onnxruntime:0|openvino:cpu] [--warmup N] [--repeat N]
build/bin/inferrt_sample_classification.exe --help
```

Examples:

```bash
build/bin/inferrt_sample_classification.exe --model dinov3_vits16 --weights-file build/model.safetensors --image-path assets/pics/dog.jpg --runtime tensorrt:0
build/bin/inferrt_sample_classification.exe --model alexnet --weights-file assets/models/alexnet/alexnet.wts --image-path assets/pics/dog.jpg
build/bin/inferrt_sample_classification.exe --model mobilenet_v2 --weights-file assets/models/mobilenet/mobilenet_v2.wts --image-path assets/pics/dog.jpg --label-file assets/imagenet1000_clsidx_to_labels.txt
build/bin/inferrt_sample_classification.exe --model resnet50 --weights-file assets/models/resnet/resnet50.wts --image-path assets/pics/dog.jpg --label-file assets/imagenet1000_clsidx_to_labels.txt
build/bin/inferrt_sample_classification.exe --model resnet50 --weights-file D:/Models/resnet/<checkpoint-stem-or-dir>/resnet50.onnx --image-path assets/pics/dog.jpg --label-file assets/imagenet1000_clsidx_to_labels.txt --runtime openvino:cpu
build/bin/inferrt_sample_classification.exe --model resnet50 --weights-file assets/models/resnet/resnet50.wts --image-path assets/pics/dog.jpg --label-file assets/imagenet1000_clsidx_to_labels.txt --runtime tensorrt:0 --warmup 10 --repeat 100
```

Defaults:

- `image_path`: `assets/pics/dog.jpg`
- `label_file`: `assets/imagenet1000_clsidx_to_labels.txt`
- `runtime`: `tensorrt:0`; use `onnxruntime:0` for ONNX Runtime GPU or `onnxruntime:cpu`/`openvino:cpu` for CPU graph models
- `warmup`: `0`
- `repeat`: `1`

## Extend

When a new ImageNet-style classification model is added:

1. register the model in `inferrt_model`
2. add its builder to `TORCHVISION_MODEL_ZOO` or handle it in `create_model()` inside `samples/model/python/classification_model_zoo.py`
3. add a smoke test for the model key in `tests/model` and `tests/python`
