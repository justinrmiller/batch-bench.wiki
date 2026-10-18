Detectors return boxes and class scores. The DETR and YOLOS presets keep each image's aspect ratio and pad the batch; the RT-DETR, RT-DETRv2 and D-FINE presets resize every image to 640×640.

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [detr-resnet-50](#detr-resnet-50) | — | — |
| [rtdetr-v2-r18](#rtdetr-v2-r18) | — | — |
| [rtdetr-r50](#rtdetr-r50) | — | — |
| [dfine-small](#dfine-small) | — | — |
| [yolos-small](#yolos-small) | — | — |

## detr-resnet-50

[`facebook/detr-resnet-50`](https://huggingface.co/facebook/detr-resnet-50) · DETR, ResNet-50 backbone, COCO; 800px shortest edge · default preset for `-t object-detection`

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m detr-resnet-50` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m detr-resnet-50` on this machine.

## rtdetr-v2-r18

[`PekingU/rtdetr_v2_r18vd`](https://huggingface.co/PekingU/rtdetr_v2_r18vd) · RT-DETRv2 real-time detector, ResNet-18, 640x640

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m rtdetr-v2-r18` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m rtdetr-v2-r18` on this machine.

## rtdetr-r50

[`PekingU/rtdetr_r50vd`](https://huggingface.co/PekingU/rtdetr_r50vd) · RT-DETR real-time detector, ResNet-50, 640x640

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m rtdetr-r50` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m rtdetr-r50` on this machine.

## dfine-small

[`ustc-community/dfine-small-coco`](https://huggingface.co/ustc-community/dfine-small-coco) · D-FINE small real-time detector, COCO, 640x640

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m dfine-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m dfine-small` on this machine.

## yolos-small

[`hustvl/yolos-small`](https://huggingface.co/hustvl/yolos-small) · YOLOS ViT-S detector, COCO

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m yolos-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m yolos-small` on this machine.
