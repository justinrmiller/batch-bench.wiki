SegFormer and UperNet return per-pixel class logits (semantic segmentation); Mask2Former returns mask and class predictions per query (instance segmentation).

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [segformer-b0](#segformer-b0) | — | — |
| [segformer-b5](#segformer-b5) | — | — |
| [upernet-convnext-small](#upernet-convnext-small) | — | — |
| [mask2former-swin-tiny](#mask2former-swin-tiny) | — | — |

## segformer-b0

[`nvidia/segformer-b0-finetuned-ade-512-512`](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) · SegFormer-B0 semantic segmentation, ADE20k, 512x512 · default preset for `-t image-segmentation`

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m segformer-b0` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m segformer-b0` on this machine.

## segformer-b5

[`nvidia/segformer-b5-finetuned-ade-640-640`](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640) · SegFormer-B5 semantic segmentation, ADE20k, 640x640

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m segformer-b5` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m segformer-b5` on this machine.

## upernet-convnext-small

[`openmmlab/upernet-convnext-small`](https://huggingface.co/openmmlab/upernet-convnext-small) · UperNet + ConvNeXt-S semantic segmentation, ADE20k

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m upernet-convnext-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m upernet-convnext-small` on this machine.

## mask2former-swin-tiny

[`facebook/mask2former-swin-tiny-coco-instance`](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance) · Mask2Former + Swin-T instance segmentation, COCO

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m mask2former-swin-tiny` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m mask2former-swin-tiny` on this machine.
