SegFormer and UperNet return per-pixel class logits (semantic segmentation); Mask2Former returns mask and class predictions per query (instance segmentation).

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [segformer-b0](#segformer-b0) | **4** · 94 img/s | — |
| [segformer-b5](#segformer-b5) | — | — |
| [upernet-convnext-small](#upernet-convnext-small) | — | — |
| [mask2former-swin-tiny](#mask2former-swin-tiny) | — | — |

## segformer-b0

[`nvidia/segformer-b0-finetuned-ade-512-512`](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) · SegFormer-B0 semantic segmentation, ADE20k, 512x512 · 3.8M parameters · default preset for `-t image-segmentation`

### Apple M4 Pro (MPS)

**Recommended: batch 4, 1 worker.** 94.4 img/s, step p50 42.2 ms, peak memory 1.2 GiB (3% of the 37.4 GiB budget). Fastest: batch 8 at 94.5 img/s. Largest batch that fit: 128 (no out-of-memory).

<sub>Inference · fp16 autocast · 1 DataLoader worker · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1, transformers 5.20.1, Python 3.12.11, macOS 27.0.1 · run 2026-10-18 21:24 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 78.8 | 79.5 | 12.6 | 12.8 | 1% | 1.1 GiB (3%) |  |
| 2 | 1 | ok | 86.9 | 87.4 | 22.9 | 23.3 | 1% | 1.1 GiB (3%) |  |
| 4 | 1 | ok | 94.4 | 94.8 | 42.2 | 42.5 | 1% | 1.2 GiB (3%) | **recommended** |
| 8 | 1 | ok | 94.5 | 94.8 | 84.4 | 84.7 | 0% | 2.2 GiB (6%) | fastest |
| 16 | 1 | ok | 80.7 | 80.5 | 198.7 | 200.2 | 0% | 2.8 GiB (8%) |  |
| 32 | 1 | ok | 76.5 | 76.6 | 417.7 | 419.0 | 0% | 5.1 GiB (14%) |  |
| 64 | 1 | ok | 72.3 | 72.3 | 884.6 | 888.2 | 0% | 10.6 GiB (28%) |  |
| 128 | 1 | ok | 33.1 | 33.1 | 3862.5 | 3877.9 | 0% | 17.7 GiB (47%) |  |

**Observations**

- **Small batches win.** Throughput peaks at batch 8 (94.5 img/s), and batch 4 gets 94.4, so it's the pick. Batch 1 already reaches 78.8 img/s: batching adds only 20% before the GPU is saturated.
- **Past 8 it gets slower, not just flatter:** −15% at 16, −19% at 32, −24% at 64 and −65% at 128. Device time per image climbs from 10.5 ms at batch 4 and 8 to 13.8 ms at 64 and 30.2 ms at 128.
- **There's no throughput to find above 128.** batch-bench notes that nothing ran out of memory, but with throughput falling, a larger `--max-batch-size` would only locate the memory ceiling.
- **Activations, not weights, take the memory.** Peak memory is 1.2 GiB at the pick, 10.6 GiB at 64 and 17.7 GiB (47% of the budget) at 128: 13× what CLIP ViT-B/32 used at batch 128 on this machine, from a model with a 23rd of its parameters (3.8M vs. 87.8M).
- **The slowdown at 128 isn't the Mac swapping.** System swap use was the same before and after the run (1.2 GB).
- **The GPU is the bottleneck with one DataLoader worker.** Data wait is ≤1.3% at every size, and img/s is within 1% of Dev img/s.
- **Steps are steady.** p95 is within 2.1% of p50 at every size.
- **Measured after the prefetch-drain timing fix** (4c7bfd7), unlike the CLIP runs on this machine.

**Notes from batch-bench**

- No out-of-memory up to batch 128; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.

**Reproduce**

```bash
uv run batch-bench run -m segformer-b0 --precision fp16 --num-workers 1 --max-batch-size 128
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-18 21:24 UTC | 1–128 | 4 (94.4 img/s) | 8 (94.5 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/apple-m4-pro/20261018-212419-mps0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/apple-m4-pro/20261018-212419-mps0.csv) |

</details>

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
