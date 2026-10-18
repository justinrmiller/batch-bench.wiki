Embedding models turn each image into one feature vector. The CLIP and SigLIP 2 presets load the vision tower only, which is what an embedding job keeps on the GPU.

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [clip-vit-b32](#clip-vit-b32) | **64** · 495 img/s | — |
| [clip-vit-l14](#clip-vit-l14) | — | — |
| [siglip2-base](#siglip2-base) | — | — |
| [dinov2-small](#dinov2-small) | — | — |
| [dinov2-base](#dinov2-base) | — | — |

## clip-vit-b32

[`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) · CLIP ViT-B/32 image embeddings (vision tower only), 224x224 · 87.8M parameters · default preset for `-t embedding`

### Apple M4 Pro (MPS)

**Recommended: batch 64, 1 worker.** 495.1 img/s, step p50 128.9 ms, peak memory 1.4 GiB (4% of the 37.4 GiB budget). Fastest: batch 512 at 518.1 img/s. Largest batch that fit: 2048 (no out-of-memory).

<sub>Inference · fp16 autocast · 1 DataLoader worker · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1, transformers 5.20.1, Python 3.12.11, macOS 27.0.1 · run 2026-10-18 20:25 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 107.3 | 109.1 | 9.2 | 9.6 | 1% | 367 MiB (1%) |  |
| 2 | 1 | ok | 172.9 | 174.8 | 11.4 | 12.0 | 1% | 367 MiB (1%) |  |
| 4 | 1 | ok | 243.1 | 243.4 | 16.4 | 16.9 | 1% | 367 MiB (1%) |  |
| 8 | 1 | ok | 332.5 | 335.2 | 23.9 | 24.4 | 1% | 399 MiB (1%) |  |
| 16 | 1 | ok | 409.6 | 412.7 | 38.8 | 39.5 | 0% | 431 MiB (1%) |  |
| 32 | 1 | ok | 468.6 | 470.9 | 68.0 | 68.8 | 0% | 1.4 GiB (4%) |  |
| 64 | 1 | ok | 495.1 | 496.3 | 128.9 | 129.6 | 0% | 1.4 GiB (4%) | **recommended** |
| 128 | 1 | ok | 506.8 | 507.6 | 252.2 | 252.7 | 0% | 1.4 GiB (4%) |  |
| 256 | 1 | ok | 510.0 | 515.2 | 496.9 | 520.1 | 0% | 1.4 GiB (4%) |  |
| 512 | 1 | ok | 518.1 | 519.3 | 986.0 | 991.5 | 0% | 2.4 GiB (6%) | fastest |
| 1024 | 1 | ok | 483.8 | 485.3 | 2110.1 | 2130.0 | 0% | 4.0 GiB (11%) |  |
| 2048 | 1 | ok | 469.3 | 471.7 | 4341.6 | 4506.5 | 0% | 6.9 GiB (19%) |  |

**Observations**

- **Throughput flattens after batch 64.** Batch 1 → 64 gains 4.6×. Batch 128 adds only 2.4% more, and the peak is 518.1 img/s at batch 512.
- **Past 512 it gets slower:** −6.6% at 1024 and −9.4% at 2048. Stay at or below 512.
- **Bigger batches mostly add latency.** Device time per image falls from 9.2 ms at batch 1 to about 2.0 ms at batch 64 and barely moves after that. The step time keeps growing: 129 ms at 64, 252 ms at 128, 986 ms at 512.
- **The GPU is the bottleneck, even with one DataLoader worker.** Data wait is ≤1.3% at every size and ≤0.3% from batch 32 up. More workers can win back at most that wait share.
- **Memory is not the constraint.** Nothing ran out of memory up to batch 2048, which peaked at 6.9 GiB (19% of the 37.4 GiB budget).
- **Steps are steady.** p95 is within 5% of p50 at every size, so there's no sign of throttling.
- **64 vs. 128 is within run-to-run noise.** Batch 64 was 4.4% below the fastest result in this run, inside the 5% tolerance. In the earlier run it was 7.6% below, so that run picked 128. Batch 64 moved 3.3% between runs; every other size above 1 moved ≤1.2%. Pick **64** for half the step latency, or **128** for 2.4% more throughput and a choice that holds across runs.
- **Measured before the prefetch-drain timing fix** (4c7bfd7), which corrected inflated throughput for input-bound loaders. These runs waited on data ≤1.3% of the time, so the fix shouldn't change them; a rerun would confirm.

**Notes from batch-bench**

- No out-of-memory up to batch 2048; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.

**Reproduce**

```bash
uv run batch-bench run -m clip-vit-b32 --precision fp16 --num-workers 1 --max-batch-size 2048
```

<details>
<summary>All runs (2)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-18 20:25 UTC | 1–2048 | 64 (495.1 img/s) | 512 (518.1 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/apple-m4-pro/20261018-202514-mps0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/apple-m4-pro/20261018-202514-mps0.csv) |
| 2026-10-18 20:22 UTC | 1–512 | 128 (506.7 img/s) | 512 (518.6 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/apple-m4-pro/20261018-202219-mps0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/apple-m4-pro/20261018-202219-mps0.csv) |

End-to-end img/s by batch size, newest run first. *Change* is the newest run against the oldest shown.

| Batch | 2026-10-18 20:25 UTC | 2026-10-18 20:22 UTC | Change |
| ---: | ---: | ---: | ---: |
| 1 | 107.3 | 104.7 | +2.5% |
| 2 | 172.9 | 174.6 | -1.0% |
| 4 | 243.1 | 242.3 | +0.3% |
| 8 | 332.5 | 332.8 | -0.1% |
| 16 | 409.6 | 411.7 | -0.5% |
| 32 | 468.6 | 465.6 | +0.6% |
| 64 | 495.1 | 479.3 | +3.3% |
| 128 | 506.8 | 506.7 | +0.0% |
| 256 | 510.0 | 504.1 | +1.2% |
| 512 | 518.1 | 518.6 | -0.1% |
| 1024 | 483.8 | - | - |
| 2048 | 469.3 | - | - |

</details>

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m clip-vit-b32` on this machine.

## clip-vit-l14

[`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14) · CLIP ViT-L/14 image embeddings (vision tower only), 224x224

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m clip-vit-l14` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m clip-vit-l14` on this machine.

## siglip2-base

[`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224) · SigLIP 2 ViT-B/16 image embeddings (vision tower only), 224x224

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m siglip2-base` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m siglip2-base` on this machine.

## dinov2-small

[`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small) · DINOv2 ViT-S/14 self-supervised image features

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m dinov2-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m dinov2-small` on this machine.

## dinov2-base

[`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base) · DINOv2 ViT-B/14 self-supervised image features

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m dinov2-base` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m dinov2-base` on this machine.
