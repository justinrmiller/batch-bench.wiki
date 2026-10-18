Embedding models turn each image into one feature vector. The CLIP and SigLIP 2 presets load the vision tower only, which is what an embedding job keeps on the GPU.

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [clip-vit-b32](#clip-vit-b32) | **64** · 495 img/s | **1024** · 1,510 img/s |
| [clip-vit-l14](#clip-vit-l14) | — | — |
| [siglip2-base](#siglip2-base) | — | — |
| [dinov2-small](#dinov2-small) | — | — |
| [dinov2-base](#dinov2-base) | — | — |

## clip-vit-b32

[`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) · CLIP ViT-B/32 image embeddings (vision tower only), 224x224 · 87.8M parameters · default preset for `-t embedding`

| Machine | Recommended batch | img/s | Step p50 ms | Peak mem | Fastest batch (img/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M4 Pro (MPS) | **64** | 495.1 | 128.9 | 1.4 GiB (4%) | 512 (518.1) |
| AMD Radeon AI PRO R9700 (ROCm) | **1024** | 1,509.7 | 375.2 | 3.1 GiB (10%) | 1024 (1,509.7) |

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

**Recommended: batch 1024, 4 workers.** 1,509.7 img/s, step p50 375.2 ms, peak memory 3.1 GiB (10% of the 31.7 GiB budget). Fastest: batch 1024 at 1,509.7 img/s. Largest batch that fit: 1024 (no out-of-memory).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-18 21:48 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 156.9 | 168.3 | 5.9 | 9.3 | 1% | 460 MiB (1%) |  |
| 2 | 1 | ok | 334.6 | 348.4 | 5.7 | 6.3 | 3% | 462 MiB (1%) |  |
| 4 | 1 | ok | 481.8 | 661.4 | 6.0 | 6.4 | 27% | 462 MiB (1%) |  |
| 8 | 1 | ok | 518.2 | 1,039.1 | 7.7 | 7.8 | 50% | 480 MiB (1%) |  |
| 16 | 1 | ok | 311.0 | 1,588.5 | 10.1 | 10.3 | 80% | 498 MiB (2%) |  |
| 32 | 1 | ok | 475.5 | 2,284.9 | 14.0 | 14.3 | 79% | 538 MiB (2%) |  |
| 64 | 1 | ok | 409.4 | 2,586.3 | 24.7 | 24.9 | 84% | 596 MiB (2%) |  |
| 128 | 1 | ok | 388.4 | 3,265.7 | 39.2 | 40.6 | 88% | 726 MiB (2%) |  |
| 256 | 1 | ok | 437.3 | 3,399.0 | 75.3 | 76.1 | 87% | 1.1 GiB (4%) |  |
| 512 | 1 | ok | 461.2 | 3,518.5 | 145.5 | 149.4 | 87% | 1.8 GiB (6%) |  |
| 1024 | 1 | ok | 471.7 | 3,546.4 | 288.7 | 291.6 | 87% | 3.1 GiB (10%) |  |
| 1 | 2 | ok | 173.8 | 176.4 | 5.7 | 6.3 | 1% | 460 MiB (1%) |  |
| 2 | 2 | ok | 319.4 | 331.1 | 6.0 | 7.3 | 1% | 462 MiB (1%) |  |
| 4 | 2 | ok | 589.0 | 579.7 | 6.9 | 7.2 | 1% | 462 MiB (1%) |  |
| 8 | 2 | ok | 865.2 | 1,139.8 | 7.0 | 8.8 | 22% | 480 MiB (1%) |  |
| 16 | 2 | ok | 598.2 | 1,582.5 | 10.1 | 10.5 | 63% | 498 MiB (2%) |  |
| 32 | 2 | ok | 590.5 | 2,274.1 | 14.1 | 14.4 | 75% | 538 MiB (2%) |  |
| 64 | 2 | ok | 734.4 | 2,713.1 | 23.6 | 25.6 | 74% | 596 MiB (2%) |  |
| 128 | 2 | ok | 694.9 | 3,188.1 | 40.1 | 44.2 | 78% | 726 MiB (2%) |  |
| 256 | 2 | ok | 717.6 | 3,308.6 | 77.4 | 81.5 | 78% | 1.1 GiB (4%) |  |
| 512 | 2 | ok | 818.4 | 3,366.5 | 152.1 | 180.5 | 75% | 1.8 GiB (6%) |  |
| 1024 | 2 | ok | 815.6 | 3,530.8 | 290.0 | 309.3 | 77% | 3.1 GiB (10%) |  |
| 1 | 4 | ok | 180.1 | 182.7 | 5.5 | 5.6 | 1% | 460 MiB (1%) |  |
| 2 | 4 | ok | 348.1 | 362.4 | 5.5 | 6.2 | 1% | 462 MiB (1%) |  |
| 4 | 4 | ok | 619.4 | 630.4 | 6.3 | 8.5 | 1% | 462 MiB (1%) |  |
| 8 | 4 | ok | 1,098.3 | 1,177.3 | 6.8 | 9.8 | 2% | 480 MiB (1%) |  |
| 16 | 4 | ok | 1,234.3 | 1,732.5 | 9.2 | 11.4 | 28% | 498 MiB (2%) |  |
| 32 | 4 | ok | 986.2 | 2,234.8 | 14.3 | 15.7 | 56% | 538 MiB (2%) |  |
| 64 | 4 | ok | 1,220.1 | 2,540.2 | 25.2 | 26.2 | 54% | 596 MiB (2%) |  |
| 128 | 4 | ok | 1,216.9 | 3,432.7 | 37.3 | 44.9 | 62% | 726 MiB (2%) |  |
| 256 | 4 | ok | 1,257.8 | 3,310.0 | 77.3 | 81.8 | 62% | 1.1 GiB (4%) |  |
| 512 | 4 | ok | 1,401.6 | 2,621.7 | 195.3 | 196.4 | 47% | 1.8 GiB (6%) |  |
| 1024 | 4 | ok | 1,509.7 | 2,729.1 | 375.2 | 480.3 | 45% | 3.1 GiB (10%) | **recommended**, fastest |

**Observations**

- **Input-bound at every worker count.** The pick, batch 1024 with 4 workers, waited on the DataLoader 45% of the time; with 1 worker the wait is ≥79% from batch 16 up. The GPU alone ran 3,546 img/s at batch 1024 (Dev img/s, 1 worker), 2.3× what the pipeline delivered.
- **Workers matter more than batch size.** At batch 1024, 1 worker gets 471.7 img/s, 2 get 815.6 and 4 get 1,509.7: each worker supplies roughly 380–470 img/s. This sweep stopped at 4 of the 11 default workers; rerun with `--num-workers 4,8,11` before relying on the batch size.
- **The pick is the largest batch tested, so it may not be the knee.** With 4 workers, throughput was still rising at 1024 (+7.7% over 512), and nothing ran out of memory (3.1 GiB, 10% of the budget).
- **Batch 16 with 4 workers is the low-latency alternative:** 1,234.3 img/s (82% of the pick) at a 9.2 ms step p50, against 375.2 ms at 1024.
- **More workers slow the device step at the largest batches.** At batch 1024, step p50 is 288.7 ms with 1 worker and 375.2 ms with 4 (Dev img/s 3,546 vs. 2,729), and p95 is 28% above p50 at the pick. The step includes the host-to-device copy, so the workers competing for the 6-core CPU are the likely cause.
- **The curves are uneven.** Batch 16 is slower than batch 8 with 1 and 2 workers (311.0 vs. 518.2 and 598.2 vs. 865.2 img/s), and batch 32 dips with 4 (986.2, against 1,234.3 at 16 and 1,220.1 at 64). This is the only run, so a rerun would show whether the dips are real.
- **Against the M4 Pro:** 2.9× its best end-to-end result (518.1 img/s), and the GPU alone is 6.8× faster (3,546 vs. 519.3 Dev img/s). With one worker the two are level (518.2 img/s here at batch 8), but the M4 Pro is GPU-bound there and this machine input-bound. Precision differs: bf16 here, fp16 on the M4 Pro.
- **Measured after the prefetch-drain timing fix** (4c7bfd7), which matters here: it corrected inflated throughput for input-bound loaders.

**Notes from batch-bench**

- Input-bound: the device waited on the DataLoader 45% of the time. The device alone could do 2,729 img/s versus 1,510 img/s end-to-end. Add workers (`--num-workers`), speed up decoding/preprocessing, or move preprocessing to the GPU before raising the batch size.
- No out-of-memory up to batch 1024; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.
- Throughput was still highest at the largest batch tested.

**Reproduce**

```bash
uv run batch-bench run -m clip-vit-b32 --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-18 21:48 UTC | 1–1024 | 1024 (1,509.7 img/s) | 1024 (1,509.7 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261018-214843-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261018-214843-rocm0.csv) |

</details>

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
