Embedding models turn each image into one feature vector. The CLIP and SigLIP 2 presets load the vision tower only, which is what an embedding job keeps on the GPU.

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [clip-vit-b32](#clip-vit-b32) | **64** · 495 img/s | **128** · 1,347 img/s |
| [clip-vit-l14](#clip-vit-l14) | — | **16** · 359 img/s |
| [siglip2-base](#siglip2-base) | — | **128** · 1,332 img/s |
| [dinov2-small](#dinov2-small) | — | **128** · 1,274 img/s |
| [dinov2-base](#dinov2-base) | — | **32** · 1,107 img/s |

## clip-vit-b32

[`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) · CLIP ViT-B/32 image embeddings (vision tower only), 224x224 · 87.8M parameters · default preset for `-t embedding`

| Machine | Recommended batch | img/s | Step p50 ms | Peak mem | Fastest batch (img/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M4 Pro (MPS) | **64** | 495.1 | 128.9 | 1.4 GiB (4%) | 512 (518.1) |
| AMD Radeon AI PRO R9700 (ROCm) | **128** | 1,347.0 | 36.4 | 726 MiB (3%) | 128 (1,347.0) |

### Apple M4 Pro (MPS)

**Recommended: batch 64, 1 worker.** 495.1 img/s, step p50 128.9 ms, peak memory 1.4 GiB (4% of the 37.4 GiB budget). Fastest: batch 512 at 518.1 img/s. Largest batch that fit: 2048 (no out-of-memory).

<sub>Inference · fp16 autocast · 1 DataLoader worker · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1, transformers 5.20.1, Python 3.12.11, macOS 27.0.1 · run 2026-10-18 20:25 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 107.3 | 109.1 | 9.2 | 9.6 | 1% | 367 MiB (1%) | - |  |
| 2 | 1 | ok | 172.9 | 174.8 | 11.4 | 12.0 | 1% | 367 MiB (1%) | - |  |
| 4 | 1 | ok | 243.1 | 243.4 | 16.4 | 16.9 | 1% | 367 MiB (1%) | - |  |
| 8 | 1 | ok | 332.5 | 335.2 | 23.9 | 24.4 | 1% | 399 MiB (1%) | - |  |
| 16 | 1 | ok | 409.6 | 412.7 | 38.8 | 39.5 | 0% | 431 MiB (1%) | - |  |
| 32 | 1 | ok | 468.6 | 470.9 | 68.0 | 68.8 | 0% | 1.4 GiB (4%) | - |  |
| 64 | 1 | ok | 495.1 | 496.3 | 128.9 | 129.6 | 0% | 1.4 GiB (4%) | - | **recommended** |
| 128 | 1 | ok | 506.8 | 507.6 | 252.2 | 252.7 | 0% | 1.4 GiB (4%) | - |  |
| 256 | 1 | ok | 510.0 | 515.2 | 496.9 | 520.1 | 0% | 1.4 GiB (4%) | - |  |
| 512 | 1 | ok | 518.1 | 519.3 | 986.0 | 991.5 | 0% | 2.4 GiB (6%) | - | fastest |
| 1024 | 1 | ok | 483.8 | 485.3 | 2110.1 | 2130.0 | 0% | 4.0 GiB (11%) | - |  |
| 2048 | 1 | ok | 469.3 | 471.7 | 4341.6 | 4506.5 | 0% | 6.9 GiB (19%) | - |  |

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

**Recommended: batch 128, 4 workers.** 1,347.0 img/s, step p50 36.4 ms, peak memory 726 MiB (3% of the 23.9 GiB budget). Fastest: batch 128 at 1,347.0 img/s. Largest batch that fit: 1024 (no out-of-memory).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 08:53 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 158.1 | 173.2 | 5.8 | 7.7 | 1% | 460 MiB (2%) | 429 MiB |  |
| 2 | 1 | ok | 318.6 | 330.9 | 6.0 | 6.3 | 1% | 462 MiB (2%) | 163 MiB |  |
| 4 | 1 | ok | 451.7 | 619.9 | 6.5 | 7.1 | 23% | 462 MiB (2%) | 176 MiB |  |
| 8 | 1 | ok | 504.1 | 1,060.9 | 7.5 | 7.6 | 51% | 480 MiB (2%) | 204 MiB |  |
| 16 | 1 | ok | 298.4 | 1,630.5 | 9.8 | 9.9 | 81% | 498 MiB (2%) | 260 MiB |  |
| 32 | 1 | ok | 482.7 | 2,333.5 | 13.7 | 13.8 | 79% | 538 MiB (2%) | 375 MiB |  |
| 64 | 1 | ok | 346.1 | 2,620.7 | 24.4 | 24.9 | 87% | 596 MiB (2%) | 507 MiB |  |
| 128 | 1 | ok | 442.6 | 2,691.7 | 47.6 | 48.5 | 83% | 726 MiB (3%) | 790 MiB |  |
| 256 | 1 | ok | 436.4 | 2,680.1 | 95.5 | 97.5 | 84% | 1.1 GiB (5%) | 1.3 GiB |  |
| 512 | 1 | ok | 485.0 | 3,008.6 | 170.2 | 192.0 | 84% | 1.8 GiB (7%) | 2.4 GiB |  |
| 1024 | 1 | ok | 495.3 | 3,512.1 | 291.6 | 295.2 | 86% | 3.1 GiB (13%) | 4.5 GiB |  |
| 1 | 2 | ok | 167.1 | 174.1 | 5.7 | 6.1 | 1% | 460 MiB (2%) | 181 MiB |  |
| 2 | 2 | ok | 322.6 | 333.3 | 6.0 | 6.4 | 1% | 462 MiB (2%) | 190 MiB |  |
| 4 | 2 | ok | 578.7 | 602.9 | 6.6 | 7.1 | 2% | 462 MiB (2%) | 215 MiB |  |
| 8 | 2 | ok | 942.5 | 1,028.0 | 7.8 | 8.6 | 5% | 480 MiB (2%) | 271 MiB |  |
| 16 | 2 | ok | 588.8 | 1,616.4 | 9.9 | 10.2 | 63% | 498 MiB (2%) | 361 MiB |  |
| 32 | 2 | ok | 572.2 | 2,309.6 | 13.9 | 14.2 | 75% | 538 MiB (2%) | 537 MiB |  |
| 64 | 2 | ok | 664.2 | 2,626.5 | 24.4 | 25.1 | 77% | 596 MiB (2%) | 654 MiB |  |
| 128 | 2 | ok | 810.6 | 3,212.4 | 39.8 | 44.0 | 74% | 726 MiB (3%) | 1.0 GiB |  |
| 256 | 2 | ok | 766.4 | 3,289.3 | 77.8 | 81.4 | 77% | 1.1 GiB (5%) | 1.6 GiB |  |
| 512 | 2 | ok | 855.5 | 3,387.4 | 151.1 | 161.4 | 75% | 1.8 GiB (7%) | 3.1 GiB |  |
| 1024 | 2 | ok | 863.9 | 3,503.1 | 292.3 | 294.7 | 75% | 3.1 GiB (13%) | 5.8 GiB |  |
| 1 | 4 | ok | 168.3 | 173.7 | 5.8 | 6.1 | 1% | 460 MiB (2%) | 229 MiB |  |
| 2 | 4 | ok | 326.9 | 348.9 | 5.7 | 6.3 | 1% | 462 MiB (2%) | 252 MiB |  |
| 4 | 4 | ok | 604.3 | 597.6 | 6.7 | 7.5 | 1% | 462 MiB (2%) | 297 MiB |  |
| 8 | 4 | ok | 1,076.1 | 1,195.1 | 6.7 | 9.4 | 2% | 480 MiB (2%) | 392 MiB |  |
| 16 | 4 | ok | 958.5 | 1,578.8 | 10.1 | 11.1 | 38% | 498 MiB (2%) | 564 MiB |  |
| 32 | 4 | ok | 957.8 | 2,225.8 | 14.4 | 17.7 | 57% | 538 MiB (2%) | 840 MiB |  |
| 64 | 4 | ok | 1,052.8 | 3,447.3 | 18.6 | 25.9 | 65% | 596 MiB (2%) | 1.1 GiB |  |
| 128 | 4 | ok | 1,347.0 | 3,511.9 | 36.4 | 44.7 | 59% | 726 MiB (3%) | 1.7 GiB | **recommended**, fastest |
| 256 | 4 | ok | 1,221.5 | 3,422.8 | 74.8 | 82.8 | 63% | 1.1 GiB (5%) | 3.1 GiB |  |
| 512 | 4 | ok | 1,335.1 | 3,389.4 | 151.1 | 175.2 | 60% | 1.8 GiB (7%) | 5.0 GiB |  |
| 1024 | 4 | ok | 1,329.6 | 3,485.8 | 293.8 | 303.8 | 62% | 3.1 GiB (13%) | 9.8 GiB |  |

**Observations**

- **Input-bound at every worker count.** With 4 workers the device waited on the DataLoader 38–65% of the time from batch 16 up; with 1 worker, 79–87%. From batch 128 up, 1 worker gets 436–495 img/s, 2 get 766–864 and 4 get 1,222–1,347, so each added worker supplies less, about 300–500 img/s.
- **The pick is batch 128 with 4 workers:** 1,347.0 img/s at a 36.4 ms step p50 and 0.7 GiB. Larger batches add latency but no throughput (1,329.6 img/s at 1024, 293.8 ms). The sweep stopped at 4 of the 11 default workers, and workers are the lever here, not batch size.
- **The device is fastest when kept busy.** Its own rate (Dev img/s) at batch 128 is 2,691.7 with 1 worker, 3,212.4 with 2 and 3,511.9 with 4. With one worker the GPU idles between steps, likely clocking down. Alone it peaks around 3,500 img/s, 2.6× what the pipeline delivers.
- **Batch 16 is slower than batch 8 at every worker count:** 298.4 vs. 504.1 img/s with 1 worker, 588.8 vs. 942.5 with 2 and 958.5 vs. 1,076.1 with 4. The 2026-10-18 run showed the same dip with 1 and 2 workers, so it's repeatable. It comes from the input pipeline: data wait jumps (1.5% → 38.4% with 4 workers) while Dev img/s rises.
- **Memory is no constraint:** 3.1 GiB (13% of the 23.9 GiB budget) at batch 1024. Host RAM costs more there: 9.8 GiB with 4 workers.
- **Against the M4 Pro:** 2.6× its best end-to-end result (518.1 img/s), and the device alone is 6.8× faster (3,511.9 vs. 519.3 Dev img/s). With one worker the two are about level (504.1 img/s here at batch 8). Precision differs: bf16 here, fp16 on the M4 Pro.

**Notes from batch-bench**

- Input-bound: the device waited on the DataLoader 59% of the time. The device alone could do 3,512 img/s versus 1,347 img/s end-to-end. Add workers (`--num-workers`), speed up decoding/preprocessing, or move preprocessing to the GPU before raising the batch size.
- No out-of-memory up to batch 1024; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.

**Reproduce**

```bash
uv run batch-bench run -m clip-vit-b32 --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 08:53 UTC | 1–1024 | 128 (1,347.0 img/s) | 128 (1,347.0 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-085313-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-085313-rocm0.csv) |

</details>

## clip-vit-l14

[`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14) · CLIP ViT-L/14 image embeddings (vision tower only), 224x224 · 304.0M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m clip-vit-l14` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 16, 1 worker.** 359.5 img/s, step p50 44.0 ms, peak memory 1.4 GiB (6% of the 23.9 GiB budget). Fastest: batch 16 at 359.5 img/s. Largest batch that fit: 1024 (no out-of-memory).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 09:12 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 73.8 | 76.7 | 13.0 | 14.1 | 1% | 1.2 GiB (5%) | 450 MiB |  |
| 2 | 1 | ok | 134.5 | 139.4 | 14.3 | 15.8 | 1% | 1.3 GiB (5%) | 164 MiB |  |
| 4 | 1 | ok | 213.1 | 220.4 | 18.2 | 20.1 | 1% | 1.3 GiB (5%) | 178 MiB |  |
| 8 | 1 | ok | 298.1 | 303.9 | 26.3 | 27.8 | 1% | 1.3 GiB (6%) | 205 MiB |  |
| 16 | 1 | ok | 359.5 | 363.7 | 44.0 | 44.6 | 0% | 1.4 GiB (6%) | 264 MiB | **recommended**, fastest |
| 32 | 1 | ok | 327.1 | 359.6 | 89.0 | 90.2 | 9% | 1.7 GiB (7%) | 375 MiB |  |
| 64 | 1 | ok | 358.9 | 360.8 | 177.4 | 180.1 | 0% | 2.2 GiB (9%) | 526 MiB |  |
| 128 | 1 | ok | 357.3 | 359.3 | 356.2 | 362.4 | 0% | 3.1 GiB (13%) | 774 MiB |  |
| 256 | 1 | ok | 354.3 | 355.1 | 721.0 | 728.1 | 0% | 5.0 GiB (21%) | 1.3 GiB |  |
| 512 | 1 | ok | 352.7 | 353.0 | 1450.3 | 1460.4 | 0% | 8.7 GiB (36%) | 2.3 GiB |  |
| 1024 | 1 | ok | 351.0 | 351.1 | 2916.5 | 2917.6 | 0% | 16.1 GiB (68%) | 4.4 GiB |  |
| 1 | 2 | ok | 86.9 | 91.0 | 11.0 | 12.5 | 1% | 1.2 GiB (5%) | 182 MiB |  |
| 2 | 2 | ok | 143.0 | 147.1 | 13.6 | 14.9 | 1% | 1.3 GiB (5%) | 194 MiB |  |
| 4 | 2 | ok | 210.9 | 215.9 | 18.5 | 20.3 | 1% | 1.3 GiB (5%) | 218 MiB |  |
| 8 | 2 | ok | 296.9 | 303.7 | 26.3 | 28.4 | 1% | 1.3 GiB (6%) | 268 MiB |  |
| 16 | 2 | ok | 358.0 | 363.2 | 44.0 | 45.1 | 0% | 1.4 GiB (6%) | 325 MiB |  |
| 32 | 2 | ok | 357.7 | 359.4 | 89.0 | 89.3 | 0% | 1.7 GiB (7%) | 568 MiB |  |
| 64 | 2 | ok | 358.7 | 359.5 | 178.0 | 178.8 | 0% | 2.2 GiB (9%) | 674 MiB |  |
| 128 | 2 | ok | 356.5 | 358.1 | 357.5 | 361.5 | 0% | 3.1 GiB (13%) | 1.0 GiB |  |
| 256 | 2 | ok | 353.1 | 354.7 | 721.6 | 737.8 | 0% | 5.0 GiB (21%) | 2.0 GiB |  |
| 512 | 2 | ok | 352.8 | 352.9 | 1450.8 | 1453.7 | 0% | 8.7 GiB (36%) | 3.7 GiB |  |
| 1024 | 2 | ok | 350.9 | 351.0 | 2917.8 | 2918.8 | 0% | 16.1 GiB (68%) | 7.0 GiB |  |
| 1 | 4 | ok | 90.1 | 92.9 | 10.8 | 11.4 | 1% | 1.2 GiB (5%) | 236 MiB |  |
| 2 | 4 | ok | 150.6 | 153.3 | 13.0 | 13.9 | 1% | 1.3 GiB (5%) | 255 MiB |  |
| 4 | 4 | ok | 226.0 | 228.2 | 17.5 | 18.3 | 1% | 1.3 GiB (5%) | 299 MiB |  |
| 8 | 4 | ok | 306.5 | 311.8 | 25.7 | 26.7 | 0% | 1.3 GiB (6%) | 395 MiB |  |
| 16 | 4 | ok | 358.2 | 362.2 | 44.2 | 44.8 | 0% | 1.4 GiB (6%) | 565 MiB |  |
| 32 | 4 | ok | 358.5 | 360.4 | 88.8 | 89.3 | 0% | 1.7 GiB (7%) | 929 MiB |  |
| 64 | 4 | ok | 357.4 | 359.8 | 177.9 | 183.1 | 0% | 2.2 GiB (9%) | 1.1 GiB |  |
| 128 | 4 | ok | 357.2 | 358.6 | 357.0 | 362.9 | 0% | 3.1 GiB (13%) | 1.8 GiB |  |
| 256 | 4 | ok | 354.8 | 354.9 | 721.3 | 722.7 | 0% | 5.0 GiB (21%) | 3.4 GiB |  |
| 512 | 4 | ok | 352.9 | 353.0 | 1450.3 | 1451.5 | 0% | 8.7 GiB (36%) | 6.2 GiB |  |
| 1024 | 4 | ok | 350.9 | 351.0 | 2917.8 | 2919.5 | 0% | 16.1 GiB (68%) | 12.2 GiB |  |

**Observations**

- **GPU-bound at every worker count.** Data wait is under 1% everywhere but one trial (8.7% at batch 32 with 1 worker), and from batch 16 up throughput sits at 351–360 img/s whether 1, 2 or 4 workers feed it.
- **Batch 16 is the pick and the fastest:** 359.5 img/s at a 44.0 ms step p50, 4.9× batch 1. Past 16 it only adds latency: 2.9 s per step at 1024, for 2.4% less throughput.
- **About 2.8 ms of device time per image**, 10× CLIP ViT-B/32: 3.5× the parameters (304.0M vs. 87.8M) and 257 tokens per image instead of 50.
- **One worker is enough.** Extra workers only add host RAM: 4.4 GiB with 1 worker at batch 1024, 12.2 GiB with 4.
- **The heaviest embedding preset on memory:** 16.1 GiB (68% of the budget) at batch 1024, still without running out.

**Notes from batch-bench**

- No out-of-memory up to batch 1024; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.

**Reproduce**

```bash
uv run batch-bench run -m clip-vit-l14 --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 09:12 UTC | 1–1024 | 16 (359.5 img/s) | 16 (359.5 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-091210-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-091210-rocm0.csv) |

</details>

## siglip2-base

[`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224) · SigLIP 2 ViT-B/16 image embeddings (vision tower only), 224x224 · 92.9M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m siglip2-base` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 128, 4 workers.** 1,332.4 img/s, step p50 94.6 ms, peak memory 1.4 GiB (6% of the 23.9 GiB budget). Fastest: batch 1024 at 1,365.4 img/s. Largest batch that fit: 1024 (no out-of-memory).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 09:07 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 145.0 | 149.7 | 6.7 | 6.9 | 1% | 482 MiB (2%) | 458 MiB |  |
| 2 | 1 | ok | 266.3 | 278.5 | 7.2 | 7.8 | 1% | 502 MiB (2%) | 171 MiB |  |
| 4 | 1 | ok | 478.6 | 500.3 | 8.0 | 8.7 | 1% | 518 MiB (2%) | 184 MiB |  |
| 8 | 1 | ok | 491.8 | 637.9 | 12.5 | 12.7 | 22% | 538 MiB (2%) | 212 MiB |  |
| 16 | 1 | ok | 457.4 | 776.1 | 20.6 | 21.1 | 40% | 598 MiB (2%) | 268 MiB |  |
| 32 | 1 | ok | 304.4 | 913.8 | 35.0 | 35.5 | 66% | 674 MiB (3%) | 379 MiB |  |
| 64 | 1 | ok | 415.6 | 949.8 | 67.4 | 67.9 | 56% | 952 MiB (4%) | 513 MiB |  |
| 128 | 1 | ok | 424.0 | 973.1 | 131.5 | 132.7 | 56% | 1.4 GiB (6%) | 794 MiB |  |
| 256 | 1 | ok | 511.6 | 983.1 | 260.4 | 261.4 | 48% | 2.3 GiB (9%) | 1.3 GiB |  |
| 512 | 1 | ok | 530.7 | 1,031.6 | 496.3 | 498.7 | 49% | 4.1 GiB (17%) | 2.4 GiB |  |
| 1024 | 1 | ok | 462.3 | 1,180.0 | 867.8 | 873.2 | 61% | 7.7 GiB (32%) | 4.5 GiB |  |
| 1 | 2 | ok | 150.5 | 158.6 | 6.3 | 7.0 | 1% | 482 MiB (2%) | 189 MiB |  |
| 2 | 2 | ok | 257.3 | 270.0 | 7.4 | 8.7 | 1% | 502 MiB (2%) | 200 MiB |  |
| 4 | 2 | ok | 422.1 | 444.9 | 9.0 | 9.6 | 2% | 518 MiB (2%) | 226 MiB |  |
| 8 | 2 | ok | 711.5 | 734.2 | 10.9 | 11.8 | 1% | 538 MiB (2%) | 275 MiB |  |
| 16 | 2 | ok | 795.2 | 888.5 | 18.0 | 18.9 | 10% | 598 MiB (2%) | 383 MiB |  |
| 32 | 2 | ok | 612.0 | 912.8 | 35.1 | 35.6 | 32% | 674 MiB (3%) | 508 MiB |  |
| 64 | 2 | ok | 908.9 | 1,046.4 | 61.2 | 68.2 | 11% | 952 MiB (4%) | 696 MiB |  |
| 128 | 2 | ok | 867.5 | 1,007.4 | 127.1 | 133.8 | 16% | 1.4 GiB (6%) | 1.0 GiB |  |
| 256 | 2 | ok | 903.2 | 1,052.0 | 243.3 | 260.8 | 16% | 2.3 GiB (9%) | 1.7 GiB |  |
| 512 | 2 | ok | 923.0 | 1,167.4 | 438.6 | 500.1 | 21% | 4.1 GiB (17%) | 3.1 GiB |  |
| 1024 | 2 | ok | 939.3 | 1,272.4 | 804.8 | 873.8 | 26% | 7.7 GiB (32%) | 5.9 GiB |  |
| 1 | 4 | ok | 156.1 | 164.9 | 6.1 | 6.8 | 1% | 482 MiB (2%) | 243 MiB |  |
| 2 | 4 | ok | 282.1 | 290.4 | 6.9 | 7.4 | 1% | 502 MiB (2%) | 260 MiB |  |
| 4 | 4 | ok | 435.5 | 456.4 | 8.8 | 9.5 | 2% | 518 MiB (2%) | 307 MiB |  |
| 8 | 4 | ok | 711.2 | 732.1 | 10.9 | 11.8 | 1% | 538 MiB (2%) | 404 MiB |  |
| 16 | 4 | ok | 936.4 | 955.7 | 16.7 | 18.6 | 1% | 598 MiB (2%) | 500 MiB |  |
| 32 | 4 | ok | 1,159.2 | 1,274.4 | 25.1 | 34.9 | 2% | 674 MiB (3%) | 974 MiB |  |
| 64 | 4 | ok | 1,288.6 | 1,350.1 | 47.4 | 53.1 | 1% | 952 MiB (4%) | 1.2 GiB |  |
| 128 | 4 | ok | 1,332.4 | 1,353.3 | 94.6 | 98.7 | 0% | 1.4 GiB (6%) | 1.7 GiB | **recommended** |
| 256 | 4 | ok | 1,347.0 | 1,363.2 | 187.8 | 194.5 | 0% | 2.3 GiB (9%) | 2.9 GiB |  |
| 512 | 4 | ok | 1,187.7 | 1,366.4 | 374.7 | 500.1 | 9% | 4.1 GiB (17%) | 5.2 GiB |  |
| 1024 | 4 | ok | 1,365.4 | 1,368.4 | 748.3 | 762.5 | 0% | 7.7 GiB (32%) | 10.2 GiB | fastest |

**Observations**

- **GPU-bound with 4 workers from batch 16 up** (data wait ≤1.6%, except 9.1% at batch 512). The pick, batch 128, gets 1,332.4 img/s at a 94.6 ms step p50, 2.4% below the fastest result, batch 1024 at 1,365.4.
- **About 0.73 ms of device time per image**, between CLIP ViT-B/32 (0.28 ms, 50 tokens) and DINOv2-base (0.9 ms, 257 tokens): patch size 16 at 224 px gives 196 tokens.
- **One or two workers leave it input-bound:** 1 worker gets 304–531 img/s from batch 8 up (22–66% wait), 2 workers 612–939 img/s.
- **Batch 32 dips with 1 and 2 workers** (304.4 and 612.0 img/s, against 457.4 and 795.2 at batch 16), an input-pipeline dip like the ones CLIP ViT-B/32 and DINOv2-small show at 16.
- **Memory:** 7.7 GiB (32% of the budget) at batch 1024.

**Notes from batch-bench**

- No out-of-memory up to batch 1024; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.
- Throughput was still highest at the largest batch tested.

**Reproduce**

```bash
uv run batch-bench run -m siglip2-base --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 09:07 UTC | 1–1024 | 128 (1,332.4 img/s) | 1024 (1,365.4 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-090732-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-090732-rocm0.csv) |

</details>

## dinov2-small

[`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small) · DINOv2 ViT-S/14 self-supervised image features · 22.1M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m dinov2-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 128, 4 workers.** 1,274.2 img/s, step p50 71.1 ms, peak memory 874 MiB (4% of the 23.9 GiB budget). Fastest: batch 128 at 1,274.2 img/s. Largest batch that fit: 1024 (no out-of-memory).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 08:58 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 153.8 | 159.4 | 6.3 | 6.5 | 1% | 194 MiB (1%) | 453 MiB |  |
| 2 | 1 | ok | 319.0 | 327.9 | 6.1 | 6.2 | 1% | 194 MiB (1%) | 168 MiB |  |
| 4 | 1 | ok | 483.4 | 634.7 | 6.3 | 6.7 | 20% | 194 MiB (1%) | 179 MiB |  |
| 8 | 1 | ok | 456.6 | 1,132.6 | 7.1 | 7.7 | 58% | 210 MiB (1%) | 207 MiB |  |
| 16 | 1 | ok | 443.7 | 1,500.8 | 10.7 | 10.9 | 70% | 258 MiB (1%) | 264 MiB |  |
| 32 | 1 | ok | 380.7 | 1,770.1 | 18.1 | 18.5 | 78% | 342 MiB (1%) | 378 MiB |  |
| 64 | 1 | ok | 362.0 | 1,917.0 | 33.4 | 34.4 | 81% | 518 MiB (2%) | 528 MiB |  |
| 128 | 1 | ok | 451.4 | 1,811.8 | 70.6 | 71.3 | 75% | 874 MiB (4%) | 794 MiB |  |
| 256 | 1 | ok | 407.7 | 1,831.9 | 139.7 | 141.2 | 78% | 1.5 GiB (6%) | 1.3 GiB |  |
| 512 | 1 | ok | 491.1 | 1,835.3 | 279.0 | 290.6 | 73% | 2.8 GiB (12%) | 2.4 GiB |  |
| 1024 | 1 | ok | 490.1 | 1,948.8 | 525.5 | 527.7 | 75% | 5.4 GiB (23%) | 4.5 GiB |  |
| 1 | 2 | ok | 164.1 | 169.9 | 5.9 | 6.2 | 1% | 194 MiB (1%) | 182 MiB |  |
| 2 | 2 | ok | 293.3 | 321.5 | 6.2 | 8.3 | 2% | 194 MiB (1%) | 197 MiB |  |
| 4 | 2 | ok | 530.9 | 554.4 | 7.2 | 7.7 | 2% | 194 MiB (1%) | 220 MiB |  |
| 8 | 2 | ok | 856.4 | 1,071.4 | 7.5 | 9.7 | 14% | 210 MiB (1%) | 271 MiB |  |
| 16 | 2 | ok | 604.4 | 1,497.9 | 10.7 | 11.7 | 58% | 258 MiB (1%) | 372 MiB |  |
| 32 | 2 | ok | 813.8 | 1,758.6 | 18.2 | 18.4 | 53% | 342 MiB (1%) | 546 MiB |  |
| 64 | 2 | ok | 753.5 | 1,905.3 | 33.6 | 35.3 | 60% | 518 MiB (2%) | 679 MiB |  |
| 128 | 2 | ok | 810.1 | 1,813.6 | 70.6 | 71.2 | 55% | 874 MiB (4%) | 1.0 GiB |  |
| 256 | 2 | ok | 751.0 | 1,830.5 | 139.9 | 141.2 | 59% | 1.5 GiB (6%) | 1.7 GiB |  |
| 512 | 2 | ok | 784.1 | 1,911.6 | 267.8 | 281.5 | 59% | 2.8 GiB (12%) | 2.6 GiB |  |
| 1024 | 2 | ok | 801.6 | 2,185.6 | 468.5 | 527.7 | 63% | 5.4 GiB (23%) | 5.8 GiB |  |
| 1 | 4 | ok | 158.1 | 163.8 | 6.1 | 6.4 | 1% | 194 MiB (1%) | 232 MiB |  |
| 2 | 4 | ok | 318.8 | 334.6 | 6.0 | 6.5 | 1% | 194 MiB (1%) | 257 MiB |  |
| 4 | 4 | ok | 577.3 | 585.4 | 6.8 | 7.5 | 1% | 194 MiB (1%) | 304 MiB |  |
| 8 | 4 | ok | 1,020.2 | 1,018.6 | 7.9 | 8.5 | 2% | 210 MiB (1%) | 397 MiB |  |
| 16 | 4 | ok | 883.9 | 1,508.0 | 10.6 | 13.5 | 36% | 258 MiB (1%) | 599 MiB |  |
| 32 | 4 | ok | 926.8 | 1,759.3 | 18.2 | 19.7 | 45% | 342 MiB (1%) | 896 MiB |  |
| 64 | 4 | ok | 1,209.5 | 1,899.1 | 33.7 | 35.3 | 35% | 518 MiB (2%) | 1.0 GiB |  |
| 128 | 4 | ok | 1,274.2 | 1,801.2 | 71.1 | 84.2 | 27% | 874 MiB (4%) | 1.8 GiB | **recommended**, fastest |
| 256 | 4 | ok | 1,189.2 | 1,848.8 | 138.5 | 145.0 | 36% | 1.5 GiB (6%) | 3.0 GiB |  |
| 512 | 4 | ok | 1,184.0 | 2,175.5 | 235.4 | 281.4 | 45% | 2.8 GiB (12%) | 5.0 GiB |  |
| 1024 | 4 | ok | 1,187.0 | 2,497.9 | 409.9 | 530.4 | 49% | 5.4 GiB (23%) | 10.1 GiB |  |

**Observations**

- **Input-bound, like CLIP ViT-B/32.** The pick, batch 128 with 4 workers, gets 1,274.2 img/s and waited on the DataLoader 26.6% of the time. With 1 worker the wait is 58–81% from batch 8 up, at 362–491 img/s.
- **Batch 128 is a clear peak with 4 workers:** 5.3% above batch 64 (1,209.5 img/s) and 7–8% above 256–1024 (1,184.0–1,189.2), at a 71.1 ms step p50 and 0.9 GiB.
- **The device saturates early.** Dev img/s stays between 1,759 and 2,498 from batch 32 up. DINOv2-small has a quarter of CLIP ViT-B/32's parameters (22.1M vs. 87.8M) but about half its device rate, because patch size 14 gives 257 tokens per image against CLIP's 50.
- **Batch 16 dips with 2 and 4 workers** (604.4 vs. 856.4 and 883.9 vs. 1,020.2 img/s at batch 8), as it does for CLIP ViT-B/32.
- **Memory isn't the limit:** 5.4 GiB (23% of the budget) at batch 1024.

**Notes from batch-bench**

- Input-bound: the device waited on the DataLoader 27% of the time. The device alone could do 1,801 img/s versus 1,274 img/s end-to-end. Add workers (`--num-workers`), speed up decoding/preprocessing, or move preprocessing to the GPU before raising the batch size.
- No out-of-memory up to batch 1024; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.

**Reproduce**

```bash
uv run batch-bench run -m dinov2-small --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 08:58 UTC | 1–1024 | 128 (1,274.2 img/s) | 128 (1,274.2 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-085810-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-085810-rocm0.csv) |

</details>

## dinov2-base

[`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base) · DINOv2 ViT-B/14 self-supervised image features · 86.6M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m dinov2-base` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 32, 4 workers.** 1,106.8 img/s, step p50 27.6 ms, peak memory 790 MiB (3% of the 23.9 GiB budget). Fastest: batch 1024 at 1,120.2 img/s. Largest batch that fit: 1024 (no out-of-memory).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 09:02 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 145.1 | 157.3 | 6.4 | 7.4 | 2% | 462 MiB (2%) | 437 MiB |  |
| 2 | 1 | ok | 306.8 | 313.9 | 6.4 | 6.5 | 1% | 462 MiB (2%) | 164 MiB |  |
| 4 | 1 | ok | 443.3 | 465.7 | 8.6 | 9.0 | 2% | 480 MiB (2%) | 179 MiB |  |
| 8 | 1 | ok | 450.3 | 630.5 | 12.7 | 13.1 | 27% | 522 MiB (2%) | 208 MiB |  |
| 16 | 1 | ok | 486.1 | 742.7 | 21.5 | 21.9 | 34% | 592 MiB (2%) | 263 MiB |  |
| 32 | 1 | ok | 458.7 | 819.9 | 39.0 | 39.5 | 44% | 790 MiB (3%) | 379 MiB |  |
| 64 | 1 | ok | 417.2 | 802.1 | 79.8 | 81.3 | 48% | 1.1 GiB (5%) | 527 MiB |  |
| 128 | 1 | ok | 443.2 | 817.6 | 156.6 | 158.0 | 46% | 1.7 GiB (7%) | 788 MiB |  |
| 256 | 1 | ok | 425.5 | 838.7 | 305.2 | 310.9 | 49% | 2.9 GiB (12%) | 1.3 GiB |  |
| 512 | 1 | ok | 465.8 | 889.0 | 575.9 | 582.8 | 47% | 5.4 GiB (23%) | 2.4 GiB |  |
| 1024 | 1 | ok | 476.3 | 996.1 | 1028.0 | 1030.4 | 52% | 10.3 GiB (43%) | 4.5 GiB |  |
| 1 | 2 | ok | 165.9 | 171.5 | 5.8 | 6.0 | 1% | 462 MiB (2%) | 183 MiB |  |
| 2 | 2 | ok | 310.8 | 323.9 | 6.2 | 6.5 | 1% | 462 MiB (2%) | 197 MiB |  |
| 4 | 2 | ok | 432.4 | 446.1 | 9.0 | 9.3 | 2% | 480 MiB (2%) | 220 MiB |  |
| 8 | 2 | ok | 689.1 | 716.5 | 11.2 | 12.2 | 1% | 522 MiB (2%) | 271 MiB |  |
| 16 | 2 | ok | 595.4 | 746.2 | 21.4 | 22.4 | 18% | 592 MiB (2%) | 364 MiB |  |
| 32 | 2 | ok | 744.7 | 840.8 | 38.1 | 39.9 | 13% | 790 MiB (3%) | 583 MiB |  |
| 64 | 2 | ok | 675.8 | 802.9 | 79.7 | 80.7 | 16% | 1.1 GiB (5%) | 645 MiB |  |
| 128 | 2 | ok | 747.3 | 890.3 | 143.8 | 156.9 | 17% | 1.7 GiB (7%) | 1.0 GiB |  |
| 256 | 2 | ok | 874.8 | 1,072.5 | 238.7 | 295.9 | 13% | 2.9 GiB (12%) | 1.7 GiB |  |
| 512 | 2 | ok | 891.0 | 1,037.9 | 493.3 | 577.8 | 12% | 5.4 GiB (23%) | 3.1 GiB |  |
| 1024 | 2 | ok | 875.0 | 1,057.2 | 968.6 | 1032.0 | 17% | 10.3 GiB (43%) | 5.8 GiB |  |
| 1 | 4 | ok | 166.8 | 176.7 | 5.7 | 6.4 | 1% | 462 MiB (2%) | 235 MiB |  |
| 2 | 4 | ok | 315.2 | 327.7 | 6.1 | 6.5 | 1% | 462 MiB (2%) | 257 MiB |  |
| 4 | 4 | ok | 448.7 | 455.0 | 8.8 | 9.5 | 1% | 480 MiB (2%) | 303 MiB |  |
| 8 | 4 | ok | 720.8 | 737.2 | 10.9 | 11.4 | 1% | 522 MiB (2%) | 397 MiB |  |
| 16 | 4 | ok | 865.7 | 896.9 | 17.8 | 21.2 | 1% | 592 MiB (2%) | 539 MiB |  |
| 32 | 4 | ok | 1,106.8 | 1,157.7 | 27.6 | 32.9 | 1% | 790 MiB (3%) | 829 MiB | **recommended** |
| 64 | 4 | ok | 1,040.0 | 1,088.2 | 58.8 | 68.1 | 0% | 1.1 GiB (5%) | 1.0 GiB |  |
| 128 | 4 | ok | 1,090.7 | 1,100.5 | 116.3 | 119.4 | 0% | 1.7 GiB (7%) | 1.8 GiB |  |
| 256 | 4 | ok | 1,107.3 | 1,115.3 | 229.5 | 235.2 | 0% | 2.9 GiB (12%) | 2.9 GiB |  |
| 512 | 4 | ok | 1,113.8 | 1,116.9 | 458.4 | 463.7 | 0% | 5.4 GiB (23%) | 5.5 GiB |  |
| 1024 | 4 | ok | 1,120.2 | 1,121.6 | 913.0 | 917.7 | 0% | 10.3 GiB (43%) | 9.7 GiB | fastest |

**Observations**

- **GPU-bound with 4 workers.** Data wait is ≤1.4% at every batch size, and throughput is flat from batch 32 (1,106.8 img/s) to 1024 (1,120.2), apart from a dip at 64 (1,040.0). So the pick is 32, at a 27.6 ms step p50 and 0.8 GiB.
- **Fewer workers can't keep up.** 1 worker gets 417–486 img/s from batch 8 up, waiting 27–52% of the time; 2 workers get 595–891 img/s from batch 16 up, waiting 12–18%.
- **Same size as CLIP ViT-B/32, a third of its device rate:** about 0.9 ms per image (1,088–1,158 Dev img/s with 4 workers from batch 32) against 0.28 ms, since patch size 14 gives 257 tokens per image against CLIP's 50.
- **Memory:** 10.3 GiB (43% of the budget) at batch 1024, and nothing ran out.

**Notes from batch-bench**

- No out-of-memory up to batch 1024; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.
- Throughput was still highest at the largest batch tested.

**Reproduce**

```bash
uv run batch-bench run -m dinov2-base --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 09:02 UTC | 1–1024 | 32 (1,106.8 img/s) | 1024 (1,120.2 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-090242-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-090242-rocm0.csv) |

</details>
