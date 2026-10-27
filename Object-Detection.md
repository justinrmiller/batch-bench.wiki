Detectors return boxes and class scores. The DETR and YOLOS presets keep each image's aspect ratio and pad the batch; the RT-DETR, RT-DETRv2 and D-FINE presets resize every image to 640×640.

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [detr-resnet-50](#detr-resnet-50) | — | **8** · 61 img/s |
| [rtdetr-v2-r18](#rtdetr-v2-r18) | — | **16** · 192 img/s |
| [rtdetr-r50](#rtdetr-r50) | — | **8** · 92 img/s |
| [dfine-small](#dfine-small) | — | **32** · 215 img/s |
| [yolos-small](#yolos-small) | — | **2** · 84 img/s |

## detr-resnet-50

[`facebook/detr-resnet-50`](https://huggingface.co/facebook/detr-resnet-50) · DETR, ResNet-50 backbone, COCO; 800px shortest edge · 41.5M parameters · default preset for `-t object-detection`

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m detr-resnet-50` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 8, 4 workers.** 60.7 img/s, step p50 130.2 ms, peak memory 2.3 GiB (10% of the 23.9 GiB budget). Fastest: batch 80 at 63.7 img/s. Largest batch that fit: 80 (first out-of-memory at 88).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 11:12 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 36.5 | 36.9 | 27.1 | 27.5 | 1% | 604 MiB (2%) | 662 MiB |  |
| 2 | 1 | ok | 44.4 | 52.5 | 38.1 | 44.9 | 11% | 826 MiB (3%) | 461 MiB |  |
| 4 | 1 | ok | 35.8 | 49.1 | 81.4 | 83.3 | 27% | 1.3 GiB (5%) | 653 MiB |  |
| 8 | 1 | ok | 32.9 | 51.2 | 156.4 | 157.1 | 36% | 2.5 GiB (10%) | 1.0 GiB |  |
| 16 | 1 | ok | 33.1 | 62.1 | 257.7 | 258.4 | 47% | 4.7 GiB (20%) | 1.9 GiB |  |
| 32 | 1 | ok | 33.7 | 63.2 | 506.5 | 506.8 | 47% | 9.4 GiB (39%) | 3.6 GiB |  |
| 64 | 1 | ok | 35.6 | 63.7 | 1004.0 | 1004.7 | 44% | 18.2 GiB (76%) | 7.2 GiB |  |
| 80 | 1 | ok | 34.2 | 63.8 | 1254.2 | 1255.3 | 46% | 22.4 GiB (94%) | 9.3 GiB |  |
| 88 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 24.6 GiB of device memory (scaled from batch 80), more than the 23.9 GiB budget |
| 96 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 27.2 GiB of device memory (scaled from batch 64), more than the 23.9 GiB budget |
| 128 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 36.1 GiB of device memory (scaled from batch 64), more than the 23.9 GiB budget |
| 1 | 2 | ok | 43.5 | 44.5 | 22.5 | 23.7 | 1% | 642 MiB (3%) | 443 MiB |  |
| 2 | 2 | ok | 50.7 | 52.6 | 38.0 | 44.2 | 0% | 838 MiB (3%) | 639 MiB |  |
| 4 | 2 | ok | 58.3 | 58.7 | 68.1 | 69.1 | 0% | 1.1 GiB (5%) | 972 MiB |  |
| 8 | 2 | ok | 56.5 | 60.6 | 132.1 | 161.1 | 0% | 2.3 GiB (10%) | 1.3 GiB |  |
| 16 | 2 | ok | 57.2 | 61.9 | 258.4 | 274.8 | 6% | 5.2 GiB (22%) | 2.2 GiB |  |
| 32 | 2 | ok | 56.7 | 63.0 | 507.9 | 514.7 | 10% | 10.0 GiB (42%) | 4.2 GiB |  |
| 64 | 2 | ok | 57.7 | 58.1 | 1102.5 | 1192.1 | 1% | 19.6 GiB (82%) | 8.8 GiB |  |
| 80 | 2 | ok | 58.5 | 63.6 | 1258.1 | 1315.5 | 7% | 20.5 GiB (86%) | 11.1 GiB |  |
| 88 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 24.6 GiB of device memory (scaled from batch 80), more than the 23.9 GiB budget |
| 96 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 26.8 GiB of device memory (scaled from batch 80), more than the 23.9 GiB budget |
| 128 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 35.7 GiB of device memory (scaled from batch 80), more than the 23.9 GiB budget |
| 1 | 4 | ok | 44.2 | 44.8 | 22.3 | 23.3 | 1% | 628 MiB (3%) | 653 MiB |  |
| 2 | 4 | ok | 50.9 | 53.0 | 37.7 | 47.4 | 0% | 838 MiB (3%) | 855 MiB |  |
| 4 | 4 | ok | 55.3 | 53.8 | 74.3 | 79.7 | 0% | 1.1 GiB (5%) | 1.3 GiB |  |
| 8 | 4 | ok | 60.7 | 61.4 | 130.2 | 137.0 | 0% | 2.3 GiB (10%) | 2.2 GiB | **recommended** |
| 16 | 4 | ok | 61.9 | 62.5 | 256.1 | 270.2 | 0% | 5.2 GiB (22%) | 4.2 GiB |  |
| 32 | 4 | ok | 61.6 | 63.3 | 505.6 | 595.9 | 0% | 10.0 GiB (42%) | 8.4 GiB |  |
| 64 | 4 | ok | 60.9 | 63.7 | 1004.9 | 1189.2 | 0% | 19.6 GiB (82%) | 15.8 GiB |  |
| 80 | 4 | ok | 63.7 | 63.7 | 1255.3 | 1260.8 | 0% | 20.5 GiB (86%) | 24.1 GiB | fastest |
| 88 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 24.6 GiB of device memory (scaled from batch 80), more than the 23.9 GiB budget |
| 96 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 26.8 GiB of device memory (scaled from batch 80), more than the 23.9 GiB budget |
| 128 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 35.7 GiB of device memory (scaled from batch 80), more than the 23.9 GiB budget |

**Observations**

- **One worker can't keep up.** It peaks at batch 2 (44.4 img/s), then gets 33–36 img/s from batch 4 up while the device waits 27–47% of the time. DETR's preprocessing upsizes each 640×480 image to 800×1066, so every batch is expensive to build.
- **With 4 workers it's GPU-bound** (data wait ≤0.5%) at 55.3–63.7 img/s. The pick is batch 8: 60.7 img/s at a 130.2 ms step p50 and 2.3 GiB, 4.7% below the fastest result, batch 80 at 63.7 img/s.
- **About 16 ms of device time per image** from batch 8 up (61–64 Dev img/s).
- **Memory sets the ceiling at batch 80:** 20.5–22.4 GiB (86–94% of the budget). Batch 88 was projected to need 24.6 GiB and skipped.
- **Host RAM is the bigger cost at large batches:** 24.1 GiB at batch 80 with 4 workers. Each image becomes about 17 MB on the way to the GPU, an 800×1066 float image plus an int64 padding mask.

**Reproduce**

```bash
uv run batch-bench run -m detr-resnet-50 --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 11:12 UTC | 1–128 | 8 (60.7 img/s) | 80 (63.7 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-111230-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-111230-rocm0.csv) |

</details>

## rtdetr-v2-r18

[`PekingU/rtdetr_v2_r18vd`](https://huggingface.co/PekingU/rtdetr_v2_r18vd) · RT-DETRv2 real-time detector, ResNet-18, 640x640 · 20.2M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m rtdetr-v2-r18` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 16, 4 workers.** 191.9 img/s, step p50 81.2 ms, peak memory 2.0 GiB (8% of the 23.9 GiB budget). Fastest: batch 128 at 194.8 img/s. Largest batch that fit: 144 (first out-of-memory at 160).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 11:28 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 56.1 | 56.8 | 17.6 | 18.0 | 1% | 298 MiB (1%) | 763 MiB |  |
| 2 | 1 | ok | 100.4 | 100.0 | 20.0 | 20.4 | 1% | 486 MiB (2%) | 347 MiB |  |
| 4 | 1 | ok | 125.2 | 157.9 | 25.3 | 29.1 | 18% | 824 MiB (3%) | 452 MiB |  |
| 8 | 1 | ok | 107.8 | 134.4 | 59.5 | 59.8 | 20% | 1.4 GiB (6%) | 551 MiB |  |
| 16 | 1 | ok | 116.9 | 140.8 | 113.6 | 126.9 | 16% | 2.6 GiB (11%) | 898 MiB |  |
| 32 | 1 | ok | 92.9 | 143.7 | 222.7 | 223.4 | 35% | 5.0 GiB (21%) | 1.5 GiB |  |
| 64 | 1 | ok | 121.7 | 146.6 | 436.6 | 437.6 | 17% | 9.9 GiB (42%) | 2.6 GiB |  |
| 128 | 1 | ok | 123.7 | 162.6 | 787.4 | 790.0 | 24% | 19.7 GiB (82%) | 4.8 GiB |  |
| 144 | 1 | ok | 117.7 | 166.4 | 865.4 | 867.0 | 29% | 22.1 GiB (93%) | 5.0 GiB |  |
| 160 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 24.6 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 192 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 29.5 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 256 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 39.3 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 1 | 2 | ok | 57.1 | 56.7 | 17.6 | 18.2 | 1% | 272 MiB (1%) | 352 MiB |  |
| 2 | 2 | ok | 98.2 | 97.2 | 20.6 | 23.1 | 1% | 430 MiB (2%) | 439 MiB |  |
| 4 | 2 | ok | 136.8 | 134.3 | 29.8 | 30.6 | 1% | 654 MiB (3%) | 533 MiB |  |
| 8 | 2 | ok | 176.8 | 180.1 | 44.4 | 48.8 | 0% | 1.1 GiB (5%) | 768 MiB |  |
| 16 | 2 | ok | 180.6 | 177.0 | 90.4 | 95.2 | 0% | 2.0 GiB (8%) | 1.3 GiB |  |
| 32 | 2 | ok | 190.1 | 197.3 | 162.2 | 185.9 | 0% | 3.8 GiB (16%) | 2.1 GiB |  |
| 64 | 2 | ok | 191.5 | 197.0 | 324.9 | 359.3 | 0% | 7.3 GiB (31%) | 3.1 GiB |  |
| 128 | 2 | ok | 194.8 | 195.4 | 654.9 | 666.8 | 0% | 14.5 GiB (61%) | 5.7 GiB | fastest |
| 144 | 2 | ok | 188.8 | 191.5 | 752.1 | 804.8 | 0% | 16.3 GiB (68%) | 6.2 GiB |  |
| 160 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 24.6 GiB of device memory (scaled from batch 144), more than the 23.9 GiB budget |
| 192 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 29.5 GiB of device memory (scaled from batch 144), more than the 23.9 GiB budget |
| 256 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 39.3 GiB of device memory (scaled from batch 144), more than the 23.9 GiB budget |
| 1 | 4 | ok | 58.8 | 59.7 | 16.8 | 17.9 | 1% | 272 MiB (1%) | 457 MiB |  |
| 2 | 4 | ok | 107.7 | 107.4 | 18.6 | 20.5 | 1% | 430 MiB (2%) | 608 MiB |  |
| 4 | 4 | ok | 161.9 | 162.3 | 24.6 | 27.2 | 1% | 654 MiB (3%) | 726 MiB |  |
| 8 | 4 | ok | 180.1 | 190.2 | 42.1 | 49.6 | 0% | 1.1 GiB (5%) | 1.1 GiB |  |
| 16 | 4 | ok | 191.9 | 197.1 | 81.2 | 94.2 | 0% | 2.0 GiB (8%) | 1.8 GiB | **recommended** |
| 32 | 4 | ok | 191.8 | 198.5 | 161.2 | 183.6 | 0% | 3.8 GiB (16%) | 3.3 GiB |  |
| 64 | 4 | ok | 192.2 | 197.3 | 324.3 | 377.5 | 0% | 7.3 GiB (31%) | 5.6 GiB |  |
| 128 | 4 | ok | 194.5 | 195.7 | 653.9 | 676.0 | 0% | 14.5 GiB (61%) | 10.3 GiB |  |
| 144 | 4 | ok | 194.7 | 195.5 | 736.6 | 751.5 | 0% | 16.3 GiB (68%) | 10.6 GiB |  |
| 160 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 24.6 GiB of device memory (scaled from batch 144), more than the 23.9 GiB budget |
| 192 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 29.5 GiB of device memory (scaled from batch 144), more than the 23.9 GiB budget |
| 256 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 39.3 GiB of device memory (scaled from batch 144), more than the 23.9 GiB budget |

**Observations**

- **GPU-bound with 2 or 4 workers from batch 8 up:** 176.8–194.8 img/s with data wait ≤0.4%. Device time settles at about 5.1 ms per image.
- **The pick is batch 16 with 4 workers:** 191.9 img/s at an 81.2 ms step p50 and 2.0 GiB, 1.5% below the fastest result (batch 128 with 2 workers, 194.8 img/s at 654.9 ms).
- **One worker can't keep up past batch 2:** 93–125 img/s from batch 4 up, waiting 16–35% of the time.
- **3× DETR's throughput** at half its parameters (20.2M vs. 41.5M), on fixed 640×640 inputs.
- **The ceiling is conservative.** The 1-worker pass, which ran each batch size first, used more memory than the later ones (19.7 vs. 14.5 GiB at batch 128), and its 22.1 GiB at batch 144 projected batch 160 to 24.6 GiB, so 160 was skipped for every worker count. With 2 or 4 workers it would likely fit (16.3 GiB at 144).

**Reproduce**

```bash
uv run batch-bench run -m rtdetr-v2-r18 --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 11:28 UTC | 1–256 | 16 (191.9 img/s) | 128 (194.8 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-112827-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-112827-rocm0.csv) |

</details>

## rtdetr-r50

[`PekingU/rtdetr_r50vd`](https://huggingface.co/PekingU/rtdetr_r50vd) · RT-DETR real-time detector, ResNet-50, 640x640 · 42.9M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m rtdetr-r50` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 8, 1 worker.** 92.0 img/s, step p50 86.5 ms, peak memory 1.7 GiB (7% of the 23.9 GiB budget). Fastest: batch 32 at 93.6 img/s. Largest batch that fit: 128 (first out-of-memory at 144).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 11:38 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 39.2 | 39.6 | 25.3 | 26.1 | 1% | 400 MiB (2%) | 748 MiB |  |
| 2 | 1 | ok | 71.0 | 72.1 | 27.7 | 28.5 | 0% | 622 MiB (3%) | 341 MiB |  |
| 4 | 1 | ok | 86.6 | 87.7 | 45.6 | 46.8 | 0% | 1000 MiB (4%) | 418 MiB |  |
| 8 | 1 | ok | 92.0 | 92.5 | 86.5 | 87.1 | 0% | 1.7 GiB (7%) | 541 MiB | **recommended** |
| 16 | 1 | ok | 92.8 | 93.2 | 171.7 | 173.0 | 0% | 3.1 GiB (13%) | 890 MiB |  |
| 32 | 1 | ok | 93.4 | 93.6 | 342.0 | 342.6 | 0% | 6.0 GiB (25%) | 1.4 GiB |  |
| 64 | 1 | ok | 93.4 | 93.5 | 684.7 | 685.4 | 0% | 11.7 GiB (49%) | 2.4 GiB |  |
| 128 | 1 | ok | 93.3 | 93.4 | 1370.7 | 1373.4 | 0% | 23.1 GiB (97%) | 4.5 GiB |  |
| 144 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 26.0 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 160 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 28.9 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 192 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 34.6 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 256 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 46.1 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 1 | 2 | ok | 38.8 | 38.9 | 25.7 | 27.0 | 0% | 414 MiB (2%) | 351 MiB |  |
| 2 | 2 | ok | 70.1 | 70.7 | 28.3 | 29.2 | 0% | 512 MiB (2%) | 433 MiB |  |
| 4 | 2 | ok | 86.4 | 87.1 | 45.9 | 47.3 | 0% | 838 MiB (3%) | 502 MiB |  |
| 8 | 2 | ok | 91.1 | 92.4 | 86.6 | 90.6 | 0% | 1.4 GiB (6%) | 740 MiB |  |
| 16 | 2 | ok | 93.0 | 93.1 | 171.8 | 172.0 | 0% | 2.4 GiB (10%) | 1.2 GiB |  |
| 32 | 2 | ok | 93.4 | 93.6 | 342.0 | 342.6 | 0% | 4.6 GiB (19%) | 2.0 GiB |  |
| 64 | 2 | ok | 93.4 | 93.5 | 684.8 | 685.9 | 0% | 9.0 GiB (38%) | 3.4 GiB |  |
| 128 | 2 | ok | 93.2 | 93.3 | 1372.1 | 1379.0 | 0% | 17.7 GiB (74%) | 6.7 GiB |  |
| 144 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 26.0 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 160 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 28.9 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 192 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 34.6 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 256 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 46.1 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 1 | 4 | ok | 40.7 | 41.3 | 24.2 | 26.7 | 0% | 414 MiB (2%) | 455 MiB |  |
| 2 | 4 | ok | 71.5 | 72.4 | 27.6 | 28.4 | 0% | 512 MiB (2%) | 602 MiB |  |
| 4 | 4 | ok | 87.3 | 87.7 | 45.6 | 46.9 | 0% | 838 MiB (3%) | 671 MiB |  |
| 8 | 4 | ok | 89.9 | 92.5 | 86.5 | 98.1 | 0% | 1.4 GiB (6%) | 1.1 GiB |  |
| 16 | 4 | ok | 93.1 | 93.3 | 171.5 | 171.9 | 0% | 2.4 GiB (10%) | 1.8 GiB |  |
| 32 | 4 | ok | 93.6 | 93.7 | 341.6 | 342.3 | 0% | 4.6 GiB (19%) | 3.3 GiB | fastest |
| 64 | 4 | ok | 93.4 | 93.5 | 684.4 | 686.4 | 0% | 9.0 GiB (38%) | 5.2 GiB |  |
| 128 | 4 | ok | 93.3 | 93.4 | 1370.6 | 1374.5 | 0% | 17.7 GiB (74%) | 10.9 GiB |  |
| 144 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 26.0 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 160 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 28.9 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 192 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 34.6 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |
| 256 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 46.1 GiB of device memory (scaled from batch 128), more than the 23.9 GiB budget |

**Observations**

- **GPU-bound at every worker count:** data wait is ≤0.5%, and from batch 8 up throughput is flat at 89.9–93.6 img/s, about 10.7 ms of device time per image.
- **The pick is batch 8 with 1 worker:** 92.0 img/s at an 86.5 ms step p50 and 1.7 GiB, 1.7% below the fastest result (batch 32 with 4 workers, 93.6 img/s).
- **Workers don't matter:** one keeps the GPU fed, and from batch 16 up 1, 2 and 4 workers are within 0.5% of each other.
- **Half RT-DETRv2-R18's throughput** (93.6 vs. 194.8 img/s) with twice the parameters (42.9M vs. 20.2M), on the same 640×640 inputs.
- **The ceiling is conservative, as for RT-DETRv2-R18.** The 1-worker pass used 23.1 GiB at batch 128 against 17.7 GiB with 2 and 4 workers, and projected batch 144 to 26.0 GiB, so 144 was skipped for every worker count.

**Reproduce**

```bash
uv run batch-bench run -m rtdetr-r50 --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 11:38 UTC | 1–256 | 8 (92.0 img/s) | 32 (93.6 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-113837-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-113837-rocm0.csv) |

</details>

## dfine-small

[`ustc-community/dfine-small-coco`](https://huggingface.co/ustc-community/dfine-small-coco) · D-FINE small real-time detector, COCO, 640x640 · 10.3M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m dfine-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 32, 4 workers.** 214.7 img/s, step p50 146.9 ms, peak memory 2.8 GiB (12% of the 23.9 GiB budget). Fastest: batch 32 at 214.7 img/s. Largest batch that fit: 288 (first out-of-memory at 320).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 11:51 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 42.6 | 42.9 | 23.3 | 23.9 | 1% | 202 MiB (1%) | 869 MiB |  |
| 2 | 1 | ok | 79.5 | 79.3 | 25.2 | 25.5 | 1% | 286 MiB (1%) | 349 MiB |  |
| 4 | 1 | ok | 138.7 | 150.4 | 26.6 | 33.3 | 1% | 466 MiB (2%) | 439 MiB |  |
| 8 | 1 | ok | 99.0 | 144.1 | 55.5 | 56.2 | 31% | 734 MiB (3%) | 583 MiB |  |
| 16 | 1 | ok | 116.0 | 153.3 | 104.4 | 105.0 | 24% | 1.4 GiB (6%) | 883 MiB |  |
| 32 | 1 | ok | 90.3 | 157.5 | 203.2 | 213.5 | 42% | 2.6 GiB (11%) | 1.5 GiB |  |
| 64 | 1 | ok | 119.8 | 159.9 | 400.2 | 404.7 | 25% | 4.9 GiB (21%) | 2.6 GiB |  |
| 128 | 1 | ok | 117.5 | 175.8 | 728.0 | 731.7 | 33% | 9.8 GiB (41%) | 4.9 GiB |  |
| 256 | 1 | ok | 117.3 | 195.1 | 1312.1 | 1327.4 | 40% | 19.4 GiB (81%) | 9.3 GiB |  |
| 288 | 1 | ok | 118.3 | 213.2 | 1351.0 | 1372.9 | 44% | 21.8 GiB (91%) | 9.6 GiB |  |
| 320 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 24.2 GiB of device memory (scaled from batch 256), more than the 23.9 GiB budget |
| 384 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 29.0 GiB of device memory (scaled from batch 256), more than the 23.9 GiB budget |
| 512 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 38.7 GiB of device memory (scaled from batch 256), more than the 23.9 GiB budget |
| 1 | 2 | ok | 42.8 | 42.3 | 23.6 | 24.1 | 1% | 212 MiB (1%) | 363 MiB |  |
| 2 | 2 | ok | 78.8 | 77.6 | 25.8 | 27.6 | 0% | 274 MiB (1%) | 450 MiB |  |
| 4 | 2 | ok | 138.4 | 149.9 | 26.7 | 35.7 | 0% | 468 MiB (2%) | 584 MiB |  |
| 8 | 2 | ok | 175.5 | 173.6 | 46.1 | 50.1 | 0% | 826 MiB (3%) | 809 MiB |  |
| 16 | 2 | ok | 192.1 | 189.4 | 84.5 | 91.8 | 0% | 1.5 GiB (6%) | 1.3 GiB |  |
| 32 | 2 | ok | 186.9 | 208.6 | 153.4 | 171.3 | 10% | 2.8 GiB (12%) | 1.8 GiB |  |
| 64 | 2 | ok | 208.4 | 216.0 | 296.3 | 349.3 | 0% | 5.4 GiB (23%) | 3.1 GiB |  |
| 128 | 2 | ok | 200.1 | 213.0 | 600.9 | 710.9 | 0% | 10.6 GiB (45%) | 6.0 GiB |  |
| 256 | 2 | ok | 198.9 | 200.6 | 1276.4 | 1393.1 | 0% | 21.1 GiB (88%) | 11.2 GiB |  |
| 288 | 2 | ok | 197.9 | 194.8 | 1478.5 | 1539.6 | 0% | 23.8 GiB (99%) | 11.1 GiB |  |
| 320 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 24.2 GiB of device memory (scaled from batch 288), more than the 23.9 GiB budget |
| 384 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 29.0 GiB of device memory (scaled from batch 288), more than the 23.9 GiB budget |
| 512 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 38.7 GiB of device memory (scaled from batch 288), more than the 23.9 GiB budget |
| 1 | 4 | ok | 44.1 | 44.9 | 22.2 | 24.6 | 0% | 212 MiB (1%) | 467 MiB |  |
| 2 | 4 | ok | 83.4 | 82.6 | 24.2 | 25.6 | 0% | 274 MiB (1%) | 616 MiB |  |
| 4 | 4 | ok | 149.4 | 151.7 | 26.4 | 33.5 | 0% | 468 MiB (2%) | 864 MiB |  |
| 8 | 4 | ok | 185.4 | 179.5 | 44.6 | 48.0 | 0% | 826 MiB (3%) | 1.1 GiB |  |
| 16 | 4 | ok | 202.4 | 202.9 | 78.8 | 86.0 | 0% | 1.5 GiB (6%) | 1.9 GiB |  |
| 32 | 4 | ok | 214.7 | 217.8 | 146.9 | 156.9 | 0% | 2.8 GiB (12%) | 3.0 GiB | **recommended**, fastest |
| 64 | 4 | ok | 208.9 | 216.2 | 296.0 | 364.5 | 0% | 5.4 GiB (23%) | 5.5 GiB |  |
| 128 | 4 | ok | 202.5 | 203.6 | 628.8 | 697.1 | 0% | 10.6 GiB (45%) | 10.1 GiB |  |
| 256 | 4 | ok | 206.2 | 212.1 | 1207.0 | 1338.9 | 0% | 21.1 GiB (88%) | 19.6 GiB |  |
| 288 | 4 | ok | 205.4 | 212.8 | 1353.6 | 1528.6 | 0% | 23.8 GiB (99%) | 20.7 GiB |  |
| 320 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 26.4 GiB of device memory (scaled from batch 288), more than the 23.9 GiB budget |
| 384 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 31.7 GiB of device memory (scaled from batch 288), more than the 23.9 GiB budget |
| 512 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 42.2 GiB of device memory (scaled from batch 288), more than the 23.9 GiB budget |

**Observations**

- **The fastest detector on this machine:** 214.7 img/s at batch 32 with 4 workers (146.9 ms step p50, 2.8 GiB), both the pick and the fastest result. That's 10% above RT-DETRv2-R18 with half its parameters (10.3M vs. 20.2M).
- **GPU-bound with 4 workers** (data wait ≤0.5%) at 185.4–214.7 img/s from batch 8 up, about 4.6–4.9 ms of device time per image from batch 16.
- **One worker can't keep up past batch 4:** 90–120 img/s from batch 8 up, waiting 24–44% of the time.
- **Nothing to gain past batch 32:** 198–209 img/s from 64 to 288 with 2 and 4 workers, at 2–9× the step time.
- **Memory sets the ceiling at batch 288:** 21.8–23.8 GiB (91–99% of the budget). Batch 320 was projected to need 24.2–26.4 GiB and skipped.

**Reproduce**

```bash
uv run batch-bench run -m dfine-small --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 11:51 UTC | 1–512 | 32 (214.7 img/s) | 32 (214.7 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-115103-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-115103-rocm0.csv) |

</details>

## yolos-small

[`hustvl/yolos-small`](https://huggingface.co/hustvl/yolos-small) · YOLOS ViT-S detector, COCO · 30.7M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m yolos-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 2, 4 workers.** 84.2 img/s, step p50 23.2 ms, peak memory 412 MiB (2% of the 23.9 GiB budget). Fastest: batch 2 at 84.2 img/s. Largest batch that fit: 288 (first out-of-memory at 320).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 12:07 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 50.8 | 52.1 | 19.2 | 19.5 | 1% | 352 MiB (1%) | 573 MiB |  |
| 2 | 1 | ok | 46.1 | 67.3 | 29.7 | 34.0 | 27% | 412 MiB (2%) | 419 MiB |  |
| 4 | 1 | ok | 35.3 | 76.6 | 52.2 | 52.5 | 54% | 558 MiB (2%) | 618 MiB |  |
| 8 | 1 | ok | 33.3 | 80.9 | 98.9 | 100.2 | 59% | 864 MiB (4%) | 1023 MiB |  |
| 16 | 1 | ok | 33.2 | 83.1 | 192.5 | 204.1 | 59% | 1.5 GiB (6%) | 1.8 GiB |  |
| 32 | 1 | ok | 42.5 | 84.6 | 378.2 | 381.3 | 50% | 2.7 GiB (12%) | 3.8 GiB |  |
| 64 | 1 | ok | 33.2 | 96.5 | 663.5 | 669.3 | 65% | 5.3 GiB (22%) | 7.1 GiB |  |
| 128 | 1 | ok | 43.1 | 109.8 | 1165.4 | 1167.2 | 61% | 10.3 GiB (43%) | 14.0 GiB |  |
| 256 | 1 | ok | 42.9 | 118.1 | 2168.3 | 2170.9 | 64% | 20.4 GiB (85%) | 27.3 GiB |  |
| 288 | 1 | ok | 40.3 | 119.2 | 2417.0 | 2419.7 | 66% | 22.9 GiB (96%) | 28.1 GiB |  |
| 320 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 25.5 GiB of device memory (scaled from batch 256), more than the 23.9 GiB budget |
| 384 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 30.5 GiB of device memory (scaled from batch 256), more than the 23.9 GiB budget |
| 512 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 40.6 GiB of device memory (scaled from batch 256), more than the 23.9 GiB budget |
| 1 | 2 | ok | 63.8 | 68.7 | 14.6 | 16.8 | 3% | 352 MiB (1%) | 421 MiB |  |
| 2 | 2 | ok | 73.5 | 82.5 | 24.3 | 26.7 | 9% | 412 MiB (2%) | 643 MiB |  |
| 4 | 2 | ok | 59.3 | 75.9 | 52.7 | 60.3 | 18% | 558 MiB (2%) | 906 MiB |  |
| 8 | 2 | ok | 56.0 | 80.6 | 99.2 | 100.0 | 30% | 864 MiB (4%) | 1.3 GiB |  |
| 16 | 2 | ok | 59.4 | 83.3 | 192.1 | 193.9 | 29% | 1.5 GiB (6%) | 2.4 GiB |  |
| 32 | 2 | ok | 59.2 | 94.9 | 337.3 | 381.0 | 38% | 2.7 GiB (12%) | 4.7 GiB |  |
| 64 | 2 | ok | 63.4 | 107.5 | 595.5 | 694.3 | 41% | 5.3 GiB (22%) | 9.4 GiB |  |
| 128 | 2 | ok | 65.6 | 109.9 | 1164.8 | 1172.3 | 43% | 10.3 GiB (43%) | 18.5 GiB |  |
| 192 | 2 | ok | 66.3 | 122.7 | 1564.7 | 1673.4 | 45% | 15.4 GiB (64%) | 32.0 GiB |  |
| 208 | 2 | host-oom | - | - | - | - | - | - | - | skipped: needs about 33.0 GiB of host RAM (scaled from batch 192), 30.8 GiB is free above the 4.0 GiB reserve |
| 224 | 2 | host-oom | - | - | - | - | - | - | - | skipped: needs about 44.0 GiB of host RAM (scaled from batch 192), 30.8 GiB is free above the 4.0 GiB reserve |
| 256 | 2 | host-oom | - | - | - | - | - | - | - | skipped: needs about 37.0 GiB of host RAM (scaled from batch 128), 31.8 GiB is free above the 4.0 GiB reserve |
| 1 | 4 | ok | 74.5 | 78.3 | 12.8 | 14.6 | 1% | 352 MiB (1%) | 666 MiB |  |
| 2 | 4 | ok | 84.2 | 86.0 | 23.2 | 27.6 | 3% | 412 MiB (2%) | 1024 MiB | **recommended**, fastest |
| 4 | 4 | ok | 80.8 | 106.1 | 37.7 | 47.3 | 18% | 558 MiB (2%) | 1.3 GiB |  |
| 8 | 4 | ok | 74.7 | 107.1 | 74.7 | 92.5 | 28% | 864 MiB (4%) | 1.9 GiB |  |
| 16 | 4 | ok | 73.6 | 108.9 | 146.9 | 182.8 | 24% | 1.5 GiB (6%) | 3.8 GiB |  |
| 32 | 4 | ok | 74.1 | 114.0 | 280.8 | 314.9 | 31% | 2.7 GiB (12%) | 7.3 GiB |  |
| 64 | 4 | ok | 80.4 | 119.0 | 538.0 | 621.5 | 29% | 5.3 GiB (22%) | 14.5 GiB |  |
| 128 | 4 | ok | 82.6 | 120.9 | 1058.5 | 1153.2 | 28% | 10.3 GiB (43%) | 29.3 GiB |  |
| 144 | 4 | host-oom | - | - | - | - | - | 11.6 GiB (48%) | 35.0 GiB | stopped: free host RAM fell below the 4.0 GiB reserve |
| 160 | 4 | host-oom | - | - | - | - | - | - | - | skipped: needs about 37.8 GiB of host RAM (scaled from batch 128), 31.8 GiB is free above the 4.0 GiB reserve |
| 192 | 4 | host-oom | - | - | - | - | - | - | - | skipped: needs about 41.4 GiB of host RAM (scaled from batch 128), 31.8 GiB is free above the 4.0 GiB reserve |
| 256 | 4 | host-oom | - | - | - | - | - | - | - | skipped: needs about 58.6 GiB of host RAM (scaled from batch 128), 31.8 GiB is free above the 4.0 GiB reserve |

**Observations**

- **Input-bound past batch 2 at every worker count.** From batch 4 up the device waited 18–31% of the time with 4 workers, 18–45% with 2 and 50–66% with 1. YOLOS preprocesses like DETR, upsizing each 640×480 image to 800×1066.
- **The pick is batch 2 with 4 workers:** 84.2 img/s at a 23.2 ms step p50 and 0.4 GiB, also the fastest result. Larger batches make the device faster (120.9 Dev img/s at 128 vs. 86.0 at 2), but 4 workers deliver only 73.6–82.6 img/s from batch 4 up.
- **Host RAM is the ceiling with 2 and 4 workers:** 32.0 GiB at batch 192 with 2 and 29.3 GiB at 128 with 4. Batch 144 with 4 workers ran free host RAM into the 4 GiB reserve and was stopped, and larger sizes were skipped on projection. Device memory alone allowed batch 288 (22.9 GiB with 1 worker).
- **About 8–12 ms of device time per image:** a ViT-S over about 3,300 16×16 patches of an 800×1066 image. That's faster than DETR (16 ms) and close to RT-DETR R50 (10.7 ms), but about twice RT-DETRv2-R18 and D-FINE (5.1 and 4.6 ms), which take 640×640 inputs.

**Notes from batch-bench**

- Host RAM ran short at batch 144. Fewer workers (`--num-workers`), `--prefetch-factor` 1 or `--no-pin-memory` need less host memory.

**Reproduce**

```bash
uv run batch-bench run -m yolos-small --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 12:07 UTC | 1–512 | 2 (84.2 img/s) | 2 (84.2 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-120701-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-120701-rocm0.csv) |

</details>
