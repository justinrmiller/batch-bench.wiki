**batch-bench** finds the DataLoader batch size that gets the most images per second out of a GPU for HuggingFace object detection, image segmentation and embedding models. This wiki collects its results on real hardware.

New to the tool? [QUICKSTART](https://github.com/justinrmiller/batch-bench/blob/main/QUICKSTART.md) gets you from install to a recommendation; the [README](https://github.com/justinrmiller/batch-bench#readme) is the full reference.

## Results at a glance

Recommended batch size and the end-to-end throughput it gets, inference, latest run per machine. — means not run yet. Each model links to its full results.

| Task | Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | --- | ---: | ---: |
| Object detection | [detr-resnet-50](Object-Detection#detr-resnet-50) | — | **8** · 61 img/s |
| Object detection | [rtdetr-v2-r18](Object-Detection#rtdetr-v2-r18) | — | **16** · 192 img/s |
| Object detection | [rtdetr-r50](Object-Detection#rtdetr-r50) | — | **8** · 92 img/s |
| Object detection | [dfine-small](Object-Detection#dfine-small) | — | **32** · 215 img/s |
| Object detection | [yolos-small](Object-Detection#yolos-small) | — | **2** · 84 img/s |
| Image segmentation | [segformer-b0](Image-Segmentation#segformer-b0) | **4** · 94 img/s | **8** · 223 img/s |
| Image segmentation | [segformer-b5](Image-Segmentation#segformer-b5) | — | **4** · 23 img/s |
| Image segmentation | [upernet-convnext-small](Image-Segmentation#upernet-convnext-small) | — | **4** · 47 img/s |
| Image segmentation | [mask2former-swin-tiny](Image-Segmentation#mask2former-swin-tiny) | — | **8** · 89 img/s |
| Embedding | [clip-vit-b32](Embedding#clip-vit-b32) | **64** · 495 img/s | **128** · 1,347 img/s |
| Embedding | [clip-vit-l14](Embedding#clip-vit-l14) | — | **16** · 359 img/s |
| Embedding | [siglip2-base](Embedding#siglip2-base) | — | **128** · 1,332 img/s |
| Embedding | [dinov2-small](Embedding#dinov2-small) | — | **128** · 1,274 img/s |
| Embedding | [dinov2-base](Embedding#dinov2-base) | — | **32** · 1,107 img/s |

## Pages

- **[Object Detection](Object-Detection)**: DETR, RT-DETR, RT-DETRv2, D-FINE, YOLOS
- **[Image Segmentation](Image-Segmentation)**: SegFormer B0 and B5, UperNet ConvNeXt-S, Mask2Former Swin-T
- **[Embedding](Embedding)**: CLIP ViT-B/32 and ViT-L/14, SigLIP 2, DINOv2 S and B
- **[Hardware](Hardware)**: the test machines and their software

Every model page has one section per model and one subsection per machine. A subsection has the recommendation, the run settings, the full results table, notes, the command to reproduce it, and the raw JSON and CSV for every run.

## How the batch size is chosen

1. **Sweep.** Batch sizes double (1, 2, 4, …) until a trial runs out of memory or reaches `--max-batch-size`, then a few bisection steps narrow in on the largest batch that fits.
2. **Recommend.** The pick is the *smallest* batch within 5% of the best end-to-end throughput whose peak memory stays under 90% of usable memory. Past that knee, bigger batches cost memory and latency but add no throughput.
3. **Diagnose.** If the GPU waited on the DataLoader for 15% or more of the run, the run is *input-bound*, and more workers or cheaper preprocessing will help where a bigger batch won't.

## Reading a results table

| Column | Meaning |
| --- | --- |
| img/s | End-to-end images per second, including time waiting on the DataLoader. What a real job gets. |
| Dev img/s | Images per second from the median device step alone: the ceiling if data loading were free. |
| p50 ms / p95 ms | Device step time per batch: copy and forward (plus backward and optimizer step in training). |
| Wait | Share of wall time the device sat blocked on the DataLoader. |
| Peak mem | Peak device memory, with its share of the memory batch-bench could use. |

Patterns worth recognising:

- **img/s rises, then flattens.** Normal. The recommendation sits where it flattens.
- **Dev img/s is far above img/s and Wait is high.** The GPU is starved: add workers or speed up decoding rather than raising the batch size.
- **p95 is well above p50.** Uneven steps: other GPU work, throttling, or memory pressure. Treat that batch size with suspicion.
- **img/s drops at the largest sizes.** Allocator fragmentation or (on MPS) memory pressure. Stay below it.

## Test conditions

Unless a section says otherwise:

- Every trial runs the whole pipeline a real job runs: JPEG decode and the model's HuggingFace image processor in DataLoader workers, the copy to the device, then the forward pass.
- Images are synthetic 640×480 JPEGs, decoded for every sample, so decode cost is realistic without a dataset.
- Inference with autocast and float32 weights; 3 warmup and 16 measured batches per trial.

Results depend on the pipeline as well as the GPU. With your own images (`--image-dir`) decode cost and input sizes change, so rerun on your data before relying on a number.
