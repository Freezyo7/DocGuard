# DocGuard KYC — Quantization & Runtime Benchmark

Evaluated on `data/test` (`N = 375` images, single-image CPU inference, `batch_size = 1`).

| Model Variant | File Size (MB) | Size vs PT FP32 | Avg Latency (ms) | p50 / p95 (ms) | Speedup vs PT | Macro-F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch FP32** | 5.94 | 100.0% | 9.36 | 8.57 / 12.82 | 1.00x | 0.9973 | 99.73% |
| **ONNX FP32** | 5.82 | 98.0% | 1.49 | 1.45 / 1.77 | 6.29x | 0.9973 | 99.73% |
| **ONNX INT8** | 1.61 | 27.1% | 11.35 | 11.07 / 13.34 | 0.82x | 0.2749 | 36.80% |

> **Note:** Dynamic INT8 quantization uses `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)`. CPU latency measures pure model forward time on preloaded `224×224` float32 tensors after 10 warmup runs.
