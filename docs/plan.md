# infer.cpp — Project Plan

## Goal

Build a from-scratch neural network inference engine in C++ capable of running GPT-2 small.
No ML framework dependencies. The project demonstrates low-level understanding of what happens
beneath frameworks like PyTorch: memory layout, kernel math, and quantization tradeoffs.

---

## Target Model: GPT-2 Small

Architecture overview:

- Token embeddings + positional embeddings
- 12 Transformer layers, each containing:
  - LayerNorm
  - QKV projection (linear)
  - Scaled dot-product attention (causal, multi-head)
  - Output projection (linear)
  - LayerNorm
  - Feed-forward network: Linear → GELU → Linear
- Final LayerNorm + unembedding projection (linear) → logits

---

## Operations Required

| Operation       | Role                                                         |
|----------------|--------------------------------------------------------------|
| `Tensor`        | Core data structure: flat buffer + shape + strides           |
| GEMM            | General matrix multiply — used by every linear layer         |
| LayerNorm       | Normalize over last dim, apply learned scale + shift         |
| Softmax         | Numerically stable; applied over attention scores            |
| GELU            | Activation function used in GPT-2's FFN blocks               |
| Attention       | QKV split, scaled dot-product, causal mask, multi-head merge |
| Weight loader   | Read GPT-2 checkpoint format into `Tensor` objects           |
| Tokenizer       | Byte-pair encoding (BPE) matching GPT-2's vocabulary         |
| INT8 quant      | Per-tensor or per-channel scale + zero-point quantization    |
| pybind11        | Expose the engine to Python                                   |
| Benchmarking    | Compare throughput/latency against PyTorch                   |

---

## Build Order

Bottom-up: primitives first, full model last.

1. **Project scaffold** — CMake setup, directory layout, test runner
2. **`Tensor` class** — shape, strides, flat buffer, basic indexing
3. **GEMM** — naive implementation first, then optimized
4. **Elementwise ops + activations** — add, mul, GELU, ReLU
5. **LayerNorm + Softmax**
6. **Attention block** — QKV projection, scaled dot-product, causal mask
7. **Full Transformer layer** — assemble all blocks
8. **Weight loader** — parse GPT-2 checkpoint format
9. **Tokenizer** — BPE encoder/decoder
10. **End-to-end inference** — token generation loop
11. **INT8 quantization** — quantize weights + activations, dequantize for output
12. **pybind11 bindings** — Python-facing API
13. **Benchmarking harness** — measure vs PyTorch on same inputs

---

## Open Design Decisions

### Tensor memory layout
Two standard options:
- **Row-major (C order):** last index varies fastest. Standard in C/C++ and PyTorch (by default).
- **Column-major (Fortran order):** first index varies fastest. Standard in BLAS libraries.

Decision affects how GEMM is written and how strides are computed. Row-major is the natural
choice given the C++ context and PyTorch compatibility for benchmarking.

### Test harness
- **Catch2:** mature, widely used, single-header option available — adds an external dependency.
- **Hand-rolled assertions:** zero dependencies, full control — less ergonomic for larger test suites.

---

## Planned Directory Layout

```
infer.cpp/
├── CMakeLists.txt
├── docs/
│   └── plan.md          ← this file
├── include/
│   └── infer/           ← public headers
├── src/
│   └── ...              ← implementation files
├── tests/
│   └── ...              ← unit tests
└── python/
    └── ...              ← pybind11 bindings
```

---

## Out of Scope (for now)

- Training (forward + backward pass with gradients)
- Multi-GPU or distributed inference
- Models other than GPT-2 (though the architecture generalizes)
- CUDA/GPU kernels (CPU-only initially)
