# Compute ledger

## Available hardware

### Apple MacBook Pro

- Apple M5 Pro
- 15 CPU cores
- 16 GPU cores
- 24GB unified memory
- PyTorch MPS available
- Role: development, data processing, smoke tests, proxy profiling, and local inference

### ASUS TUF Dash 15

- Intel Core i7-12650H
- 32GB system RAM
- NVIDIA RTX 3060 Laptop GPU
- 6GB VRAM
- Role: CUDA FP16 proxy training and memory-constrained full-model checks

### External compute

- Colab and Kaggle available when needed
- Paid compute ceiling: USD 25
- Paid budget is reserved for evidence-backed final comparisons or the final full-size run, not debugging

## Implemented memory controls

- CUDA FP16 autocast and gradient scaling
- BF16 or FP32 on compatible non-CUDA devices
- activation checkpointing for every transformer block
- grouped-query attention
- tied input/output embeddings
- gradient accumulation
- memory-mapped token blocks

## Experimental allocation

1. Mac: correctness and speed profiling of tiny/proxy configurations.
2. RTX 3060: E001–E005 proxy experiments after 6GB memory validation.
3. Colab/Kaggle: interrupted-but-free longer proxy or harness runs.
4. Paid GPU: only after proxy experiments identify a winning configuration.

Every measured run must record device, precision, peak memory where available, wall time, token throughput, token count, and parameter count.
