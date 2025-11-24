## Overview

Llama2 is a family of open-weight large language models developed by Meta which uses a **decoder-only Transformer architecture** with multi-head self-attention, feed-forward layers, and **Rotary Positional Embeddings (RoPE)** for text generation. This repository contains materials for training a scaled-down version of Llama2 from scratch, along with techniques for optimizing inference using a sliding window Key-Value (KV) cache.


## Dataset

- **Dataset**: (`goutampunasiya/pretraining-data-stories`)
- **Tokenization**: SentencePiece
- **Split**: 80% training / 20% validation  



## Components


- **MultiHeadAttention with ROPE**: Self attention technique with rotary positional encoding that injects positional information into attention calculation.
- **RMS Normalization**: A normalization technique that scales activations based on their root-mean-square (RMS) instead of mean and variance
- **Transformer Block**: Collection of multi-head attention layer followed by a feed-forward network
- **SiLU Activation**: Non-linear activation function that allows allows small negative values


## Model Configurations

| Parameter        | Value     |
|-----------------|-----------|
| `vocab_size`     | 32,000    |
| `context_length` | 256       |
| `stride`         | 128       |
| `emb_dim`        | 768       |
| `n_heads`        | 12        |
| `n_layers`       | 12        |
| `hidden_dim`     | 3072      |
| `learning_rate`  | 5e-4      |
| `batch_size`     | 32        |
| `weight_decay`   | 0.1       |

---

## Results after 10 epochs

| Train Loss | Val Loss |
|------------|----------|
| 0.021 | 3.720 | 

## Sample Prediction

### Input

Once upon a time, there was a little girl named Lily

### Output

Once upon a time, there was a little girl named Lily. She had a boo-boo on her knee and it hurt a lot. Her mommy put a band-aid on it, but it still hurt. Lily was scared that it would never heal.

One day, Lily was playing with her toys at the table when her mommy came over and gave her a big hug. She told Lily that the boo-boo would heal soon and she didn't need to be scared. Lily felt better knowing that her mommy was there to help her.

After a few days, Lily's boo-boo started to feel better. She could run and play without any pain. She was so happy that she did a little dance around the table. Her mommy smiled and said, "See, I told you it would heal!"


##  KV Cache Optimization for Inference

Standard transformer inference recomputes attention for all previous tokens, which is inefficient and time consuming. The solution is to cache the Key and Value tensors from previous steps.

### Sliding Window KV Cache
In long-context generation, memory can grow linearly with sequence length. A sliding window cache keeps only the most recent tokens, reducing memory usage while maintaining performance.
It is implemented using a rolling buffer for cached keys and values. When the buffer is full, it shifts older entries out, ensuring efficient memory use.

---

- **Methodology**: The cache is implemented as a rolling buffer, supporting both full-context and sliding window modes. It is integrated into the attention computation for fast and memory-efficient inference.

---

### Performance Evaluation

- **Time**: Total time taken to generate tokens includeing prompt processing + generation
- **Peak Memory**: Highest GPU memory used during the entire generation run
- **Tokens/sec**: Number of new tokens generated per second

---

## Results 

| Approach | Time | Peak Memory | Tokens/sec |
|----------|------|-------------|------------|
| Wihout KV Cache | 4.9848s | 21.07 MB | 40  | 
| Wihout KV Cache | 2.4723s | 9.06 MB  |  9  | 

---

## References

- Touvron, H.,  Martin, L., & Stone, K.(2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models*.[arXiv:2307.09288](https://arxiv.org/abs/2307.09288)