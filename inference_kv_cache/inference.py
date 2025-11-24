import torch
import time
import matplotlib.pyplot as plt

def get_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        return 0

def generate_text_simple(model, idx, max_new_tokens, context_size):
    mem_before = get_peak_memory()
    start_time = time.time()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            outputs = model(idx_cond)
        logits = outputs["logits"][:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    end_time = time.time()
    mem_peak = get_peak_memory() - mem_before
    return idx, end_time - start_time, mem_peak

def generate_text_with_cache(model, idx, max_new_tokens):
    mem_before = get_peak_memory()
    start_time = time.time()
    prefill_start = time.time()
    model.reset_kv_cache()
    with torch.no_grad():
        outputs = model(idx, use_cache=True)
        logits = outputs["logits"]
        next_idx = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx = torch.cat([idx, next_idx], dim=1)
    prefill_time = time.time() - prefill_start
    decode_start = time.time()
    for _ in range(max_new_tokens - 1):
        with torch.no_grad():
            outputs = model(next_idx, use_cache=True)
            logits = outputs["logits"]
            next_idx = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat([idx, next_idx], dim=1)
    decode_time = time.time() - decode_start
    total_time = time.time() - start_time
    mem_peak = get_peak_memory() - mem_before
    return idx, total_time, mem_peak, prefill_time, decode_time
