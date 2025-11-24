import torch
import torch.nn as nn
import math

def precompute_rope_params(head_dim, theta_base=10_000, context_length=256):
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2)[: (head_dim // 2)].float() / head_dim))
    positions = torch.arange(context_length)
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles = torch.cat([angles, angles], dim=1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return cos, sin

def compute_rope(x, cos, sin):
    batch_size, num_heads, seq_len, head_dim = x.shape
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)
    return x_rotated.to(dtype=x.dtype)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads, dtype=None, window_size=None):
        super().__init__()
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=False, dtype=dtype)
        self.W_key = nn.Linear(d_in, d_out, bias=False, dtype=dtype)
        self.W_value = nn.Linear(d_in, d_out, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(d_out, d_out, bias=False, dtype=dtype)
        self.window_size = window_size or context_length
        cos, sin = precompute_rope_params(head_dim=self.head_dim, context_length=context_length)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.cache_k = None
        self.cache_v = None
        self.ptr_cur = 0

    def forward(self, x, use_cache=False, return_attention=False):
        b, num_tokens, d_in = x.shape
        keys_new = self.W_key(x)
        queries = self.W_query(x)
        values_new = self.W_value(x)
        keys_new = keys_new.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values_new = values_new.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        if use_cache and self.cache_k is not None:
            rope_start_pos = self.ptr_cur
        else:
            rope_start_pos = 0
        if rope_start_pos + num_tokens > self.cos.shape[0]:
            rope_start_pos = self.cos.shape[0] - num_tokens
        cos_slice = self.cos[rope_start_pos : rope_start_pos + num_tokens, :]
        sin_slice = self.sin[rope_start_pos : rope_start_pos + num_tokens, :]
        keys_new = compute_rope(keys_new, cos_slice, sin_slice)
        queries = compute_rope(queries, cos_slice, sin_slice)
        if use_cache:
            if self.cache_k is None or self.cache_k.shape[0] != b:
                self.cache_k = torch.zeros(b, self.num_heads, self.window_size, self.head_dim, device=x.device, dtype=x.dtype)
                self.cache_v = torch.zeros_like(self.cache_k)
                self.ptr_cur = 0
            if self.ptr_cur + num_tokens > self.window_size:
                overflow = self.ptr_cur + num_tokens - self.window_size
                self.cache_k[:, :, :-overflow, :] = self.cache_k[:, :, overflow:, :].clone()
                self.cache_v[:, :, :-overflow, :] = self.cache_v[:, :, overflow:, :].clone()
                self.ptr_cur -= overflow
            self.cache_k[:, :, self.ptr_cur : self.ptr_cur + num_tokens, :] = keys_new
            self.cache_v[:, :, self.ptr_cur : self.ptr_cur + num_tokens, :] = values_new
            self.ptr_cur += num_tokens
            keys = self.cache_k[:, :, :self.ptr_cur, :]
            values = self.cache_v[:, :, :self.ptr_cur, :]
        else:
            keys = keys_new
            values = values_new
            self.ptr_cur = 0
        attn_scores = queries @ keys.transpose(2, 3)
        K = keys.size(2)
        Q = queries.size(2)
        if Q > 1 and Q == K:
            causal_mask = torch.triu(torch.ones(Q, K, device=x.device, dtype=torch.bool), diagonal=1)
            attn_scores.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0), -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.reshape(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        if return_attention:
            return context_vec, attn_weights
        return context_vec

    def reset_cache(self):
        self.cache_k = None
        self.cache_v = None
        self.ptr_cur = 0
