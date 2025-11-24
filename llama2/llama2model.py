import torch
import torch.nn as nn
from .model import RMSNorm, FeedForward
from .attention import MultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dtype=cfg["dtype"],
            window_size=cfg.get("kv_window_size", cfg["context_length"])
        )
        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"])
        self.norm2 = RMSNorm(cfg["emb_dim"])

    def forward(self, x, use_cache=False, return_attention=False):
        shortcut = x
        x = self.norm1(x)
        if return_attention:
            attn_output, attn_weights = self.att(x, use_cache=use_cache, return_attention=True)
        else:
            attn_output = self.att(x, use_cache=use_cache, return_attention=False)
        x = attn_output + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut
        if return_attention:
            return x, attn_weights
        return x

class Llama2Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])] )
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])

    def forward(self, in_idx, use_cache=False, return_attention=False, return_hidden_states=False):
        x = self.tok_emb(in_idx)
        all_hidden_states = [x] if return_hidden_states else None
        all_attentions = [] if return_attention else None
        for block in self.trf_blocks:
            if return_attention:
                x, attn_weights = block(x, use_cache=use_cache, return_attention=True)
                all_attentions.append(attn_weights)
            else:
                x = block(x, use_cache=use_cache, return_attention=False)
            if return_hidden_states:
                all_hidden_states.append(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return {
            "logits": logits,
            "hidden_states": all_hidden_states,
            "attentions": all_attentions
        }

    def reset_kv_cache(self):
        for blk in self.trf_blocks:
            blk.att.reset_cache()
