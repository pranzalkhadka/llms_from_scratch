import torch

def text_to_token_ids(text, sp):
    encoded = sp.encode(text, out_type=int)
    return torch.tensor([encoded]).to(dtype=torch.long)

def token_ids_to_text(token_ids, sp):
    return sp.decode(token_ids.squeeze(0).tolist())

def compute_throughput(time_taken, num_tokens):
    return num_tokens / time_taken if time_taken > 0 else 0
