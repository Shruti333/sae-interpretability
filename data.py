from __future__ import annotations
import torch
from transformer_lens import HookedTransformer
from torch.utils.data import Dataset, DataLoader

class ActivationDataset(Dataset):
    def __init__(self, activations: torch.Tensor):
        self.activations = activations

    def __len__(self):
        return self.activations.shape[0]

    def __getitem__(self, idx):
        return self.activations[idx]

def extract_residual_stream_activations(
    model: HookedTransformer,
    texts: list[str],
    layer: int = 6,
    batch_size: int = 4
) -> torch.Tensor:
    """Runs data through model and harvests residual activations at a specific layer."""
    all_activations = []
    hook_name = f"blocks.{layer}.hook_resid_post"
    
    print(f"Extracting activations from layer {layer}...")
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        tokens = model.to_tokens(batch_texts)
        
        # Capture cache using model.run_with_cache
        _, cache = model.run_with_cache(tokens, names_filter=[hook_name])
        
        # [batch, seq_len, d_model]
        batch_acts = cache[hook_name]
        
        # Flatten batch and seq dimensions to get pure d_model vectors
        flat_acts = batch_acts.reshape(-1, batch_acts.shape[-1])
        all_activations.append(flat_acts.detach().cpu())
        
    return torch.cat(all_activations, dim=0)