from __future__ import annotations
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.model import SparseAutoencoder

def train_sae(
    sae: SparseAutoencoder,
    dataloader: DataLoader,
    epochs: int = 5,
    lr: float = 1e-3
) -> SparseAutoencoder:
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    device = next(sae.parameters()).device
    
    print("Beginning Training Loop...")
    for epoch in range(epochs):
        total_loss = 0.0
        total_l0 = 0.0
        
        # Progress bar
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            batch = batch.to(device)
            
            optimizer.zero_grad()
            _, latents, loss = sae(batch)
            loss.backward()
            
            # Prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            optimizer.step()
            
            # Clean normalization constraints
            sae.make_decoder_unit_norm()
            
            # Metrics
            total_loss += loss.item()
            # L0 measure: how many latents are actively non-zero (greater than a tiny epsilon)
            l0_metric = (latents > 1e-5).float().sum(dim=-1).mean().item()
            total_l0 += l0_metric
            
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}", 
                "avg_active_latents": f"{l0_metric:.1f}"
            })
            
    return sae