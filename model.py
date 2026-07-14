from __future__ import annotations
import torch
import torch.nn as nn
from jaxtyping import Float

class SparseAutoencoder(nn.Module):
    def __init__(self, d_model: int, dict_mult: int = 4, l1_coeff: float = 3e-4):
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_model * dict_mult
        self.l1_coeff = l1_coeff

        # b_dec initializes as a bias baseline
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        
        # Encoder weights and bias
        self.W_enc = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(d_model, self.d_sae)))
        self.b_enc = nn.Parameter(torch.zeros(self.d_sae))
        
        # Decoder weights (untied from encoder)
        self.W_dec = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(self.d_sae, d_model)))
        
        # Normalize decoder columns to prevent scaling tricks
        self.make_decoder_unit_norm()

    @torch.no_grad()
    def make_decoder_unit_norm(self):
        """Normalizes columns of W_dec to prevent the L1 penalty from being cheated."""
        norms = torch.norm(self.W_dec.data, dim=1, keepdim=True)
        self.W_dec.data /= (norms + 1e-8)

    def forward(
        self, 
        x: Float[torch.Tensor, "batch d_model"]
    ) -> tuple[Float[torch.Tensor, "batch d_model"], Float[torch.Tensor, "batch d_sae"], torch.Tensor]:
        # Center the input
        x_centered = x - self.b_dec
        
        # Encode with a ReLU activation to enforce positivity
        latents = torch.relu(x_centered @ self.W_enc + self.b_enc)
        
        # Decode/Reconstruct
        x_reconstructed = latents @ self.W_dec + self.b_dec
        
        # Calculate loss components
        l2_loss = (x_reconstructed - x).pow(2).mean()
        l1_loss = latents.abs().sum(dim=-1).mean()
        
        total_loss = l2_loss + (self.l1_coeff * l1_loss)
        
        return x_reconstructed, latents, total_loss