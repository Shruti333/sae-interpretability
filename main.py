from __future__ import annotations
import torch
from torch.utils.data import DataLoader
from transformer_lens import HookedTransformer
from src.data import extract_residual_stream_activations, ActivationDataset
from src.model import SparseAutoencoder
from src.train import train_sae

# A diverse dataset designed to trigger different internal concepts
TEXT_CORPUS = [
    "The legal document was signed by the lawyer and filed in the court system.",
    "A coding bug in PyTorch can crash the system and cause cuda errors.",
    "The cook prepared a delicious pizza in the kitchen with cheese and dough.",
    "He studied the law in court to become a practicing corporate lawyer.",
    "Debugging python functions requires checking tracebacks and standard exceptions.",
    "The chef baked fresh bread and pastries in the oven this morning."
]

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 1. Load Host Transformer
    model = HookedTransformer.from_pretrained("gpt2-small", device=device)
    
    # 2. Collect training activations
    raw_activations = extract_residual_stream_activations(model, TEXT_CORPUS, layer=6)
    print(f"Harvested dataset shape: {raw_activations.shape}") # [Tokens, d_model]
    
    dataset = ActivationDataset(raw_activations)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 3. Instantiate and train our Sparse Autoencoder
    d_model = model.cfg.d_model
    sae = SparseAutoencoder(d_model=d_model, dict_mult=4, l1_coeff=5e-3).to(device)
    
    sae = train_sae(sae, dataloader, epochs=15, lr=1e-3)
    
    # 4. Interpretability Check: Discover highly selective features
    print("\n--- Project Analysis: Feature Sparsity Distribution ---")
    # Feed the corpus back through to inspect feature behavior
    sae.eval()
    with torch.no_grad():
        _, latents, _ = sae(raw_activations.to(device))
        
    # Calculate which features activate the most
    activation_frequencies = (latents > 1e-4).float().mean(dim=0).cpu()
    dead_neurons_count = (activation_frequencies == 0.0).sum().item()
    total_features = sae.d_sae
    
    print(f"Total SAE Latent Features: {total_features}")
    print(f"Dead Features (never activated): {dead_neurons_count} / {total_features}")
    print(f"Live Concept Features: {total_features - dead_neurons_count} / {total_features}")
       
    true_l0 = (latents > 1e-4).float().sum(dim=-1).mean().item()
    print(f"Sparsity Success: Average of only {true_l0:.1f} concepts firing simultaneously per token slot!")

if __name__ == "__main__":
    main()