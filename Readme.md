# Dictionary Learning: Untangling Superposition with Sparse Autoencoders (SAEs)

This repository contains a clean, PyTorch-native implementation of a Sparse Autoencoder (SAE) trained to interpret the residual stream of gpt2-small (Layer 6). 

By utilizing an L1-penalized reconstruction bottleneck, this project successfully decomposes highly superposed internal representations into sparse, monosemantic (single-concept) features.

---

## Project Architecture & Methodology

Transformers represent more concepts than they have physical dimensions by using superposition. This makes raw residual stream activations highly uninterpretable. This project trains an unsupervised dictionary learning model (SAE) to reconstruct these states under a sparsity constraint.



### Mathematical Framework
For a given layer activation $x \in \mathbb{R}^{d_{model}}$, the SAE computes:

1. Encoding (Sparsification): $$f(x) = \text{ReLU}((x - b_{dec})W_{enc} + b_{enc})$$
   where $W_{enc} \in \mathbb{R}^{d_{model} \times d_{sae}}$ and $d_{sae} = 4 \times d_{model}$.

2. Decoding (Reconstruction):
   $$\hat{x} = f(x)W_{dec} + b_{dec}$$

3. Loss Function:
   $$\mathcal{L} = \Vert{}x - \hat{x}\Vert{}_2^2 + \lambda \sum_{i} \vert{}f(x)_i\vert{}$$
   The $L_2$ loss ensures high-fidelity reconstruction, while the $L_1$ penalty ($\lambda$) forces the latent feature vector $f(x)$ to be highly sparse (inducing a low $L_0$ norm).

---

## Directory Structure

```text
sae-interpretability/
├── src/
│   ├── __init__.py
│   ├── model.py          # Custom PyTorch SAE with unit-norm decoder constraints
│   ├── data.py           # Activation harvesting via TransformerLens hooks
│   └── train.py          # Custom training loop tracking Loss, L0, and dead neurons
├── main.py               # Dataset processing and evaluation pipeline
├── requirements.txt
└── .gitignore