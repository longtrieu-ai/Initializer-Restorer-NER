# Initializer-Restorer-NER

Code for the paper **"Reviving Iterative Refinement in Diffusion-based NER with an Initializer-Restorer Approach"** (ACL 2026).

## Overview

Diffusion-based NER models trained with EMA tend to act as single-step generators, failing to leverage iterative refinement. We propose an **Initializer-Restorer** framework that addresses this by:

1. **Initializer**: A conventional NER model (BERT-Tagger or GLiNER) generates a set of candidate entity spans.
2. **Restorer**: A conditional diffusion model takes these candidates as a structured prior and iteratively refines them over multiple steps, rather than starting from random Gaussian noise.

A **hybrid training strategy**: mixing ground truth spans, noisy predictions, and random noise — is key to making the Restorer robust to the Initializer's errors.

### Training
```
python diffusionner.py train --config configs/ace2004.conf
```

## Results

| Dataset | Baseline (DiffusionNER) | Ours |
|---|---|---|
| ACE2004 | 88.28 | **88.62** |
| GENIA | 81.45 | **81.69** |
| CleanCoNLL | 93.79 | **94.70** |

## Code

Code and model checkpoints will be released upon publication.

## Citation

```bibtex
@inproceedings{
  title     = {Reviving Iterative Refinement in Diffusion-based NER with an Initializer-Restorer Approach},
  booktitle = {Proceedings of ACL 2026},
}
```
