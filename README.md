# Tiny Recursion Models (TRM) - Experiments

Exploring the "Less is More" paradigm from [Alexia Jolicoeur-Martineau's paper](https://arxiv.org/abs/2510.04871): using tiny neural networks with iterative refinement to solve reasoning tasks.

## The Key Insight

Instead of massive models that predict everything in one pass, TRM applies a **tiny 2-layer network recursively**, refining its answer with each iteration. This works because:

1. **Constraint propagation** - Each iteration uses previous guesses to inform new predictions
2. **Limited data** - Small models + iteration generalize better than large models that memorize
3. **Structured outputs** - Works best when outputs have dependencies (Sudoku, mazes, ARC)

With only **7M parameters**, TRM achieves 45% on ARC-AGI-1, beating most LLMs while using <0.01% of their parameters.

## Repository Structure

```
trm/
├── examples/                    # Educational examples (run on CPU/MPS)
│   ├── trm_minisudoku.py       # 4x4 Sudoku - shows iterative improvement
│   ├── trm_classifier.py       # Multi-label classification
│   ├── trm_sequence.py         # Sequence prediction with rules
│   └── trm_simple.py           # XOR chain comparison
├── models/                      # Original TRM implementation
│   └── recursive_reasoning/
│       └── trm.py              # Core TRM architecture
├── dataset/                     # Dataset builders
├── pretrain.py                  # Main training script
└── colab_notebook.ipynb        # Run on Google Colab with GPU
```

## Quick Start

### Run Mini-Sudoku Example (CPU/MPS, ~2 minutes)

```bash
# Setup
git clone https://github.com/YOUR_USERNAME/trm-experiments.git
cd trm-experiments
uv venv && source .venv/bin/activate
uv add torch einops tqdm

# Run
python examples/trm_minisudoku.py
```

**Expected output:**
```
Training TRM (iterative refinement)
Epoch 200 | Cell: [0.454 -> 0.716] | Puzzle: [0.004 -> 0.211] (Δ=+0.207)

Training Baseline (no iteration)
Epoch 200 | Cell: [0.809] | Puzzle: [0.348] (Δ=+0.000)
```

TRM's accuracy **improves with each iteration** - this is constraint propagation in action.

## When TRM Helps vs. Doesn't Help

| Condition | TRM Wins | Standard NN Wins |
|-----------|----------|------------------|
| Training data | ~1000 samples | Abundant data |
| Output space | Huge, structured | Small, independent |
| Dependencies | Outputs constrain each other | i.i.d. classification |
| Task type | Sudoku, mazes, ARC | ImageNet, sentiment |

## The Architecture

```python
# Simplified TRM forward pass
for iteration in range(n_iterations):
    # Inner refinement loop
    for _ in range(L_cycles):
        z_L = refine(z_L, z_H + x_embed)  # Update latent "thinking" state

    # Update answer
    z_H = refine(z_H, z_L)

    # Predict and supervise at each iteration (deep supervision)
    loss += compute_loss(head(z_H), target)

    # Detach for next iteration
    z_H, z_L = z_H.detach(), z_L.detach()
```

Key components:
- `z_L`: Latent reasoning state ("working memory")
- `z_H`: Answer state (current prediction)
- Deep supervision: Loss at every iteration, not just the final one
- Detach: Breaks gradient flow between iterations, enabling very deep effective depth

## Run Full Experiments (GPU Required)

For the full paper experiments (Sudoku-Extreme, Maze-Hard, ARC-AGI), use Google Colab or a machine with GPU:

```bash
# Upload colab_notebook.ipynb to Google Colab
# Or run locally with CUDA:
python pretrain.py arch=trm data_paths="[data/sudoku-extreme-1k-aug-1000]" ...
```

See the [original repository](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) for full training instructions.

## References

- **Paper**: [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871) (Jolicoeur-Martineau, 2025)
- **Original Code**: [SamsungSAILMontreal/TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels)
- **HRM Paper**: [Hierarchical Reasoning Model](https://arxiv.org/abs/2506.21734) (Wang et al., 2025)

## License

The original TRM code is from Samsung SAIL Montreal. Examples in `examples/` are MIT licensed.
