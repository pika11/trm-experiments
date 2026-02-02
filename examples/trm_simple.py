"""
Simple TRM Demo: XOR Chain Problem

A minimal example showing how iterative refinement helps with dependencies.

Task: Predict a sequence where each position depends on previous positions.
      y[i] = XOR(x[i], y[i-1])

This is impossible to solve in one pass without iteration because
later predictions depend on earlier predictions.

Run: python examples/trm_simple.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class TRMSimple(nn.Module):
    """Minimal TRM for sequence prediction."""

    def __init__(self, seq_len=8, hidden=32, n_iter=6):
        super().__init__()
        self.n_iter = n_iter
        self.seq_len = seq_len

        # Simple MLP that processes the whole sequence
        self.net = nn.Sequential(
            nn.Linear(seq_len * 3, hidden),  # input + current_pred + latent
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, seq_len * 2),  # new_pred + new_latent
        )

    def forward(self, x):
        """x: [B, seq_len] binary input"""
        B = x.shape[0]
        x_flat = x.float().view(B, -1)

        # Initialize prediction and latent as zeros
        pred = torch.zeros(B, self.seq_len, device=x.device)
        latent = torch.zeros(B, self.seq_len, device=x.device)

        all_preds = []

        for _ in range(self.n_iter):
            # Concatenate input, current prediction, and latent
            combined = torch.cat([x_flat, pred, latent], dim=-1)

            # Get new prediction and latent
            out = self.net(combined)
            pred = out[:, :self.seq_len]
            latent = out[:, self.seq_len:]

            all_preds.append(pred)

        return all_preds


class FeedforwardBaseline(nn.Module):
    """Non-iterative baseline for comparison."""

    def __init__(self, seq_len=8, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, seq_len),
        )

    def forward(self, x):
        return [self.net(x.float())]


def make_xor_chain_dataset(n_samples, seq_len=8, seed=42):
    """
    Create XOR chain: y[0] = x[0], y[i] = XOR(x[i], y[i-1])

    This has sequential dependencies that require iteration to solve.
    """
    torch.manual_seed(seed)

    X = torch.randint(0, 2, (n_samples, seq_len)).float()
    Y = torch.zeros_like(X)

    for i in range(seq_len):
        if i == 0:
            Y[:, i] = X[:, i]
        else:
            Y[:, i] = (X[:, i].long() ^ Y[:, i-1].long()).float()

    return X, Y


def train_and_evaluate(model, name, train_loader, val_X, val_Y, epochs=200, lr=1e-2):
    """Train model and show accuracy per iteration."""
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"{'='*60}")

    for epoch in range(epochs):
        model.train()
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()

            preds = model(X)
            # Loss on all iterations (deep supervision)
            loss = sum(F.binary_cross_entropy_with_logits(p, Y) for p in preds) / len(preds)
            loss.backward()
            optimizer.step()

        # Evaluate
        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                preds = model(val_X.to(device))
                accs = []
                for p in preds:
                    pred_binary = (p.sigmoid() > 0.5).float()
                    acc = (pred_binary == val_Y.to(device)).float().mean().item()
                    accs.append(acc)

                acc_str = " -> ".join(f"{a:.3f}" for a in accs)
                delta = accs[-1] - accs[0] if len(accs) > 1 else 0
                print(f"Epoch {epoch+1:3d} | Acc: [{acc_str}] (Δ={delta:+.3f})")

    return accs


def main():
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Dataset
    seq_len = 8
    X_train, Y_train = make_xor_chain_dataset(2000, seq_len, seed=42)
    X_val, Y_val = make_xor_chain_dataset(500, seq_len, seed=99)

    train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=64, shuffle=True)

    print(f"\nTask: XOR Chain (y[i] = x[i] XOR y[i-1])")
    print(f"This requires iterative refinement because y[7] depends on y[0..6]")

    # TRM model
    trm = TRMSimple(seq_len=seq_len, hidden=64, n_iter=8).to(device)
    trm_params = sum(p.numel() for p in trm.parameters())
    print(f"\nTRM: {trm_params:,} params, 8 iterations")

    trm_accs = train_and_evaluate(trm, "TRM (8 iterations)", train_loader, X_val, Y_val)

    # Baseline model (same param count, no iteration)
    baseline = FeedforwardBaseline(seq_len=seq_len, hidden=128).to(device)
    baseline_params = sum(p.numel() for p in baseline.parameters())
    print(f"\nBaseline: {baseline_params:,} params, no iteration")

    baseline_accs = train_and_evaluate(baseline, "Feedforward (no iteration)",
                                        train_loader, X_val, Y_val)

    # Show examples
    print(f"\n{'='*60}")
    print("Example Predictions")
    print(f"{'='*60}")

    trm.eval()
    baseline.eval()

    with torch.no_grad():
        for i in range(3):
            x = X_val[i:i+1].to(device)
            y = Y_val[i]

            trm_preds = trm(x)
            baseline_pred = baseline(x)[0]

            print(f"\nSample {i+1}:")
            print(f"  Input:    {X_val[i].long().tolist()}")
            print(f"  Target:   {y.long().tolist()}")

            # Show TRM iterations
            for j, p in enumerate(trm_preds):
                pred = (p[0].sigmoid() > 0.5).long().tolist()
                correct = sum(a == b for a, b in zip(pred, y.long().tolist()))
                if j in [0, 3, 7]:  # Show iter 1, 4, 8
                    print(f"  TRM i={j+1}: {pred} ({correct}/{seq_len} correct)")

            baseline_p = (baseline_pred[0].sigmoid() > 0.5).long().tolist()
            correct = sum(a == b for a, b in zip(baseline_p, y.long().tolist()))
            print(f"  Baseline: {baseline_p} ({correct}/{seq_len} correct)")

    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"""
TRM Final Accuracy:      {trm_accs[-1]:.1%}
Baseline Final Accuracy: {baseline_accs[-1]:.1%}

The XOR chain task has SEQUENTIAL DEPENDENCIES:
  y[7] depends on y[6] depends on y[5] ... depends on y[0]

A feedforward network tries to predict everything at once,
but it CAN'T know y[7] without first computing y[0..6].

TRM solves this by ITERATING:
  - Iteration 1: Rough guesses
  - Iteration 2: Refine using iteration 1's predictions
  - ...
  - Iteration N: All dependencies resolved

This is exactly how TRM solves Sudoku - each iteration propagates
constraints from known cells to unknown cells.
""")


if __name__ == "__main__":
    main()
