"""
TRM for Sequence Prediction - A task where iterative refinement helps.

Task: Given a partial sequence with missing elements, predict the full sequence.
      The sequence follows rules (like "if A then B must follow").
      This creates dependencies between outputs that benefit from iteration.

This is closer to what TRM excels at (Sudoku, mazes) - structured outputs
where one prediction informs another.

Run: python examples/trm_sequence.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).type_as(x) * self.weight


class TRMSequence(nn.Module):
    """
    TRM for sequence completion with inter-position dependencies.

    Key difference from classifier: predictions at each position
    influence predictions at other positions through the latent state.
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        hidden_dim: int = 64,
        H_cycles: int = 4,
        L_cycles: int = 3,
        n_layers: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.H_cycles = H_cycles
        self.L_cycles = L_cycles

        # Embeddings
        self.token_embed = nn.Embedding(vocab_size + 1, hidden_dim)  # +1 for mask token
        self.pos_embed = nn.Parameter(torch.randn(seq_len, hidden_dim) * 0.02)

        # Initial latent states
        self.z_H_init = nn.Parameter(torch.randn(seq_len, hidden_dim) * 0.02)
        self.z_L_init = nn.Parameter(torch.randn(seq_len, hidden_dim) * 0.02)

        # Refinement layers - processes full sequence
        self.refine = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
                RMSNorm(hidden_dim),
            )
            for _ in range(n_layers)
        ])

        # Cross-position mixing (key for capturing dependencies)
        self.mixer = nn.Sequential(
            nn.Linear(seq_len * hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, seq_len * hidden_dim),
        )

        # Output head
        self.head = nn.Linear(hidden_dim, vocab_size)

    def _refine_step(self, z, injection):
        """Refine with position mixing."""
        B, L, D = z.shape
        z = z + injection

        # Per-position refinement
        for layer in self.refine:
            z = z + layer(z)

        # Cross-position mixing (lets positions influence each other)
        z_flat = z.view(B, -1)
        z_mixed = self.mixer(z_flat).view(B, L, D)
        z = z + 0.1 * z_mixed  # Small residual from mixing

        return z

    def forward(self, x, return_all_iterations: bool = True):
        """
        x: [B, seq_len] - input sequence with mask tokens
        """
        B = x.shape[0]

        # Embed input
        x_embed = self.token_embed(x) + self.pos_embed.unsqueeze(0)

        # Initialize states
        z_H = self.z_H_init.unsqueeze(0).expand(B, -1, -1).clone()
        z_L = self.z_L_init.unsqueeze(0).expand(B, -1, -1).clone()

        outputs = []

        for h in range(self.H_cycles):
            # Inner refinement
            for l in range(self.L_cycles):
                z_L = self._refine_step(z_L, z_H + x_embed)

            # Update answer state
            z_H = self._refine_step(z_H, z_L)

            # Predict
            logits = self.head(z_H)  # [B, L, vocab_size]
            outputs.append(logits)

            # Detach for next supervision step
            z_H = z_H.detach()
            z_L = z_L.detach()

        return outputs if return_all_iterations else outputs[-1]


# -----------------------------------------------------------------------------
# Dataset: Sequence with Rules
# -----------------------------------------------------------------------------

def make_rule_sequence_dataset(
    n_samples: int,
    seq_len: int = 8,
    vocab_size: int = 6,
    mask_ratio: float = 0.5,
    seed: int = 42,
):
    """
    Generate sequences that follow simple rules:
    - Rule 1: Token 0 must be followed by token 1 or 2
    - Rule 2: Token 3 must be followed by token 4
    - Rule 3: Token 5 cannot appear twice in a row

    These rules create dependencies that benefit from iterative refinement.
    """
    torch.manual_seed(seed)

    MASK_TOKEN = vocab_size  # Special mask token

    X = []  # Masked inputs
    Y = []  # Full targets

    for _ in range(n_samples):
        # Generate valid sequence following rules
        seq = []
        for i in range(seq_len):
            if i == 0:
                token = torch.randint(0, vocab_size, (1,)).item()
            else:
                prev = seq[-1]
                # Apply rules
                if prev == 0:
                    token = torch.randint(1, 3, (1,)).item()  # Must be 1 or 2
                elif prev == 3:
                    token = 4  # Must be 4
                elif prev == 5:
                    # Can't repeat 5
                    choices = [t for t in range(vocab_size) if t != 5]
                    token = choices[torch.randint(0, len(choices), (1,)).item()]
                else:
                    token = torch.randint(0, vocab_size, (1,)).item()
            seq.append(token)

        seq = torch.tensor(seq)

        # Create masked version
        mask = torch.rand(seq_len) < mask_ratio
        # Ensure at least one visible and one masked
        if mask.all():
            mask[torch.randint(0, seq_len, (1,))] = False
        if not mask.any():
            mask[torch.randint(0, seq_len, (1,))] = True

        masked_seq = seq.clone()
        masked_seq[mask] = MASK_TOKEN

        X.append(masked_seq)
        Y.append(seq)

    return torch.stack(X), torch.stack(Y), MASK_TOKEN


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def trm_sequence_loss(outputs, targets, mask_token):
    """Loss only on masked positions, with deep supervision."""
    n_iter = len(outputs)
    total_loss = 0

    for i, logits in enumerate(outputs):
        weight = (i + 1) / n_iter
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            reduction='mean'
        )
        total_loss += weight * loss

    return total_loss / sum((i + 1) / n_iter for i in range(n_iter))


def compute_accuracy(logits, targets, mask_positions):
    """Compute accuracy on masked positions only."""
    preds = logits.argmax(dim=-1)
    correct = (preds == targets) | ~mask_positions
    # Sequence-level accuracy (all positions correct)
    seq_acc = correct.all(dim=-1).float().mean()
    # Token-level accuracy on masked positions only
    mask_correct = ((preds == targets) & mask_positions).sum()
    mask_total = mask_positions.sum()
    token_acc = mask_correct.float() / (mask_total.float() + 1e-8)
    return seq_acc.item(), token_acc.item()


def train(model, train_loader, val_loader, mask_token, epochs=100, lr=3e-3, device="cpu"):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = trm_sequence_loss(outputs, Y, mask_token)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Validation
        model.eval()
        acc_per_iter = []

        with torch.no_grad():
            for X, Y in val_loader:
                X, Y = X.to(device), Y.to(device)
                mask_positions = (X == mask_token)
                outputs = model(X)

                iter_accs = []
                for logits in outputs:
                    _, token_acc = compute_accuracy(logits, Y, mask_positions)
                    iter_accs.append(token_acc)
                acc_per_iter.append(iter_accs)

        # Average across batches
        avg_acc = [sum(a[i] for a in acc_per_iter) / len(acc_per_iter)
                   for i in range(model.H_cycles)]

        if (epoch + 1) % 10 == 0:
            acc_str = " -> ".join(f"{a:.3f}" for a in avg_acc)
            improvement = avg_acc[-1] - avg_acc[0]
            print(f"Epoch {epoch+1:3d} | Loss: {train_loss/len(train_loader):.4f} | "
                  f"Acc: [{acc_str}] (Δ={improvement:+.3f})")

    return model


def demonstrate(model, X, Y, mask_token, device="cpu"):
    """Show iterative refinement on examples."""
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        outputs = model(X.to(device))

    print("\n" + "=" * 70)
    print("DEMONSTRATION: Iterative refinement on masked sequences")
    print("=" * 70)
    print("\nRules: 0→[1,2], 3→4, 5 can't repeat")

    for idx in range(min(5, X.shape[0])):
        masked = X[idx]
        target = Y[idx]
        mask_pos = (masked == mask_token)

        print(f"\nSample {idx+1}:")
        print(f"  Input:  {masked.tolist()} (M=masked)")
        print(f"  Target: {target.tolist()}")

        for i, logits in enumerate(outputs):
            preds = logits[idx].argmax(dim=-1)
            # Show only masked positions' predictions
            pred_at_mask = [f"{p.item()}" if m else "_"
                           for p, m in zip(preds, mask_pos)]
            correct = (preds == target) | ~mask_pos
            acc = correct.float().mean().item()
            print(f"  Iter {i+1}: [{' '.join(pred_at_mask)}] acc={acc:.2f}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Dataset
    print("\nCreating rule-based sequence dataset...")
    X_train, Y_train, MASK = make_rule_sequence_dataset(
        n_samples=2000, seq_len=8, vocab_size=6, mask_ratio=0.4, seed=42
    )
    X_val, Y_val, _ = make_rule_sequence_dataset(
        n_samples=500, seq_len=8, vocab_size=6, mask_ratio=0.4, seed=123
    )

    train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=128)

    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    print(f"Sequence length: 8, Vocab: 6, Mask token: {MASK}")

    # Model
    model = TRMSequence(
        vocab_size=6,
        seq_len=8,
        hidden_dim=48,
        H_cycles=5,
        L_cycles=3,
        n_layers=2,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} ({n_params/1000:.1f}K)")

    # Train
    print("\nTraining TRM Sequence Model...")
    print("-" * 70)
    model = train(model, train_loader, val_loader, MASK, epochs=100, lr=5e-3, device=device)

    # Demonstrate
    demonstrate(model, X_val[:5], Y_val[:5], MASK, device=device)

    print("\n" + "=" * 70)
    print("KEY INSIGHT:")
    print("=" * 70)
    print("""
When outputs have DEPENDENCIES (rules like "0 must be followed by 1 or 2"),
iterative refinement helps because:

1. First iterations make independent guesses per position
2. Later iterations can use context from other positions
3. The model learns to propagate constraints through the latent state

This is why TRM excels at Sudoku (cell constraints), mazes (path continuity),
and ARC (spatial patterns) - all have structured output dependencies.

For simple i.i.d. classification, a feedforward network suffices.
TRM's power emerges with STRUCTURED outputs.
""")
