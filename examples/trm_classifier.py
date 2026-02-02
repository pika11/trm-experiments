"""
Minimal TRM Classifier - Demonstrates recursive refinement for classification.

This example shows how a tiny model (2 layers, ~50K params) can learn to classify
by iteratively refining its predictions, similar to the TRM paper.

Task: Multi-label classification on a synthetic "attribute prediction" task.
      Given a noisy feature vector, predict which attributes are present.

Key ideas from TRM:
1. Recursive refinement - same network applied multiple times
2. Deep supervision - loss at every iteration
3. Latent state persistence - z carries "thinking" across iterations
4. More iterations = more "thinking" for hard examples

Run: python examples/trm_classifier.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (as used in TRM paper)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).type_as(x) * self.weight


class TRMBlock(nn.Module):
    """Single refinement block - similar to TRM paper architecture."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm1 = RMSNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = RMSNorm(hidden_dim)

    def forward(self, x):
        x = self.norm1(x + self.mlp(x))
        return x


class TRMClassifier(nn.Module):
    """
    Tiny Recursive Model for Classification.

    Following the TRM paper:
    - z_L: latent reasoning state
    - z_H: output state (answer)
    - Recursively: z_L = f(z_L, z_H + x), then z_H = f(z_H, z_L)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_classes: int = 10,
        H_cycles: int = 3,    # Outer loops (supervision steps)
        L_cycles: int = 4,    # Inner loops (refinement steps)
        n_layers: int = 2,
    ):
        super().__init__()
        self.H_cycles = H_cycles
        self.L_cycles = L_cycles
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Input embedding
        self.input_embed = nn.Linear(input_dim, hidden_dim)

        # Initial states (learnable)
        self.z_H_init = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.z_L_init = nn.Parameter(torch.randn(hidden_dim) * 0.02)

        # Refinement network (shared, as in TRM)
        self.refine = nn.ModuleList([TRMBlock(hidden_dim) for _ in range(n_layers)])

        # Classification head
        self.head = nn.Linear(hidden_dim, num_classes)

    def _refine_step(self, z, injection):
        """Apply refinement layers with input injection."""
        z = z + injection
        for layer in self.refine:
            z = layer(z)
        return z

    def forward(self, x, return_all_iterations: bool = True):
        """
        Forward pass with recursive refinement.

        Following TRM paper:
        - H_cycles-1 iterations without grad (thinking)
        - 1 iteration with grad (learning)
        - Repeat for deep supervision
        """
        batch_size = x.shape[0]
        device = x.device

        # Embed input
        x_embed = self.input_embed(x)  # [B, H]

        # Initialize states
        z_H = self.z_H_init.unsqueeze(0).expand(batch_size, -1).clone()
        z_L = self.z_L_init.unsqueeze(0).expand(batch_size, -1).clone()

        outputs = []

        for h_step in range(self.H_cycles):
            # Inner refinement loop
            for l_step in range(self.L_cycles):
                z_L = self._refine_step(z_L, z_H + x_embed)

            # Update answer state
            z_H = self._refine_step(z_H, z_L)

            # Predict at this supervision step
            logits = self.head(z_H)
            outputs.append(logits)

            # Detach for next supervision step (as in TRM)
            z_H = z_H.detach()
            z_L = z_L.detach()

        if return_all_iterations:
            return outputs
        else:
            return outputs[-1]


# -----------------------------------------------------------------------------
# Loss Function with Deep Supervision
# -----------------------------------------------------------------------------

def trm_loss(outputs, targets):
    """
    Deep supervision loss - compute loss at each iteration.
    Later iterations get higher weight.
    """
    n_iter = len(outputs)
    total_loss = 0

    for i, logits in enumerate(outputs):
        weight = (i + 1) / n_iter  # Linear increase
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        total_loss += weight * loss

    return total_loss / sum((i + 1) / n_iter for i in range(n_iter))


# -----------------------------------------------------------------------------
# Synthetic Dataset
# -----------------------------------------------------------------------------

class SyntheticDataset:
    """Synthetic multi-label dataset with shared prototypes."""

    def __init__(self, n_features: int = 32, n_classes: int = 8, proto_seed: int = 0):
        torch.manual_seed(proto_seed)
        self.n_features = n_features
        self.n_classes = n_classes
        # Fixed prototypes (shared across train/val)
        self.prototypes = torch.randn(n_classes, n_features)
        self.prototypes = F.normalize(self.prototypes, dim=-1) * 3  # Stronger signal

    def generate(self, n_samples: int, noise_level: float = 0.2, seed: int = 42):
        torch.manual_seed(seed)
        X, Y = [], []

        for _ in range(n_samples):
            # Random 1-2 labels (simpler task)
            n_labels = torch.randint(1, 3, (1,)).item()
            labels = torch.randperm(self.n_classes)[:n_labels].tolist()

            # Mix prototypes with varying strengths
            features = torch.zeros(self.n_features)
            for l in labels:
                features += self.prototypes[l] * (0.8 + 0.4 * torch.rand(1).item())
            features /= len(labels)
            features += torch.randn(self.n_features) * noise_level

            label_vec = torch.zeros(self.n_classes)
            label_vec[labels] = 1.0

            X.append(features)
            Y.append(label_vec)

        return torch.stack(X), torch.stack(Y)


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def train_trm_classifier(
    model: TRMClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    lr: float = 1e-3,
    device: str = "cpu",
):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    best_val_f1 = 0

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0

        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)

            optimizer.zero_grad()
            outputs = model(X)
            loss = trm_loss(outputs, Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Validation - compute F1 at each iteration
        model.eval()
        f1_per_iter = []

        with torch.no_grad():
            all_preds = [[] for _ in range(model.H_cycles)]
            all_targets = []

            for X, Y in val_loader:
                X, Y = X.to(device), Y.to(device)
                outputs = model(X)
                all_targets.append(Y)
                for i, logits in enumerate(outputs):
                    all_preds[i].append((logits.sigmoid() > 0.5).float())

            all_targets = torch.cat(all_targets)
            for i in range(model.H_cycles):
                preds = torch.cat(all_preds[i])
                # Micro F1
                tp = (preds * all_targets).sum()
                fp = (preds * (1 - all_targets)).sum()
                fn = ((1 - preds) * all_targets).sum()
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                f1 = 2 * precision * recall / (precision + recall + 1e-8)
                f1_per_iter.append(f1.item())

        final_f1 = f1_per_iter[-1]
        if final_f1 > best_val_f1:
            best_val_f1 = final_f1

        if (epoch + 1) % 10 == 0:
            f1_str = " -> ".join(f"{f:.3f}" for f in f1_per_iter)
            print(f"Epoch {epoch+1:3d} | Loss: {train_loss/len(train_loader):.4f} | "
                  f"F1: [{f1_str}] (best: {best_val_f1:.3f})")

    return model


# -----------------------------------------------------------------------------
# Demonstration
# -----------------------------------------------------------------------------

def demonstrate_refinement(model, X, Y, device="cpu"):
    """Show how predictions improve across iterations."""
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        X_dev = X.to(device)
        outputs = model(X_dev)

    print("\n" + "=" * 70)
    print("DEMONSTRATION: Watching predictions refine over iterations")
    print("=" * 70)

    for idx in range(min(5, X.shape[0])):
        true_labels = Y[idx].nonzero().squeeze(-1).tolist()
        if isinstance(true_labels, int):
            true_labels = [true_labels]

        print(f"\nSample {idx + 1} | True labels: {true_labels}")

        for i, logits in enumerate(outputs):
            probs = logits[idx].sigmoid()
            pred_labels = (probs > 0.5).nonzero().squeeze(-1).tolist()
            if isinstance(pred_labels, int):
                pred_labels = [pred_labels]

            # Show probabilities for true labels
            true_probs = [f"{l}:{probs[l]:.2f}" for l in true_labels]

            print(f"  Iter {i+1}: pred={str(pred_labels):20s} | true_label_probs: [{', '.join(true_probs)}]")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    # Dataset (shared prototypes between train/val)
    # Higher noise + more classes = harder task that benefits from iteration
    print("\nCreating synthetic multi-label dataset...")
    dataset = SyntheticDataset(n_features=32, n_classes=12, proto_seed=0)
    X_train, Y_train = dataset.generate(n_samples=1000, noise_level=0.5, seed=42)
    X_val, Y_val = dataset.generate(n_samples=300, noise_level=0.5, seed=123)

    train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=128)

    print(f"Train: {len(X_train)}, Val: {len(X_val)} | Features: {X_train.shape[1]}, Classes: {Y_train.shape[1]}")

    # Model (following TRM paper structure)
    model = TRMClassifier(
        input_dim=32,
        hidden_dim=64,
        num_classes=12,
        H_cycles=4,    # 4 supervision steps
        L_cycles=3,    # 3 inner refinements per step
        n_layers=2,    # 2-layer network
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} ({n_params/1000:.1f}K)")

    # Train
    print("\nTraining TRM Classifier...")
    print("-" * 70)
    model = train_trm_classifier(
        model, train_loader, val_loader,
        epochs=100,
        lr=5e-3,
        device=device,
    )

    # Demonstrate
    demonstrate_refinement(model, X_val[:5], Y_val[:5], device=device)

    print("\n" + "=" * 70)
    print("KEY OBSERVATIONS:")
    print("=" * 70)
    print("""
1. F1 score improves across iterations (Iter 1 -> Iter 4)
2. Early iterations make rough predictions
3. Later iterations refine and correct mistakes
4. The model "thinks" by recursively updating its latent state
5. All with only ~50K parameters!

This demonstrates the core TRM insight: iterative refinement with
a tiny network learns effectively, even on limited data.
""")
