"""
TRM for 4x4 Mini-Sudoku

This is a scaled-down version of the paper's Sudoku experiment.
4x4 Sudoku has the same constraint structure as 9x9 but trains in minutes.

Rules:
- Each row must contain 1,2,3,4 exactly once
- Each column must contain 1,2,3,4 exactly once
- Each 2x2 box must contain 1,2,3,4 exactly once

Why TRM helps:
- Constraints propagate: knowing one cell constrains neighbors
- Iterative refinement: each pass propagates more constraints
- Small data: only 1000 puzzles, must learn the RULES not memorize

Run: python examples/trm_minisudoku.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import random


# -----------------------------------------------------------------------------
# Dataset: 4x4 Sudoku Generator
# -----------------------------------------------------------------------------

def generate_solved_sudoku():
    """Generate a valid 4x4 sudoku solution."""
    # Start with a known valid grid and shuffle
    base = [
        [1, 2, 3, 4],
        [3, 4, 1, 2],
        [2, 1, 4, 3],
        [4, 3, 2, 1],
    ]
    grid = [row[:] for row in base]

    # Shuffle rows within each band (top 2 rows, bottom 2 rows)
    if random.random() > 0.5:
        grid[0], grid[1] = grid[1], grid[0]
    if random.random() > 0.5:
        grid[2], grid[3] = grid[3], grid[2]

    # Shuffle columns within each stack
    if random.random() > 0.5:
        for row in grid:
            row[0], row[1] = row[1], row[0]
    if random.random() > 0.5:
        for row in grid:
            row[2], row[3] = row[3], row[2]

    # Shuffle bands (top half / bottom half)
    if random.random() > 0.5:
        grid[0], grid[1], grid[2], grid[3] = grid[2], grid[3], grid[0], grid[1]

    # Shuffle stacks (left half / right half)
    if random.random() > 0.5:
        for row in grid:
            row[0], row[1], row[2], row[3] = row[2], row[3], row[0], row[1]

    # Relabel digits
    perm = list(range(1, 5))
    random.shuffle(perm)
    mapping = {i+1: perm[i] for i in range(4)}
    grid = [[mapping[cell] for cell in row] for row in grid]

    return grid


def create_puzzle(solution, n_hints=6):
    """Create puzzle by masking cells. Keep n_hints visible."""
    puzzle = [[0] * 4 for _ in range(4)]
    positions = [(i, j) for i in range(4) for j in range(4)]
    random.shuffle(positions)

    for i, (r, c) in enumerate(positions):
        if i < n_hints:
            puzzle[r][c] = solution[r][c]

    return puzzle


def make_sudoku_dataset(n_samples, n_hints=6, seed=42):
    """Generate sudoku puzzles and solutions."""
    random.seed(seed)

    puzzles = []
    solutions = []

    for _ in range(n_samples):
        sol = generate_solved_sudoku()
        puz = create_puzzle(sol, n_hints)

        # Flatten to 16 values (0 = empty, 1-4 = digits)
        puzzles.append([cell for row in puz for cell in row])
        solutions.append([cell for row in sol for cell in row])

    return torch.tensor(puzzles), torch.tensor(solutions)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class TRMSudoku(nn.Module):
    """
    TRM for 4x4 Sudoku.

    Architecture mirrors the paper:
    - Embed each cell (16 cells, each can be 0-4)
    - z_L: latent reasoning state
    - z_H: answer state
    - Iteratively refine using constraint propagation
    """

    def __init__(self, hidden=64, H_cycles=4, L_cycles=4, n_layers=2):
        super().__init__()
        self.hidden = hidden
        self.H_cycles = H_cycles
        self.L_cycles = L_cycles
        self.n_cells = 16
        self.n_classes = 4  # digits 1-4

        # Embed input (0=empty, 1-4=digits)
        self.embed = nn.Embedding(5, hidden)

        # Position encoding (which cell)
        self.pos_embed = nn.Parameter(torch.randn(16, hidden) * 0.02)

        # Constraint encoding: which row, col, box does each cell belong to
        # This helps the model learn constraint structure
        self.row_embed = nn.Embedding(4, hidden // 4)
        self.col_embed = nn.Embedding(4, hidden // 4)
        self.box_embed = nn.Embedding(4, hidden // 4)

        # Initial states
        self.z_H_init = nn.Parameter(torch.randn(16, hidden) * 0.02)
        self.z_L_init = nn.Parameter(torch.randn(16, hidden) * 0.02)

        # Refinement layers
        self.refine = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden * 2),
                nn.SiLU(),
                nn.Linear(hidden * 2, hidden),
                RMSNorm(hidden),
            ) for _ in range(n_layers)
        ])

        # Cross-cell mixing (constraint propagation)
        self.mixer = nn.Sequential(
            nn.Linear(16 * hidden, hidden * 4),
            nn.SiLU(),
            nn.Linear(hidden * 4, 16 * hidden),
        )

        # Output: predict digit for each cell
        self.head = nn.Linear(hidden, 4)  # 4 classes (1,2,3,4)

    def _get_constraint_embed(self, device):
        """Get embeddings encoding which constraints each cell belongs to."""
        # Cell indices: 0-15 for 4x4 grid
        rows = (torch.arange(16) // 4).to(device)
        cols = (torch.arange(16) % 4).to(device)
        boxes = ((rows // 2) * 2 + (cols // 2)).to(device)

        row_e = self.row_embed(rows)
        col_e = self.col_embed(cols)
        box_e = self.box_embed(boxes)

        # Pad to match hidden size
        pad_size = self.hidden - 3 * (self.hidden // 4)
        if pad_size > 0:
            padding = torch.zeros(16, pad_size, device=device)
            return torch.cat([row_e, col_e, box_e, padding], dim=-1)
        return torch.cat([row_e, col_e, box_e], dim=-1)

    def _refine_step(self, z, injection):
        """Refine with cross-cell constraint propagation."""
        B, N, D = z.shape
        z = z + injection

        # Per-cell processing
        for layer in self.refine:
            z = z + layer(z)

        # Cross-cell mixing (propagate constraints)
        z_flat = z.view(B, -1)
        z_mixed = self.mixer(z_flat).view(B, N, D)
        z = z + 0.1 * z_mixed

        return z

    def forward(self, x, return_all=True):
        """
        x: [B, 16] puzzle input (0=empty, 1-4=digit)
        """
        B = x.shape[0]
        device = x.device

        # Embed input
        x_embed = self.embed(x)  # [B, 16, H]
        x_embed = x_embed + self.pos_embed.unsqueeze(0).to(device)

        # Add constraint structure
        constraint_embed = self._get_constraint_embed(device).unsqueeze(0)
        x_embed = x_embed + constraint_embed

        # Initialize states
        z_H = self.z_H_init.unsqueeze(0).expand(B, -1, -1).clone().to(device)
        z_L = self.z_L_init.unsqueeze(0).expand(B, -1, -1).clone().to(device)

        outputs = []

        for h in range(self.H_cycles):
            # Inner refinement (constraint propagation)
            for l in range(self.L_cycles):
                z_L = self._refine_step(z_L, z_H + x_embed)

            # Update answer
            z_H = self._refine_step(z_H, z_L)

            # Predict
            logits = self.head(z_H)  # [B, 16, 4]
            outputs.append(logits)

            # Detach for next supervision step
            z_H = z_H.detach()
            z_L = z_L.detach()

        return outputs if return_all else outputs[-1]


class BaselineMLP(nn.Module):
    """Non-iterative baseline."""

    def __init__(self, hidden=128):
        super().__init__()
        self.embed = nn.Embedding(5, 32)
        self.net = nn.Sequential(
            nn.Linear(16 * 32, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 16 * 4),
        )

    def forward(self, x, return_all=True):
        B = x.shape[0]
        x = self.embed(x).view(B, -1)
        out = self.net(x).view(B, 16, 4)
        return [out]


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def compute_metrics(logits, targets, inputs):
    """Compute accuracy metrics."""
    preds = logits.argmax(dim=-1) + 1  # Convert to 1-4
    targets_adj = targets  # Already 1-4

    # Mask for cells that need prediction (input was 0)
    mask = (inputs == 0)

    # Cell accuracy (on masked cells only)
    correct = (preds == targets_adj) | ~mask
    cell_acc = correct[mask].float().mean() if mask.any() else torch.tensor(1.0)

    # Puzzle accuracy (all cells correct)
    puzzle_acc = correct.all(dim=-1).float().mean()

    return cell_acc.item(), puzzle_acc.item()


def train(model, train_loader, val_loader, epochs=200, lr=3e-3, device="cpu"):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    n_iter = model.H_cycles if hasattr(model, 'H_cycles') else 1

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()

            outputs = model(X)

            # Deep supervision loss
            loss = 0
            for i, logits in enumerate(outputs):
                weight = (i + 1) / len(outputs)
                # Target is 1-4, need 0-3 for cross entropy
                loss += weight * F.cross_entropy(
                    logits.view(-1, 4),
                    (Y - 1).view(-1)
                )
            loss /= sum((i + 1) / len(outputs) for i in range(len(outputs)))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Validation
        if (epoch + 1) % 20 == 0:
            model.eval()
            accs_per_iter = [[] for _ in range(n_iter)]
            puzzle_accs = [[] for _ in range(n_iter)]

            with torch.no_grad():
                for X, Y in val_loader:
                    X, Y = X.to(device), Y.to(device)
                    outputs = model(X)

                    for i, logits in enumerate(outputs):
                        cell_acc, puz_acc = compute_metrics(logits, Y, X)
                        accs_per_iter[i].append(cell_acc)
                        puzzle_accs[i].append(puz_acc)

            avg_cell = [sum(a)/len(a) for a in accs_per_iter]
            avg_puz = [sum(a)/len(a) for a in puzzle_accs]

            cell_str = " -> ".join(f"{a:.3f}" for a in avg_cell)
            puz_str = " -> ".join(f"{a:.3f}" for a in avg_puz)
            delta = avg_puz[-1] - avg_puz[0] if len(avg_puz) > 1 else 0

            print(f"Epoch {epoch+1:3d} | Cell: [{cell_str}] | Puzzle: [{puz_str}] (Δ={delta:+.3f})")

    return model


def demonstrate(model, X, Y, device="cpu"):
    """Show iterative refinement on examples."""
    model.eval()
    X_dev = X.to(device)

    with torch.no_grad():
        outputs = model(X_dev)

    print("\n" + "=" * 70)
    print("EXAMPLES: Watching TRM solve Mini-Sudoku")
    print("=" * 70)

    for idx in range(min(3, X.shape[0])):
        puzzle = X[idx].reshape(4, 4)
        solution = Y[idx].reshape(4, 4)

        print(f"\nPuzzle {idx + 1}:")
        print("  Input:    ", end="")
        for r in range(4):
            row_str = " ".join(str(x.item()) if x > 0 else "." for x in puzzle[r])
            print(f"[{row_str}]", end=" ")
        print()

        print("  Solution: ", end="")
        for r in range(4):
            row_str = " ".join(str(x.item()) for x in solution[r])
            print(f"[{row_str}]", end=" ")
        print()

        for i, logits in enumerate(outputs):
            preds = (logits[idx].argmax(dim=-1) + 1).cpu()
            preds = preds.reshape(4, 4)

            # Count correct predictions on empty cells
            mask = (puzzle == 0)
            correct = ((preds == solution) | ~mask).all().item()
            n_correct = ((preds == solution) & mask).sum().item()
            n_total = mask.sum().item()

            if i == 0 or i == len(outputs) - 1:
                print(f"  Iter {i+1}:   ", end="")
                for r in range(4):
                    row_str = " ".join(str(x.item()) for x in preds[r])
                    print(f"[{row_str}]", end=" ")
                status = "✓" if correct else f"({n_correct}/{n_total})"
                print(status)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Dataset: only 1000 training puzzles (like the paper)
    print("\nGenerating 4x4 Sudoku puzzles...")
    X_train, Y_train = make_sudoku_dataset(1000, n_hints=6, seed=42)
    X_val, Y_val = make_sudoku_dataset(200, n_hints=6, seed=99)

    train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=64)

    print(f"Train: {len(X_train)} puzzles, Val: {len(X_val)} puzzles")
    print(f"Each puzzle: 6 hints given, 10 cells to predict")

    # TRM Model
    print("\n" + "=" * 70)
    print("Training TRM (iterative refinement)")
    print("=" * 70)

    trm = TRMSudoku(hidden=48, H_cycles=5, L_cycles=3, n_layers=2)
    trm_params = sum(p.numel() for p in trm.parameters())
    print(f"Parameters: {trm_params:,} ({trm_params/1000:.1f}K)")

    trm = train(trm, train_loader, val_loader, epochs=200, lr=5e-3, device=device)

    # Baseline Model
    print("\n" + "=" * 70)
    print("Training Baseline (no iteration)")
    print("=" * 70)

    baseline = BaselineMLP(hidden=128)
    baseline_params = sum(p.numel() for p in baseline.parameters())
    print(f"Parameters: {baseline_params:,} ({baseline_params/1000:.1f}K)")

    baseline = train(baseline, train_loader, val_loader, epochs=200, lr=5e-3, device=device)

    # Demonstrate
    demonstrate(trm, X_val[:5], Y_val[:5], device=device)

    print("\n" + "=" * 70)
    print("WHY TRM WORKS FOR SUDOKU")
    print("=" * 70)
    print("""
Sudoku has CONSTRAINT PROPAGATION:
- If cell (0,0) = 1, then (0,1), (0,2), (0,3) cannot be 1
- If cell (0,0) = 1, then (1,0), (2,0), (3,0) cannot be 1
- If cell (0,0) = 1, then the 2x2 box neighbors cannot be 1

A feedforward network must learn ALL these constraints in ONE pass.
With limited data (1000 puzzles), it can't memorize all patterns.

TRM iterates:
- Iter 1: Make initial guesses based on local constraints
- Iter 2: Propagate constraints from iter 1 guesses
- Iter 3: Refine based on propagated constraints
- ...
- Iter N: All constraints satisfied

This is the same reason TRM beats LLMs on ARC-AGI:
ITERATIVE CONSTRAINT PROPAGATION with a TINY model.
""")
