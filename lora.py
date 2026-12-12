"""Low-rank LoRA adapter: delta = (alpha / rank) * B @ A.

Creator: Billy Fouts. Pure Python, no network. Only the small
A (rank x dim) and B (1 x rank) matrices are trainable; the frozen
base weights are never touched. B starts at zero, so a fresh
adapter changes nothing (delta is exactly zero) until trained.
"""
import random

from base import CONFIG


class LoRAAdapter:
    """Trainable low-rank adapter over a frozen base model."""

    def __init__(self, dim=None, rank=None, alpha=None, seed=None):
        self.dim = CONFIG["dim"] if dim is None else dim
        self.rank = CONFIG["rank"] if rank is None else rank
        self.alpha = CONFIG["alpha"] if alpha is None else alpha
        seed = CONFIG["seed"] if seed is None else seed
        rng = random.Random(seed + 900)
        # A random small, B zero: initial delta is exactly zero.
        self.A = [[rng.uniform(-0.1, 0.1) for _ in range(self.dim)]
                  for _ in range(self.rank)]
        self.B = [[0.0] * self.rank]

    @property
    def scaling(self):
        return self.alpha / self.rank

    def trainable_params(self):
        return self.rank * self.dim + self.rank

    def delta(self):
        """Effective weight delta row: scaling * B @ A."""
        row = []
        for j in range(self.dim):
            total = 0.0
            for k in range(self.rank):
                total += self.B[0][k] * self.A[k][j]
            row.append(self.scaling * total)
        return [row]

    def forward_delta(self, x):
        """Adapter contribution to the prediction for input x."""
        hidden = [sum(a * xi for a, xi in zip(row, x)) for row in self.A]
        return self.scaling * sum(b * h for b, h in zip(self.B[0], hidden))

    def gradients(self, x, err):
        """Exact gradients of squared error w.r.t. A and B.

        err is (prediction - y); loss is err**2, so dL/dpred = 2*err.
        """
        hidden = [sum(a * xi for a, xi in zip(row, x)) for row in self.A]
        d_pred = 2.0 * err
        grad_b = [[d_pred * self.scaling * h for h in hidden]]
        grad_a = [[d_pred * self.scaling * self.B[0][k] * xi for xi in x]
                  for k in range(self.rank)]
        return grad_a, grad_b

    def apply_gradients(self, grad_a, grad_b, lr):
        for k in range(self.rank):
            for j in range(self.dim):
                self.A[k][j] -= lr * grad_a[k][j]
            self.B[0][k] -= lr * grad_b[0][k]

