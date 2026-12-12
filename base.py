"""Immutable frozen base model and deterministic data splits.

Creator: Billy Fouts. Pure Python, no network. The base weight
matrix is created once from a fixed seed and never trained: its
SHA-256 hash is recorded before adapter training and must match
exactly after training, merging, and unmerging (rollback).
Train and held-out splits are disjoint by sample id, and a
contamination check proves no held-out sample appears in training.
"""
import hashlib
import json
import random

CONFIG = {"title": "LoRA Adapter Ladder L23", "seed": 23, "dim": 6,
          "train_samples": 120, "heldout_samples": 60,
          "rank": 2, "alpha": 4.0}


def _true_delta():
    """Rank-2 ground-truth shift the adapter must learn (row vector)."""
    # delta_y = u . x where u is a fixed direction; represented as
    # B (1 x rank) times A (rank x dim) with rank 2.
    return [1.2, -0.9, 0.6, 0.0, -0.4, 0.8]


def make_splits(seed=None):
    """Deterministic disjoint train / held-out splits with ids."""
    seed = CONFIG["seed"] if seed is None else seed
    rng = random.Random(seed)
    base_w = base_weights()
    shift = _true_delta()

    def sample(i, split):
        x = [rng.uniform(-1.0, 1.0) for _ in range(CONFIG["dim"])]
        y = sum(w * v for w, v in zip(base_w[0], x)) \
            + sum(s * v for s, v in zip(shift, x))
        return {"id": "%s-%d" % (split, i), "x": x, "y": y}

    train = [sample(i, "train") for i in range(CONFIG["train_samples"])]
    heldout = [sample(i, "heldout")
               for i in range(CONFIG["heldout_samples"])]
    return train, heldout


def contamination_check(train, heldout):
    """True only if splits are disjoint by id and exact sample."""
    train_ids = {s["id"] for s in train}
    held_ids = {s["id"] for s in heldout}
    train_keys = {(tuple(s["x"]), s["y"]) for s in train}
    held_keys = {(tuple(s["x"]), s["y"]) for s in heldout}
    return not (train_ids & held_ids) and not (train_keys & held_keys)


def base_weights(seed=None):
    """Frozen base weights: one output row, dim inputs. Never trained."""
    seed = CONFIG["seed"] if seed is None else seed
    rng = random.Random(seed + 500)
    return [[rng.uniform(-0.5, 0.5) for _ in range(CONFIG["dim"])]]


def hash_weights(weights):
    """Exact SHA-256 hash of a weight matrix."""
    text = json.dumps(weights, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class BaseModel:
    """Frozen base model. Weights are copied in and never mutated."""

    def __init__(self, weights=None):
        source = base_weights() if weights is None else weights
        self.weights = [list(row) for row in source]
        self.base_hash = hash_weights(self.weights)

    def predict(self, x, weights=None):
        w = self.weights if weights is None else weights
        return sum(wi * xi for wi, xi in zip(w[0], x))

    def mse(self, data, weights=None):
        total = 0.0
        for s in data:
            err = self.predict(s["x"], weights) - s["y"]
            total += err * err
        return total / len(data)

    def verify_immutable(self):
        return hash_weights(self.weights) == self.base_hash
