"""Train only the LoRA adapter; base stays frozen and immutable.

Creator: Billy Fouts. Pure Python, no network. Training updates
only A and B on the train split. Held-out data is never trained on
(contamination check first), and held-out MSE must improve versus
the frozen base alone. Run `python3 train_adapter.py` for the
JSON demo with before/after held-out metrics and hash evidence.
"""
import json

from base import BaseModel, contamination_check, hash_weights, make_splits
from lora import LoRAAdapter
from merge import merge_unmerge_roundtrip, merge_weights

TRAIN_CONFIG = {"epochs": 300, "lr": 0.05}


def train_adapter(epochs=None, lr=None):
    """Train the adapter on the train split; return full evidence."""
    epochs = TRAIN_CONFIG["epochs"] if epochs is None else epochs
    lr = TRAIN_CONFIG["lr"] if lr is None else lr
    train, heldout = make_splits()
    if not contamination_check(train, heldout):
        raise ValueError("contamination: held-out data in train split")
    base = BaseModel()
    base_hash_before = base.base_hash
    adapter = LoRAAdapter()
    heldout_before = base.mse(heldout)
    train_before = base.mse(train)
    for _ in range(epochs):
        grad_a = [[0.0] * adapter.dim for _ in range(adapter.rank)]
        grad_b = [[0.0] * adapter.rank]
        for s in train:
            pred = base.predict(s["x"]) + adapter.forward_delta(s["x"])
            ga, gb = adapter.gradients(s["x"], pred - s["y"])
            for k in range(adapter.rank):
                for j in range(adapter.dim):
                    grad_a[k][j] += ga[k][j] / len(train)
                grad_b[0][k] += gb[0][k] / len(train)
        adapter.apply_gradients(grad_a, grad_b, lr)
    merged = merge_weights(base.weights, adapter)
    return {
        "base": base,
        "adapter": adapter,
        "merged_weights": merged,
        "base_hash_before": base_hash_before,
        "base_hash_after": hash_weights(base.weights),
        "base_immutable": base.verify_immutable()
        and hash_weights(base.weights) == base_hash_before,
        "contamination_clean": contamination_check(train, heldout),
        "train_mse_before": train_before,
        "train_mse_after": base.mse(train, merged),
        "heldout_mse_before": heldout_before,
        "heldout_mse_after": base.mse(heldout, merged),
        "heldout_improved": base.mse(heldout, merged) < heldout_before,
        "merge_unmerge_exact": merge_unmerge_roundtrip(
            base.weights, adapter, base_hash_before),
        "trainable_params": adapter.trainable_params(),
        "rank": adapter.rank,
        "alpha": adapter.alpha,
    }


def demo():
    result = train_adapter()
    return {
        "rank": result["rank"],
        "alpha": result["alpha"],
        "trainable_params": result["trainable_params"],
        "base_immutable": result["base_immutable"],
        "base_hash_before": result["base_hash_before"],
        "base_hash_after": result["base_hash_after"],
        "contamination_clean": result["contamination_clean"],
        "train_mse_before": result["train_mse_before"],
        "train_mse_after": result["train_mse_after"],
        "heldout_mse_before": result["heldout_mse_before"],
        "heldout_mse_after": result["heldout_mse_after"],
        "heldout_improved": result["heldout_improved"],
        "merge_unmerge_exact": result["merge_unmerge_exact"],
        "network": "none",
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, sort_keys=True))
