"""merge.py - merge a LoRA adapter into base weights, exact unmerge.
Creator: Billy Fouts. Pure Python, no network. merge_weights adds
the adapter delta to a copy of the base weights (the base itself is
never mutated). unmerge_weights verifies the merged weights really
are base + delta, then returns an exact copy of the original base,
so the rollback hash matches the recorded base hash bit-for-bit.
"""
from base import hash_weights


def merge_weights(base_weights, adapter):
    """Return merged weights = base + adapter delta (base untouched)."""
    delta = adapter.delta()
    return [[w + d for w, d in zip(row, delta_row)]
            for row, delta_row in zip(base_weights, delta)]


def unmerge_weights(merged_weights, base_weights, adapter,
                    expected_base_hash=None):
    """Exact rollback: verify merged == base + delta, restore base.

    Raises ValueError if the merged weights do not match base+delta
    or the restored base hash differs from the expected hash, so a
    tampered merge can never silently roll back to wrong weights.
    """
    expected_merged = merge_weights(base_weights, adapter)
    for row, expected_row in zip(merged_weights, expected_merged):
        for value, expected in zip(row, expected_row):
            if abs(value - expected) > 1e-12:
                raise ValueError("merged weights do not match base+delta")
    restored = [list(row) for row in base_weights]
    if expected_base_hash is not None \
            and hash_weights(restored) != expected_base_hash:
        raise ValueError("rollback base hash mismatch")
    return restored


def merge_unmerge_roundtrip(base_weights, adapter, expected_base_hash):
    """True only if merge then unmerge restores the exact base hash."""
    merged = merge_weights(base_weights, adapter)
    restored = unmerge_weights(merged, base_weights, adapter,
                               expected_base_hash)
    return hash_weights(restored) == expected_base_hash \
        and restored == [list(row) for row in base_weights]
