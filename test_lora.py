"""L23 tests: frozen base, held-out gain, exact merge rollback.

Creator: Billy Fouts. Run `python3 test_lora.py`; every check
prints a PASS line and the run ends with ALL TESTS RAN CLEAN.
"""
from base import BaseModel, contamination_check, hash_weights, make_splits
from lora import LoRAAdapter
from merge import merge_unmerge_roundtrip, merge_weights, unmerge_weights
from train_adapter import train_adapter


def check(name, condition):
    assert condition, name
    print("PASS " + name)


def main():
    train, heldout = make_splits()
    train2, heldout2 = make_splits()
    check("deterministic disjoint splits",
          train == train2 and heldout == heldout2
          and not ({s["id"] for s in train} & {s["id"] for s in heldout}))

    check("contamination clean held-out never trained",
          contamination_check(train, heldout)
          and not contamination_check(train + heldout[:1], heldout))

    base = BaseModel()
    fresh = LoRAAdapter()
    check("fresh adapter delta zero",
          fresh.delta() == [[0.0] * fresh.dim]
          and fresh.forward_delta([1.0] * fresh.dim) == 0.0
          and fresh.trainable_params() == fresh.rank * fresh.dim + fresh.rank)

    result = train_adapter()
    check("base immutable hash exact",
          result["base_immutable"]
          and result["base_hash_before"] == result["base_hash_after"]
          and result["base"].verify_immutable())

    check("held-out improvement adapter",
          result["heldout_improved"]
          and result["heldout_mse_after"] < result["heldout_mse_before"] * 0.2
          and result["train_mse_after"] < result["train_mse_before"])

    merged = result["merged_weights"]
    adapter = result["adapter"]
    check("merged equals base plus delta",
          merged == merge_weights(base.weights, adapter)
          and merged != base.weights
          and abs(base.mse(heldout, merged)
                  - result["heldout_mse_after"]) < 1e-12)

    restored = unmerge_weights(merged, base.weights, adapter,
                               result["base_hash_before"])
    check("merge unmerge exact rollback",
          restored == base.weights
          and hash_weights(restored) == result["base_hash_before"]
          and merge_unmerge_roundtrip(base.weights, adapter,
                                      result["base_hash_before"]))

    tampered = [[v + 1.0 for v in row] for row in merged]
    denied = False
    try:
        unmerge_weights(tampered, base.weights, adapter,
                        result["base_hash_before"])
    except ValueError:
        denied = True
    check("tampered merge rollback denied", denied)
    print("ALL TESTS RAN CLEAN")


if __name__ == "__main__":
    main()
