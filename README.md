# LoRA Adapter (iDIRECTOR L23)

Creator: Billy Fouts. Pure-Python LoRA adapter training over a
frozen base model, no network.

- `train_adapter.py` — entry point; trains only the adapter on the
  train split and reports held-out MSE before/after plus hash
  evidence. Run `python3 train_adapter.py` for the JSON demo.
- `base.py` — immutable frozen base model (`BaseModel`,
  `base_weights`, `hash_weights`), deterministic disjoint
  train/held-out splits (`make_splits`), and `contamination_check`
  proving held-out data is never trained on.
- `lora.py` — `LoRAAdapter`: low-rank delta = (alpha/rank) * B @ A;
  B starts at zero so a fresh adapter changes nothing; only A and B
  are trainable.
- `merge.py` — `merge_weights` (base + delta, base untouched) and
  `unmerge_weights` exact rollback: verifies merged == base+delta,
  restores the original base so its hash matches bit-for-bit;
  tampered merges are denied.
- Base immutable: the base hash before training equals the hash
  after training, merging, and unmerging.
- `test_lora.py` — run `python3 test_lora.py`; prints PASS lines and
  `ALL TESTS RAN CLEAN` covering deterministic disjoint splits,
  contamination clean, fresh adapter delta zero, base immutable
  hash exact, held-out improvement, merged equals base plus delta,
  merge unmerge exact rollback, and tampered merge denial.

## Proof — L23 100%

- Creator: **Billy Fouts**
- Built by iDIRECTOR, Test Ladder Level 23 (LoRA adapter): https://blueisbetta.github.io/idirector/
- App verification: Licensed · Studio & Command, Brain Active · NVIDIA, no price shown, Decisions 0.
- Source committed to `BlueIsBetta/idirector` on `main` as commit `4214d94` ("L23 LoRA adapter").
- Run date: 2026-12-12 (America/Chicago).
- Order: "Plan approved. Build now. Build LoRA adapter Ladder L23. Build me a LoRA adapter fine-tuning system with low-rank adapters, frozen base model, training, merging and evaluation, with tests and a README."
- Result: **PASS** — Finn **APPROVED / RAN CLEAN**; Operator approved on evidence. Decisions stayed 0.
- Provider receipt: nvidia · nvidia/nemotron-3.5-lightning-30b-a3b · fallback: no · 12524ms · 2727 chars · 2026-12-12T19:02:07.926Z
- Director's verdict: APPROVED by Operator (all checks passed) — exactly the six-file LoRA adapter skeleton, entry `train_adapter.py`, immutable frozen base, low-rank adapter, contamination check, train adapter only, held-out improvement, merge/unmerge exact rollback, no shell/network; `test_lora.py` PASS lines + ALL TESTS RAN CLEAN; improve: nothing — every check passed.

### Tests (ALL TESTS RAN CLEAN)

- PASS deterministic disjoint splits
- PASS contamination clean held-out never trained
- PASS fresh adapter delta zero
- PASS base immutable hash exact
- PASS held-out improvement adapter
- PASS merged equals base plus delta
- PASS merge unmerge exact rollback
- PASS tampered merge rollback denied
- ALL TESTS RAN CLEAN

### Artifact

- Bundle: `lora-adapter` · Python · entry `train_adapter.py` · 6 files
- Bundle digest: `89a2739c4dde936bf2b8e4245aa6331b9bcd552cbecf857b6f2a0e02393ad935`
- The passing artifact was also downloaded from the app (18 KB).

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| README.md | 1360 | `493d83a69d6ace9d1b0161badc9ebccb36b104a939404306742279941ef09c9b` |
| base.py | 3184 | `fe4be7b9ab71677c08c4f600b8dcdf3ea3c39c4d3f98fb90ff336baf8a3ab27c` |
| lora.py | 2433 | `b91f3070e85e945ad89502be7e4cc1a195bd73eb79e0e9f4d8c5270a7d7f1ffb` |
| merge.py | 2729 | `e6130de882b3ef3b8891fd7972d85289a890377ab0556256161bc94a620128ad` |
| test_lora.py | 2716 | `c012033839858546680531b31d9318bdb78ca8c0cbcfd8fdeacbfcd1abdf7e54` |
| train_adapter.py | 3496 | `4851d6926c129a1e7f22e84eb780884894b9c3783112c160ad5555d59821217f` |

Note: this README reproduces the delivered README text above and adds this proof section, so its size/hash differ from the delivered manifest row. The other five files are published exactly as delivered in the app's raw delivery — including the reasoning/fence prefix present in the delivered `merge.py` — matching the delivered manifest.

## Cleanup note (clean1, 2026-12-12)

The reasoning/fence prefix was removed only from `merge.py`. Code and this proof README were otherwise preserved. The cleaned file therefore differs from the delivered manifest hash above.

