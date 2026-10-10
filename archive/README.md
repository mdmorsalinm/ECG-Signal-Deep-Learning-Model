# Archive

Earlier generations of the model, kept so the progression can be read rather
than just described. None of this is maintained — the current pipeline is in
[`../src/`](../src/). The full narrative is in
[`../docs/PROGRESSION.md`](../docs/PROGRESSION.md).

These scripts still contain the original hard-coded dataset path and expect to
be run from the folder their models were saved in. They are here to read, not
to run.

| Folder | Stage | Approach | Overall accuracy |
|---|---|---|---|
| `stage1_siamese/` | 1 | Siamese network, contrastive loss, 2-second slices | 85.00% |
| `stage2_triplet/` | 2 | Triplet loss, augmentation, global average pooling | 90.10% |
| `stage3_peak_centered/` | 3 | R-peak centred 0.9 s beats, per-beat z-score | 96.13% |
| `stage4_scaling_sweep/` | 4 | Stage 3 parameterised over 10 → 2000 identities | 96.66% |

## Notes

**`stage3_peak_centered/verify_model3.py`** was shared by stages 3 and 4 — both
used the same verification script, which is why stage 4 has no verify file of
its own. It is also the ancestor of the current `src/evaluate.py`.

**`stage4_scaling_sweep/remote_gpu/`** holds the SLURM batch scripts, Podman
container definition and cluster setup scripts used to train the scaling study
on a university GPU node. See its
[README](stage4_scaling_sweep/remote_gpu/README.md).

**Stage 4's accuracy is not comparable to stage 5's.** It was measured before
the evaluation protocol was fixed, with test identities overlapping the training
set and a hard-coded decision threshold. See the stage 5 section of
`PROGRESSION.md`.
