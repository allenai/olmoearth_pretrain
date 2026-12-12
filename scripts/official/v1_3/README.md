# v1.3 official runs

OlmoEarth v1.3 is the v1.2 recipe (`../v1_2/base.py`: hidden patch-embed projection,
mixed 3D RoPE with base 10000, decode-only map modalities) plus two additions:

- **Aggregation** — an AttentionPooler over the patch tokens (`pooler_dim=768`,
  attention at encoder width, one `[read -> self-attn]` layer, 2D RoPE on the reads and
  the decoder), with per-modality supervision heads on the location tokens. Training
  draws a location-query patch size per batch under a 512-query budget per sample, so
  the pooler learns location tokens down to one per pixel.
- **Compaction** — a detached linear `[128, 64]` Matryoshka student on the location tokens,
  ending in a LayerNorm, distilled from the teacher with a cosine term (through a
  2-layer MLP back-projection) and a Gram term. The student is the shipped embedding.

Masked tokens are scored on one uniformly drawn pixel of their patch (pixel MIM targets).

Everything is in `base.py`, which imports the v1.2 config rather than copying it.

| file | contents |
|---|---|
| `base.py` | the released recipe: model, sampler, train module, in-loop evals |
| `ablations/no_supervision.py` | `base.py` with `supervision_head_config = None` |
| `ablations/query_token_compaction.py` | native d128 location tokens with supervision, no student |

## Conventions

- **Architecture is baked into the script**, not passed as a CLI override. The in-loop
  eval Beaker jobs re-import `MODULE_PATH` to reconstruct the model, so a CLI-only
  override would give the eval job a different model than the one being trained.
- **`MODULE_PATH` must match the file's own path.** A stale value silently evaluates the
  wrong architecture.
- **In-loop evals run as separate non-blocking Beaker jobs** and log to a companion
  wandb run suffixed `_loop_evals`. Eval metrics live there, *not* in the training run.
  The eval set replaces the shared catalog: the AEF balanced-trial datasets (kNN twins,
  which carry the AEF protocol) plus year-aligned PASTIS on S1+S2+Landsat, scored on
  the student at 128 and 64 dims (`_proj128` / `_proj64`), or on the location tokens for
  the query-token ablation.
- **Launch requires a clean tree pushed to the remote** (the Beaker job clones
  `$GIT_REF`). Commit and push before launching.

## The runs behind the report

`base.py` builds the released v1.3 Base checkpoint's recipe, trained as
`v1_3_rc_ld1_pixtgt_pix512` (W&B project `20260921_perceiver_shapes`).

The report's ablations were trained on an earlier recipe: four pooler layers, whole-patch
MIM targets, and one location query per token, with everything else as in `base.py`. The
ablation scripts import `base.py`, so they now build the released recipe with the ablation
applied, not the runs below. The W&B run names keep the old scheme (project
`2026_08_26_student_norm`):

| script | report run |
|---|---|
| `base.py` (earlier recipe) | `regbtl_v1_2_gdyn_d768_proj128lin_sup768_w1_newsamp_psuniform_stunorm_mlpgram1` |
| `ablations/no_supervision.py` | `regbtl_v1_2_nosup_gdyn_d768_proj128lin_newsamp_psuniform_stunorm_mlpgram1` |
| `ablations/query_token_compaction.py` | `regbtl_v1_2_qtc_gdyn_d128_wideread_regsup_w1_newsamp_psuniform` |

The old run name decodes as: `regbtl` register bottleneck; `gdyn` dynamic single-latent
grid; `d768` teacher width; `proj128lin` linear `[128, 64]` student; `sup768` heads on the
teacher only; `w1` supervision base weight 1.0; `newsamp` decorrelated shape sampler;
`psuniform` uniform patch sizes; `stunorm` LayerNorm on the student; `mlpgram1` Gram
weight 1.0 + MLP back-projection head. The exploratory arms that led here live in git
history (`git log -- scripts/official/v1_2`), and so does the earlier `base.py`
(`git log -- scripts/official/v1_3/base.py`).

## Reading results

Eval metrics are on the `*_loop_evals` wandb runs, keyed `eval/<task>` for the primary
metric and `eval_other/<task>/<metric>` for the rest, with `checkpoint_step` giving the
training step the checkpoint came from (`_step` is the eval run's own counter, not the
training step — always group by `checkpoint_step`).
