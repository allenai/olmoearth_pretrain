# v1.4 candidate runs

| file | contents |
|---|---|
| `nisar_naip_c.py` | "run C": the released v1.3 recipe plus NISAR asc/desc and 2.5 m NAIP inputs, a random number of visible modalities, and an encoder-token shape budget |
| `nisar_naip_c_one_slot.py` | run C with one `nisar` modality in place of `nisar_asc` + `nisar_desc`: per month, one pass, fixed per (sample, month) by a seed |

## `nisar_naip_c.py`

This script rebuilds `v1_3_nisar_naip_c` on the current code. That run trained to 667,200 steps (2026-10-29..11-03) from
`favyen/20261028-nisar-naip-c` @ e4b625b58, W&B `2026_10_23_nisar_pretrain`. Its checkpoint is at
`/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/v1_3_nisar_naip_c/step667200`. The module
docstring describes the recipe.

It starts from `../v1_3/base.py` and sets the released OlmoEarth-v1_3-Base recipe (`v1_3_rc_ld1_pixtgt_pix512`):
pooler depth 1, `rope_mixed_base` 10000, `max_location_queries` 512 and pixel targets. `../v1_3/base.py`
itself is an earlier recipe: pooler depth 4, `rope_mixed_base` 10.0 inherited from v1.2, no pixel targets.

Checks against the trained run, all on CPU:

- The built config matches the trained `config.json`, except:
  - new defaults that change nothing (`mask_negatives=False`, `subpatch_offset_loss_weight=0`, `no_transform`);
  - the W&B project;
  - the in-loop eval set, which is `../v1_3/base.py`'s 18 student tasks instead of run C's 32.
- The model's 472 state-dict keys and shapes match the step667200 checkpoint exactly.
- On a fixed batch (S2, S1, Landsat, NISAR asc/desc, NAIP; patch sizes 1, 2, 4; location queries per patch
  and per pixel), the encoder outputs from this branch and from run C's branch are bit-identical in float64.
  In float32 they differ only by kernel rounding: the first difference is about 1e-5, in a patch-embedding
  `Linear` with identical inputs.

Launch like the v1.3 scripts (commit and push first; the Beaker job clones the ref):

```
python scripts/official/v1_4/nisar_naip_c.py launch <run_name> ai2/jupiter \
    --launch.num_gpus=8 "--launch.clusters=[ai2/jupiter,ai2/ceres]" \
    --launch.priority=urgent --launch.min_runtime=8h
```
