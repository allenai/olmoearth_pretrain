"""FT-first efficient model, arm P2: the released v1.3 recipe at ps4 with trained-in ALGM merging.

Arm R4 (``rc_ps4.py``: the released recipe at a native, fixed patch size 4) with
adaptive 2x2 token-cell merging (``nn/algm.py``): block 0 runs on all ps4 tokens, then
per sample a fixed fraction f of the fully visible 2x2 cells (same modality, timestep
and band set) -- the most self-similar ones by mean pairwise cosine -- are averaged into
one token at the cell centre, and blocks 1-11 run on the reduced sequence. Merged
children get a copy of their cell's output before the norm and the depth-1
AttentionPooler, so the pooler and decoder see the full ps4 grid.

f ~ U[0.5, 0.9] per training batch; 0.75 in eval and in fine-tuning (the FT harness sets
``encoder.algm.fraction_override``). At f = 0.75 about 44% of the ps4 tokens remain in
blocks 1-11. Every sample merges the same fraction of its candidate cells, so fully
visible fine-tuning batches need no padding.

Masking is ``random_time_with_decode`` made constant over 2x2 token cells
(``random_time_with_decode_cells``, as arm S), so pretraining sees whole visible cells
that can merge, as fine-tuning does. Decoder, targets (pixel targets), location queries,
data and trainer are R4's.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4 import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps4 import build_model_config as _r4_build_model_config  # noqa: E402
from rc_ps4_sandwich import (  # noqa: E402, F401
    build_dataloader_config,
    build_train_module_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.algm import AlgmConfig  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm R4's model with ALGM cell merging after block 0."""
    config = _r4_build_model_config(common)
    assert config.encoder_config.depth == 12
    config.encoder_config.algm_config = AlgmConfig(
        merge_after_block=0,
        factor=2,
        train_fraction_range=[0.5, 0.9],
        eval_fraction=0.75,
    )
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
