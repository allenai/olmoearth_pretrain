"""FT-first efficient model, arm TM: the released v1.3 recipe at ps4 with trained-in temporal merging.

Arm R4 (``rc_ps4.py``: the released recipe at a native, fixed patch size 4) with
adaptive temporal token merging (``nn/tmerge.py``), the temporal counterpart of arm P2's
spatial ALGM merging (``rc_ps4_algm.py``). Block 0 runs on all ps4 tokens; then per
sample the k most similar temporally adjacent token pairs (same cell, modality and band
set, both visible; cosine of the block-0 outputs) are merged, k = floor(f * visible
tokens) capped at the candidate count, so each sample loses about a fraction f of its
tokens. Merged runs of consecutive timesteps become one token (mean, at the members'
mean time) and blocks 1-11 run on the reduced sequence. Members get a copy of their
run's output before the norm and the depth-1 AttentionPooler, so the pooler and decoder
see the full token set.

f ~ U[0.4, 0.6] per training batch; 0.5 in eval and in fine-tuning (the FT harness sets
``encoder.tmerge.fraction_override``), i.e. about half the tokens of a multi-timestep
input remain in blocks 1-11.

Masking, decoder, targets (pixel targets), location queries, data and trainer are arm
P2's (``random_time_with_decode_cells`` as arm S, otherwise R4's), so TM and P2 differ
only in what they merge.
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
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.tmerge import TmergeConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm R4's model with temporal merging after block 0."""
    config = _r4_build_model_config(common)
    assert config.encoder_config.depth == 12
    config.encoder_config.tmerge_config = TmergeConfig(
        merge_after_block=0,
        train_fraction_range=[0.4, 0.6],
        eval_fraction=0.5,
    )
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
