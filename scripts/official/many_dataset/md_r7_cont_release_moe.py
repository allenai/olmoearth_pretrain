"""Many-dataset wave 1, R7: R1 with the encoder MLPs of the last 6 blocks sparse-upcycled to top-2-of-8 experts.

R1 (``md_common.py`` arm ``r1``: continue the released v1.3 Base for 150k steps,
unmasked-view head, detached 128-d student head, K50) with ``MoEConfig`` on the
encoder (``nn/moe.py``): blocks 6-11 get 8 experts, top-2 routing with renormalized
gates, Switch load-balancing loss 0.01 and router z-loss 0.001 per layer. The init
``weights.pth`` is the R1 init upcycled by ``upcycle_moe_weights.py`` (every expert =
the dense MLP, routers seeded near uniform), so step 0 reproduces the release model.
The AttentionPooler, location tokens, student and all heads stay dense.

Chunking: the MoE layers hold ~2.7x the activations of a dense MLP (top-2 plus the
fp32 router input and gated combine), so the chunk limits of both views are scaled by
``CHUNK_SCALE``. At 0.7 the 400-step smoke peaked at 76.9 GiB active (p99 74.5, R1: 58.4)
on an 80 GB H100, too close to OOM for 150k steps, hence 0.5. At 0.5 the peak was still
68.6 GiB, from single-chunk unmasked views of time-heavy samples (~80k encoder tokens; the
spatial rules ignore timesteps), so R7 also caps the unmasked chunk at
``MAX_FORWARD_UNMASKED_TOKENS`` encoder tokens (R1 leaves it unset).

Launch::

    python scripts/official/many_dataset/md_r7_cont_release_moe.py launch md_r7_cont_release_moe ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import md_common as C  # noqa: E402

from olmoearth_pretrain.nn.moe import MoEConfig  # noqa: E402

MOE = MoEConfig(
    num_experts=8,
    top_k=2,
    layers=[6, 7, 8, 9, 10, 11],
    aux_loss_weight=0.01,
    z_loss_weight=0.001,
    router_init_std=0.002,
)
# upcycle_moe_weights.py --src {C.INIT_DIR}/release_v13_step667200 --dst INIT_MOE
# --num-experts 8 --top-k 2 --layers 6,7,8,9,10,11 (seed 0, no noise).
INIT_MOE = "/weka/dfive-default/favyen/ftmodel/md_moe_init/release_v13_step667200_e8k2_last6/weights.pth"
CHUNK_SCALE = 0.5
MAX_FORWARD_UNMASKED_TOKENS = 48 * 1024

C.INIT_WEIGHTS["release_moe_e8k2_last6"] = INIT_MOE
C.ARMS["r7"] = C.Arm(**{**C.CONTINUATION, "init": "release_moe_e8k2_last6"})

_build_model_config = C.build_model_config
_build_train_module_config = C.build_train_module_config


def build_model_config(common):  # type: ignore[no-untyped-def]
    """R1's model with the MoE encoder."""
    config = _build_model_config(common)
    config.encoder_config.moe_config = MOE
    return config


def build_train_module_config(common):  # type: ignore[no-untyped-def]
    """R1's train module with the chunk limits scaled for the MoE activations."""
    config = _build_train_module_config(common)
    for name in (
        "max_forward_location_queries",
        "max_forward_spatial_tokens",
        "max_forward_unmasked_location_queries",
        "max_forward_unmasked_spatial_tokens",
    ):
        value = getattr(config, name)
        if value is not None:
            setattr(config, name, int(value * CHUNK_SCALE))
    config.max_forward_unmasked_tokens = MAX_FORWARD_UNMASKED_TOKENS
    return config


# md_common.run() looks these builders up in its module namespace.
C.build_model_config = build_model_config
C.build_train_module_config = build_train_module_config

if __name__ == "__main__":
    C.run("r7")
