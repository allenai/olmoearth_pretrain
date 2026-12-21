"""FT-first efficient model, round 4 run W384: the best recipe on a d384 x 12 encoder.

``r4_best.py`` (released v1.3 recipe + leak fix + mixed EMA target + pixel
supervision, fixed patch size 4) with the encoder narrowed from 768 to 384 (6 heads,
head width 64 as in Base). The AttentionPooler attends at the encoder width; the
location tokens, supervision heads, student and decoder keep the released 768-d sizes,
so the FT readout is unchanged. The EMA target encoder is a copy of the narrow encoder.
"""

import r4_best
from r4_best import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

EMBEDDING_SIZE = 384
NUM_HEADS = 6

build_model_config, build_train_module_config, build_dataloader_config = (
    r4_best.make_builders(embedding_size=EMBEDDING_SIZE, num_heads=NUM_HEADS)
)

if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
