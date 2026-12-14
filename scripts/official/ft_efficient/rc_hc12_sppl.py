"""FT-first efficient model, arm HC12-SPPL: arm HC12-SPP with a local sub-patch pooler.

favyen 2026-12-14 (session PLAN_hc12_spp.md). ``rc_hc12_spp.py`` with
``AttentionPoolerConfig.local_read``: the location queries of a patch cell read only the
3x3 neighbourhood of stage-B cell tokens around it and self-attend only among the queries
of their own cell, so the pooler's cost is linear in the number of cells.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hc12_spp import build_model_config as _spp_build_model_config  # noqa: E402
from rc_hc12_spp import run  # noqa: E402

build_model_config = partial(_spp_build_model_config, local_read=True)

if __name__ == "__main__":
    run(model_config_builder=build_model_config)
