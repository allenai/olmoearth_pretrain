"""Lean 1-GPU training path: fixed shape buckets, GPU batch assembly, CUDA graphs.

See :mod:`olmoearth_pretrain.train.train_module.lean_latent_mim` for the train module and
:mod:`olmoearth_pretrain.data.lean_loader` for the data loader. Recipes opt in by
returning :class:`~olmoearth_pretrain.data.lean_loader.LeanDataLoaderConfig`,
:class:`~olmoearth_pretrain.data.lean_loader.CompactSourceConfig` and
:class:`~olmoearth_pretrain.train.train_module.lean_latent_mim.LeanLatentMIMTrainModuleConfig`
from their builders.
"""
