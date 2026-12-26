"""Code for configuring and running OlmoEarth Pretrain experiments."""

import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from beaker import Beaker
from beaker.types import BeakerWorkload
from gantry.api import Recipe as GantryRecipe
from olmo_core.config import StrEnum
from olmo_core.distributed.utils import get_local_rank, get_rank
from olmo_core.launch.beaker import BeakerLaunchConfig
from olmo_core.train import (
    TrainerConfig,
    prepare_training_environment,
    teardown_training_environment,
)
from olmo_core.train.callbacks import ConfigSaverCallback, WandBCallback
from olmo_core.train.trainer import Trainer
from olmo_core.utils import get_default_device, prepare_cli_environment, seed_all

from olmoearth_pretrain._compat import deprecated_class_alias as _deprecated_class_alias
from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig
from olmoearth_pretrain.data.dataset import (
    OlmoEarthDatasetConfig,
)
from olmoearth_pretrain.data.visualize import visualize_sample
from olmoearth_pretrain.inference_benchmarking.run_throughput_benchmark import (
    ThroughputBenchmarkRunnerConfig,
)
from olmoearth_pretrain.internal.utils import (
    MockLatentMIMTrainModule,
    MockOlmoEarthDataLoader,
)
from olmoearth_pretrain.nn.tokenization import TokenizationConfig
from olmoearth_pretrain.train.time_budget import seconds_since_job_start
from olmoearth_pretrain.train.train_module.train_module import (
    OlmoEarthTrainModuleConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class OlmoEarthBeakerLaunchConfig(BeakerLaunchConfig):
    """Extend BeakerLaunchConfig with options olmo-core doesn't expose.

    Args:
        min_runtime: how long to protect the (preemptible) job from preemption,
            as a duration string like "8h" or "30m". Defaults to 8 hours, the
            maximum allowed on most clusters. Set to null to disable and fall
            back to plain preemptible behavior.
        install: custom command for installing the project's Python environment
            inside the Beaker job, replacing gantry's default
            (``uv pip install -r pyproject.toml .``).
        gh_token_secret: name of the Beaker workspace secret holding the GitHub
            token used to clone the (private) repository. Defaults to gantry's
            convention of a workspace secret named "GITHUB_TOKEN".
    """

    min_runtime: str | None = "8h"
    install: str | None = None
    gh_token_secret: str | None = None

    def _build_recipe(
        self, beaker: Beaker, **kwargs: Any
    ) -> tuple[GantryRecipe, dict[str, Any]]:
        recipe, recipe_launch_kwargs = super()._build_recipe(beaker, **kwargs)
        if self.min_runtime is not None:
            # beaker-py drops the deprecated `preemptible` field from the
            # serialized spec whenever min_runtime is set, so it's fine to
            # leave recipe.preemptible as is.
            recipe.min_runtime = self.min_runtime
        if self.install is not None:
            recipe.install = self.install
        if self.gh_token_secret is not None:
            recipe.gh_token_secret = self.gh_token_secret
        return recipe, recipe_launch_kwargs


HeliosBeakerLaunchConfig = _deprecated_class_alias(
    OlmoEarthBeakerLaunchConfig,
    "helios.internal.experiment.HeliosBeakerLaunchConfig",
)


@dataclass
class CommonComponents(Config):
    """Any configurable items that are common to all experiments.

    Args:
        run_name: Name of the experiment run.
        save_folder: Path to save checkpoints and logs.
        training_modalities: List of modality names to train on.
        launch: Optional Beaker launch configuration.
        nccl_debug: Whether to enable NCCL debugging.
        tokenization_config: Optional custom tokenization config for band groupings.
            If provided, will be used by both the model and masking strategy to ensure
            consistent band groupings.
    """

    run_name: str
    save_folder: str
    training_modalities: list[str]
    launch: OlmoEarthBeakerLaunchConfig | None = None
    nccl_debug: bool = False
    tokenization_config: TokenizationConfig | None = None

    def validate(self) -> None:
        """Validate the common components."""
        if not isinstance(self.training_modalities, list):
            raise ValueError("training_modalities must be a list")
        if not all(
            modality in Modality.names() for modality in self.training_modalities
        ):
            raise ValueError(
                "training_modalities must contain only valid modality names"
            )
        if self.tokenization_config is not None:
            self.tokenization_config.validate()


@dataclass
class OlmoEarthVisualizeConfig(Config):
    """Configuration for visualizing the dataset."""

    output_dir: str
    num_samples: int | None = None
    global_step: int | None = None
    std_multiplier: float = 2.0


HeliosVisualizeConfig = _deprecated_class_alias(
    OlmoEarthVisualizeConfig,
    "helios.internal.experiment.HeliosVisualizeConfig",
)


@dataclass
class OlmoEarthExperimentConfig(Config):
    """Configuration for a OlmoEarth Pretrain experiment."""

    run_name: str
    model: Config
    dataset: Config  # will likely be fixed for us
    data_loader: OlmoEarthDataLoaderConfig  # will likely be fixed for us
    train_module: OlmoEarthTrainModuleConfig
    trainer: TrainerConfig
    launch: OlmoEarthBeakerLaunchConfig | None = None
    visualize: OlmoEarthVisualizeConfig | None = None
    init_seed: int = 12536


HeliosExperimentConfig = _deprecated_class_alias(
    OlmoEarthExperimentConfig,
    "helios.internal.experiment.HeliosExperimentConfig",
)


@dataclass
class OlmoEarthEvaluateConfig(Config):
    """Configuration for a OlmoEarth Evaluate experiment."""

    run_name: str
    model: Config
    trainer: TrainerConfig
    launch: OlmoEarthBeakerLaunchConfig | None = None
    train_module: OlmoEarthTrainModuleConfig | None = None
    init_seed: int = 12536


@dataclass
class BenchmarkExperimentConfig(Config):
    """Configuration for a throughput benchmarking run."""

    benchmark: ThroughputBenchmarkRunnerConfig
    model: Config | None = None
    launch: OlmoEarthBeakerLaunchConfig | None = None


def split_common_overrides(overrides: list[str]) -> tuple[list[str], list[str]]:
    """Split the common overrides from the command line."""
    common_overrides = [
        dotfield.replace("common.", "")
        for dotfield in overrides
        if "common." in dotfield
    ]
    non_common_overrides = [
        dotfield for dotfield in overrides if "common." not in dotfield
    ]
    return common_overrides, non_common_overrides


def build_config(
    common: CommonComponents,
    model_config_builder: Callable[[CommonComponents], Config],
    dataset_config_builder: Callable[[CommonComponents], OlmoEarthDatasetConfig],
    dataloader_config_builder: Callable[[CommonComponents], OlmoEarthDataLoaderConfig],
    trainer_config_builder: Callable[[CommonComponents], TrainerConfig],
    train_module_config_builder: Callable[
        [CommonComponents],
        OlmoEarthTrainModuleConfig,
    ],
    overrides: list[str],
    visualize_config_builder: (
        Callable[[CommonComponents], OlmoEarthVisualizeConfig] | None
    ) = None,
) -> OlmoEarthExperimentConfig:
    """Build a OlmoEarth Pretrain experiment configuration."""
    # Overide common components
    common_overrides, overrides = split_common_overrides(overrides)
    logger.info("Common overrides: %s", common_overrides)
    common = common.merge(common_overrides)
    logger.info("Common: %s", common)
    model_config = model_config_builder(common)
    dataset_config = dataset_config_builder(common)
    dataloader_config = dataloader_config_builder(common)
    trainer_config = trainer_config_builder(common)
    train_module_config = train_module_config_builder(common)
    visualize_config = (
        visualize_config_builder(common) if visualize_config_builder else None
    )
    config = OlmoEarthExperimentConfig(
        run_name=common.run_name,
        model=model_config,
        dataset=dataset_config,
        data_loader=dataloader_config,
        train_module=train_module_config,
        trainer=trainer_config,
        visualize=visualize_config,
        launch=common.launch,
    )
    logger.info("Overrides: %s", overrides)
    config = config.merge(overrides)
    return config


def build_evaluate_config(
    common: CommonComponents,
    model_config_builder: Callable[[CommonComponents], Config],
    trainer_config_builder: Callable[[CommonComponents], TrainerConfig],
    overrides: list[str],
    train_module_config_builder: (
        Callable[[CommonComponents], OlmoEarthTrainModuleConfig] | None
    ) = None,
) -> OlmoEarthEvaluateConfig:
    """Build a OlmoEarth Evaluate experiment configuration."""
    common_overrides, overrides = split_common_overrides(overrides)
    logger.info("Common overrides: %s", common_overrides)
    common = common.merge(common_overrides)
    logger.info("Common: %s", common)
    model_config = model_config_builder(common)
    trainer_config = trainer_config_builder(common)
    train_module_config = (
        train_module_config_builder(common) if train_module_config_builder else None
    )
    config = OlmoEarthEvaluateConfig(
        run_name=common.run_name,
        model=model_config,
        trainer=trainer_config,
        launch=common.launch,
        train_module=train_module_config,
    )
    config = config.merge(overrides)
    return config


def build_benchmark_config(
    common: CommonComponents,
    inference_benchmarking_config_builder: Callable[
        [CommonComponents], ThroughputBenchmarkRunnerConfig
    ],
    overrides: list[str],
    benchmark_model_config_builder: Callable[[CommonComponents], Config] | None = None,
) -> BenchmarkExperimentConfig:
    """Build a throughput benchmarking configuration."""
    inference_benchmarking_config = inference_benchmarking_config_builder(common)

    # Build model config if builder is provided
    model_config = None
    if benchmark_model_config_builder is not None:
        model_config = benchmark_model_config_builder(common)

    config = BenchmarkExperimentConfig(
        launch=common.launch,
        benchmark=inference_benchmarking_config,
        model=model_config,
    )
    config = config.merge(overrides)
    logger.info("Benchmark config: %s", config)
    return config


def benchmark(config: BenchmarkExperimentConfig) -> None:
    """Benchmark an experiment."""
    runner = config.benchmark.build(model_config=config.model)
    runner.run()


def launch_benchmark(config: BenchmarkExperimentConfig) -> None:
    """Launch a throughput benchmarking run."""
    assert config.launch is not None
    config.launch.launch(follow=False, torchrun=False)


def _drop_async_checkpoint_duration_metric() -> None:
    """Patch olmo_core's Trainer to drop the checkpoint/save_async_duration_s metric.

    olmo_core (through at least 3.0.0) records it from the async-save done-callback, so
    each rank records it at whatever step it's on when its save finishes. If ranks flush
    it in different reduce_metrics calls, the gloo bookkeeping all-reduce gets mismatched
    shapes and hangs, and the next checkpoint save blocks forever.

    This simply drops the metric to avoid the potential hang bug.
    """
    original = Trainer.record_metric

    def record_metric(self, name, value, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name != "checkpoint/save_async_duration_s":
            original(self, name, value, *args, **kwargs)

    Trainer.record_metric = record_metric  # type: ignore[method-assign]


class _StartupPhases:
    """Logs how long each build step of :func:`train` takes (startup profiling)."""

    def __init__(self) -> None:
        self._last = time.monotonic()

    def done(self, name: str) -> None:
        now = time.monotonic()
        since = seconds_since_job_start()
        logger.info(
            f"startup: built the {name} in {now - self._last:.1f}s"
            + ("" if since is None else f" ({since:.0f} s after job start)")
        )
        self._last = now


def seed_rank_rngs(init_seed: int, dp_process_group: Any = None) -> None:
    """Give every data-parallel rank but rank 0 its own RNG streams.

    Every rank seeds its RNGs with ``init_seed`` so that the model and train module
    start identical. With shared_batch_shapes, every rank's random ops then have the
    same shapes, so that shared seed would make every rank draw the same numbers for
    the rest of training: the same band dropout, drop path and pixel-target offsets
    for its i-th sample, and the same seeds for its dataloader workers. A global batch
    would then repeat each of these patterns once per rank. Call this once everything
    is built, before training. Rank 0 keeps the stream it had; on resume olmo-core
    restores each rank's own saved RNG states.
    """
    dp_rank = get_rank(dp_process_group)
    if dp_rank > 0:
        seed_all(int(np.random.SeedSequence([init_seed, dp_rank]).generate_state(1)[0]))


def train(config: OlmoEarthExperimentConfig) -> None:
    """Train an experiment."""
    _drop_async_checkpoint_duration_metric()

    # Set RNG states on all devices. Also, done in prepare_training_environment
    seed_all(config.init_seed)

    # Build components.
    # TODO: Setup init device arg and allow the model to be inited on device of our choice rather than moved over allowing for meta
    phase = _StartupPhases()
    model = config.model.build()
    device = get_default_device()
    model = model.to(device)
    phase.done("model")
    train_module = config.train_module.build(model)
    phase.done("train module")
    dataset = config.dataset.build()
    phase.done("dataset")
    data_loader = config.data_loader.build(
        dataset,
        dp_process_group=train_module.dp_process_group,
    )
    phase.done("data loader")
    trainer = config.trainer.build(train_module, data_loader)
    phase.done("trainer")

    # Record the config to W&B/Comet and each checkpoint dir.
    config_dict = config.as_config_dict()
    cast(WandBCallback, trainer.callbacks["wandb"]).config = config_dict
    cast(ConfigSaverCallback, trainer.callbacks["config_saver"]).config = config_dict
    seed_rank_rngs(config.init_seed, train_module.dp_process_group)
    trainer.fit()


def evaluate(config: OlmoEarthEvaluateConfig) -> None:
    """Evaluate a checkpoint or model on downstream tasks."""
    # Set RNG states on all devices. Also, done in prepare_training_environment
    seed_all(config.init_seed)

    # Build components.
    # TODO: Setup init device arg and allow the model to be inited on device of our choice rather than moved over allowing for meta
    model = config.model.build()
    device = get_default_device()
    model = model.to(device)
    data_loader = MockOlmoEarthDataLoader()

    # Handle case where we're loading OlmoEarth distributed checkpoint for eval
    if config.trainer.load_path is not None:
        if config.train_module is None:
            raise ValueError("train_module is not set so we can't load the checkpoint")
        train_module = config.train_module.build(model)
        # Hack to satisfy init of a real train module
        data_loader.min_patch_size = model.encoder.min_patch_size
        data_loader.max_patch_size = model.encoder.max_patch_size
    else:
        train_module = MockLatentMIMTrainModule()

    train_module.model = model
    trainer = config.trainer.build(train_module, data_loader)
    # Record the config to W&B/Comet and each checkpoint dir.
    config_dict = config.as_config_dict()
    cast(WandBCallback, trainer.callbacks["wandb"]).config = config_dict
    cast(ConfigSaverCallback, trainer.callbacks["config_saver"]).config = config_dict
    trainer.fit()


def visualize(config: OlmoEarthExperimentConfig) -> None:
    """Visualize the dataset for an experiment."""
    logger.info("Visualizing the dataset")
    if config.visualize is None:
        raise ValueError("visualize_config is not set")
    global_step = config.visualize.global_step
    dataset = config.dataset.build()
    if global_step is not None:
        data_loader = config.data_loader.build(dataset, dp_process_group=None)
        sample_indices = data_loader.fast_forward(global_step)
    else:
        sample_indices = np.random.randint(
            0, len(dataset), config.visualize.num_samples
        )
    logger.info(f"sample indices: {sample_indices}")
    for sample_index in sample_indices:
        visualize_sample(dataset, sample_index, config.visualize.output_dir)
    logger.info("Done visualizing the dataset")


def launch(config: OlmoEarthExperimentConfig) -> BeakerWorkload:
    """Launch an experiment and return the submitted Beaker workload."""
    logger.info("Launching the experiment")
    logger.info(config)
    # Set follow=False if you don't want to stream the logs to the terminal
    assert config.launch is not None
    # Default to enabling torchrun so we can run multi gpu scripts on single gpu
    return config.launch.launch(follow=False, torchrun=True)


def prep(config: OlmoEarthExperimentConfig) -> None:
    """Prepare the dataset for an experiment."""
    dataset = config.dataset.build()
    data_loader = config.data_loader.build(dataset, dp_process_group=None)
    data_loader.reshuffle(epoch=1)
    # Also may want to create the first index of shuffling here for starters


def launch_prep(config: OlmoEarthExperimentConfig) -> None:
    """Launch the preparation of the dataset for an experiment."""
    assert config.launch is not None
    config.launch.num_gpus = 0
    config.launch.num_nodes = 1
    logger.info(config)
    logger.info("Launching the preparation of the dataset...")
    logger.info(
        "Follow along until the dataset is prepared and saved to Weka then stop the script"
    )
    config.launch.launch(follow=True, torchrun=False)


class SubCmd(StrEnum):
    """Subcommands for OlmoEarth Pretrain experiments.

    modeled after olmo-core experiment.py potentially olmo-core might support this directly
    """

    launch = "launch"
    train = "train"
    train_single = "train_single"
    evaluate = "evaluate"
    launch_evaluate = "launch_evaluate"
    prep = "prep"
    launch_prep = "launch_prep"
    dry_run = "dry_run"
    dry_run_evaluate = "dry_run_evaluate"
    visualize = "visualize"
    benchmark = "benchmark"
    launch_benchmark = "launch_benchmark"

    def prepare_environment(self) -> None:
        """Prepare the environment for the given subcommand."""
        if self in (
            SubCmd.launch,
            SubCmd.dry_run,
            SubCmd.dry_run_evaluate,
            SubCmd.prep,
            SubCmd.launch_prep,
            SubCmd.visualize,
            SubCmd.benchmark,
            SubCmd.launch_benchmark,
            SubCmd.launch_evaluate,
        ):
            prepare_cli_environment()
        elif self == SubCmd.train or self == SubCmd.evaluate:
            prepare_training_environment()
        elif self == SubCmd.train_single:
            prepare_training_environment(backend=None)
        else:
            raise NotImplementedError(self)

    def run(
        self,
        config: OlmoEarthExperimentConfig | BenchmarkExperimentConfig,
    ) -> None:
        """Run the given subcommand."""
        if get_local_rank() == 0:
            print(config)
            # TODO: Add parameter count math to config
            # print(
            #     "\n"
            #     f"[b blue]Total parameters:[/]                {config.model.num_params:,d}\n"
            #     f"[b blue]Non-embedding parameters:[/]        {config.model.num_non_embedding_params:,d}"
            # )

        if self == SubCmd.launch or self == SubCmd.launch_evaluate:
            launch(config)
        elif self == SubCmd.dry_run or self == SubCmd.dry_run_evaluate:
            logger.info(config)
        elif self == SubCmd.visualize:
            seed_all(config.init_seed)
            visualize(config)
        elif self == SubCmd.train:
            try:
                train(config)
            finally:
                teardown_training_environment()
        elif self == SubCmd.evaluate:
            try:
                evaluate(config)
            except BaseException:
                # A crashed eval must take its container down with it.
                # Graceful teardown after an exception has hung here before
                # (threads that survive the excepthook keep the interpreter
                # alive, torchrun keeps waiting on it), leaving a "running"
                # beaker job holding its GPU for hours after the crash —
                # the 20260808 sweep's zombies. os._exit skips all of that;
                # the wandb run is marked crashed by heartbeat timeout, and
                # the relaunch skip logic already treats non-finished runs
                # as not done.
                import os

                logger.exception("evaluation crashed; forcing container exit")
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(1)
            finally:
                teardown_training_environment()
        elif self == SubCmd.train_single:
            if config.train_module.dp_config is not None:
                logger.warning(
                    "'dp_config' is set to %s, but you can't use data parallelism when running on a single node. Disabling.",
                    config.train_module.dp_config,
                )
                config.train_module.dp_config = None
            try:
                train(config)
            finally:
                teardown_training_environment()
        elif self == SubCmd.prep:
            prep(config)
        elif self == SubCmd.launch_prep:
            launch_prep(config)
        elif self == SubCmd.benchmark:
            benchmark(config)
        elif self == SubCmd.launch_benchmark:
            launch_benchmark(config)
        else:
            raise NotImplementedError(self)


def main(
    *,
    common_components_builder: Callable,
    model_config_builder: Callable[[CommonComponents], Config] | None = None,
    dataset_config_builder: Callable[[CommonComponents], Config] | None = None,
    dataloader_config_builder: (
        Callable[[CommonComponents], OlmoEarthDataLoaderConfig] | None
    ) = None,
    trainer_config_builder: Callable[[CommonComponents], TrainerConfig] | None = None,
    train_module_config_builder: (
        Callable[[CommonComponents], OlmoEarthTrainModuleConfig] | None
    ) = None,
    visualize_config_builder: (
        Callable[[CommonComponents], OlmoEarthVisualizeConfig] | None
    ) = None,
    inference_benchmarking_config_builder: (
        Callable[[CommonComponents], ThroughputBenchmarkRunnerConfig] | None
    ) = None,
    benchmark_model_config_builder: Callable[[CommonComponents], Config] | None = None,
) -> None:
    """Main entry point for OlmoEarth Pretrain experiments.

    overrides:  A list of field attributes with dot notation, e.g. ``foo.bar=1``.

    """
    usage = f"""
[yellow]Usage:[/] [i blue]python[/] [i cyan]{sys.argv[0]}[/] [i b magenta]{"|".join(SubCmd)}[/] [i b]RUN_NAME CLUSTER[/] [i][OVERRIDES...][/]
If running command on a local machine ie from a session, you can use the [b]local[/b] cluster name.
[b]Subcommands[/]
[b magenta]launch:[/]     Not Implemented. Launch the script on Beaker with the [b magenta]train[/] subcommand.
[b magenta]train:[/]       Run the trainer. You usually shouldn't invoke the script with this subcommand directly.
             Instead use [b magenta]launch[/] or run it with torchrun.
[b magenta]train_single:[/]       Run the trainer on a single device (GPU, CPU, MPS). num_nodes is ignored.
[b magenta]prep:[/]        Prepare the dataset ahead of training to save  to Weka.
[b magenta]launch_prep:[/] Launch the script on Beaker with the [b magenta]prep[/] subcommand.
[b magenta]dry_run:[/]     Pretty print the config and exit.
[b magenta]visualize:[/]   Visualize the dataset.

[b]Examples[/]
    # Train on 4 GPUs across 2 nodes
    torchrun train.py train
    # Visualize the dataset
    python train.py visualize
    """.strip()
    logger.info(f"Running {sys.argv}")
    if len(sys.argv) < 4 or sys.argv[1] not in set(SubCmd):
        import rich

        rich.get_console().print(usage, highlight=False)
        sys.exit(1)

    script, cmd, run_name, cluster, *overrides = sys.argv
    common = common_components_builder(script, cmd, run_name, cluster, overrides)

    cmd = SubCmd(cmd)
    cmd.prepare_environment()

    if cmd == SubCmd.benchmark or cmd == SubCmd.launch_benchmark:
        if inference_benchmarking_config_builder is None:
            raise ValueError("inference_benchmarking_config_builder is not set")
        config = build_benchmark_config(
            common=common,
            inference_benchmarking_config_builder=inference_benchmarking_config_builder,
            overrides=overrides,
            benchmark_model_config_builder=benchmark_model_config_builder,
        )
    elif (
        cmd == SubCmd.evaluate
        or cmd == SubCmd.launch_evaluate
        or cmd == SubCmd.dry_run_evaluate
    ):
        # Evaluation mode
        assert model_config_builder is not None
        assert trainer_config_builder is not None
        config = build_evaluate_config(
            common=common,
            model_config_builder=model_config_builder,
            trainer_config_builder=trainer_config_builder,
            overrides=overrides,
            train_module_config_builder=train_module_config_builder,
        )
    else:
        # Training mode
        assert model_config_builder is not None
        assert dataset_config_builder is not None
        assert dataloader_config_builder is not None
        assert trainer_config_builder is not None
        assert train_module_config_builder is not None
        config = build_config(
            common=common,
            model_config_builder=model_config_builder,
            dataset_config_builder=dataset_config_builder,
            dataloader_config_builder=dataloader_config_builder,
            trainer_config_builder=trainer_config_builder,
            train_module_config_builder=train_module_config_builder,
            visualize_config_builder=visualize_config_builder,
            overrides=overrides,
        )

    cmd.run(config)
