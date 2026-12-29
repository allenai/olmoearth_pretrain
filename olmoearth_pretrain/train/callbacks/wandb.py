"""OlmoEarth Pretrain specific wandb callback."""

import logging
import os
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from olmo_core.distributed.utils import get_rank
from olmo_core.exceptions import OLMoEnvironmentError
from olmo_core.train.callbacks.beaker import BeakerCallback
from olmo_core.train.callbacks.wandb import WANDB_API_KEY_ENV_VAR, WandBCallback
from tqdm import tqdm

from olmoearth_pretrain._compat import deprecated_class_alias as _deprecated_class_alias
from olmoearth_pretrain.data.constants import IMAGE_TILE_SIZE, Modality
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoader
from olmoearth_pretrain.data.dataset import GetItemArgs, OlmoEarthDataset
from olmoearth_pretrain.data.utils import (
    plot_latlon_distribution,
    plot_modality_data_distribution,
)

logger = logging.getLogger(__name__)

# The longest the end of a run waits for a background W&B init (on_error, close) and for
# the deferred Beaker calls (post_train). These run after the time budget's watchdogs
# are off, within its reserve (FR_RESERVE_S, as low as 45 s), so a hung network call
# must not hold the job: past this the wait is logged and skipped.
END_OF_RUN_WAIT_S = 10.0


def get_sample_data_for_histogram(
    dataset: OlmoEarthDataset, num_samples: int = 100, num_values: int = 100
) -> dict[str, Any]:
    """Get the sample data per modality per band for showing the histogram.

    Args:
        dataset: The dataset to sample from.
        num_samples: The number of samples to sample from the dataset.
        num_values: The number of values to sample from each modality per band.

    Returns:
        dict: A dictionary containing the sample data per modality per band.
    """
    if num_samples > len(dataset):
        raise ValueError(
            f"num_samples {num_samples} is greater than the number of samples in the dataset {len(dataset)}"
        )
    indices_to_sample = random.sample(list(range(len(dataset))), k=num_samples)
    sample_data: dict[str, Any] = {}

    # Assume samples could include different modalities and bands
    # TODO: compute the histogram for each modality and band directly
    for i in tqdm(indices_to_sample):
        get_item_args = GetItemArgs(idx=i, patch_size=1, sampled_hw_p=IMAGE_TILE_SIZE)
        _, sample = dataset[get_item_args]
        for modality in sample.modalities:
            if modality == "latlon":
                continue
            modality_data = sample.as_dict()[modality]
            if modality_data is None:
                continue
            modality_spec = Modality.get(modality)
            modality_bands = modality_spec.band_order
            if modality not in sample_data:
                sample_data[modality] = {band: [] for band in modality_bands}
            # for each band, flatten the data and extend the list
            for idx, band in enumerate(modality_bands):
                sample_data[modality][band].extend(
                    random.sample(
                        modality_data[:, :, :, idx].flatten().tolist(), num_values
                    )
                )
    return sample_data


@dataclass
class OlmoEarthWandBCallback(WandBCallback):
    """OlmoEarth Pretrain specific wandb callback."""

    upload_dataset_distribution_pre_train: bool = True
    upload_modality_data_band_distribution_pre_train: bool = False
    restart_on_same_run: bool = True
    # Optional explicit path to the file storing this run's wandb id. When set,
    # the run always resumes from (and writes) this id. This lets multiple
    # separate jobs (e.g. the in-loop beaker eval jobs) share one wandb run id so
    # their metrics consolidate into a single run instead of one run per job.
    runid_path: str | None = None
    # Start-up (default off): wandb.init runs in a background thread from pre_train,
    # overlapping the train module's pre_train (the lean path's compile warm-ups)
    # instead of blocking for its ~20 s; every later use of the run waits for it.
    # Pair it with DeferredBeakerCallback (the Beaker callback reads the run in its
    # pre_train).
    background_init: bool = False

    def __post_init__(self) -> None:
        """No background init yet (its thread and error are not config fields)."""
        self._init_thread: threading.Thread | None = None
        self._init_error: BaseException | None = None

    @property
    def run(self) -> Any:
        """The W&B run (once a background init has finished)."""
        self.wait_for_init()
        return super().run

    def wait_for_init(self) -> None:
        """Wait for a background ``wandb.init``; raise, at every call, if it failed."""
        if not self._init_ok():
            raise RuntimeError("background W&B init failed") from self._init_error

    def _init_ok(self, timeout: float | None = None) -> bool:
        """Wait for a background init (not from its own thread); False if it failed.

        ``timeout`` (None: no limit): also False if the init is still running then.
        """
        thread = self._init_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
            if thread.is_alive():
                logger.warning(
                    f"W&B init still running after {timeout:.0f}s; not finishing the run"
                )
                return False
        return self._init_error is None

    def pre_train(self) -> None:
        """Init the W&B run (in a background thread with ``background_init``)."""
        if not (self.enabled and get_rank() == 0):
            return
        if not self.background_init:
            self._init_run()
            return

        def init() -> None:
            try:
                self._init_run()
            except BaseException as exc:  # noqa: BLE001 - raised by wait_for_init
                self._init_error = exc

        self._init_thread = threading.Thread(
            target=init, name="wandb-init", daemon=True
        )
        self._init_thread.start()

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        """Log (after a background init)."""
        self.wait_for_init()
        super().log_metrics(step, metrics)

    def post_step(self) -> None:
        """The cancel check (after a background init)."""
        self.wait_for_init()
        super().post_step()

    def on_error(self, exc: BaseException) -> None:
        """Finish the run as failed (none to finish if a background init failed)."""
        if self._init_ok(END_OF_RUN_WAIT_S):
            super().on_error(exc)

    def close(self) -> None:
        """Finish the run (none to finish if a background init failed or hangs)."""
        if self._init_ok(END_OF_RUN_WAIT_S):
            super().close()

    def _init_run(self) -> None:
        """``wandb.init`` (resuming this run's id) and the optional pre-train uploads."""
        if self.enabled and get_rank() == 0:
            self.wandb
            if WANDB_API_KEY_ENV_VAR not in os.environ:
                raise OLMoEnvironmentError(f"missing env var '{WANDB_API_KEY_ENV_VAR}'")

            wandb_dir = Path(self.trainer.save_folder) / "wandb"
            wandb_dir.mkdir(parents=True, exist_ok=True)
            resume_id = None
            # A shared runid_path (set for in-loop beaker eval jobs) makes every
            # job resume one wandb run; otherwise fall back to the per-run file
            # when restart_on_same_run is set.
            runid_file = (
                Path(self.runid_path)
                if self.runid_path
                else wandb_dir / "wandb_runid.txt"
            )
            use_runid_file = self.runid_path is not None or self.restart_on_same_run
            if use_runid_file and runid_file.exists():
                resume_id = runid_file.read_text().strip()

            self.wandb.init(
                dir=wandb_dir,
                project=self.project,
                entity=self.entity,
                group=self.group,
                name=self.name,
                tags=self.tags,
                notes=self.notes,
                config=self.config,
                id=resume_id,
                resume="allow",
                settings=self.wandb.Settings(init_timeout=240),
            )

            if not resume_id and use_runid_file:
                runid_file.parent.mkdir(parents=True, exist_ok=True)
                runid_file.write_text(self.run.id)

            self._run_path = self.run.path  # type: ignore
            if self.upload_dataset_distribution_pre_train:
                assert isinstance(self.trainer.data_loader, OlmoEarthDataLoader)
                dataset = self.trainer.data_loader.dataset
                logger.info("Gathering locations of entire dataset")
                latlons = dataset.latlon_distribution
                assert latlons is not None
                # this should just be a general utility function
                logger.info(f"Uploading dataset distribution to wandb: {latlons.shape}")
                fig = plot_latlon_distribution(
                    latlons, "Geographic Distribution of Dataset"
                )
                # Log to wandb
                self.wandb.log(
                    {
                        "dataset/pretraining_geographic_distribution": self.wandb.Image(
                            fig
                        )
                    }
                )
                plt.close(fig)
                # Delete the latlon distribution from the dataset so it doesn't get pickled into data worker processes
                del dataset.latlon_distribution
                if self.upload_modality_data_band_distribution_pre_train:
                    logger.info("Gathering normalized data distribution")
                    sample_data = get_sample_data_for_histogram(dataset)
                    for modality, modality_data in sample_data.items():
                        fig = plot_modality_data_distribution(modality, modality_data)
                        self.wandb.log(
                            {
                                f"dataset/pretraining_{modality}_distribution": self.wandb.Image(
                                    fig
                                )
                            }
                        )
                        plt.close(fig)


@dataclass
class DeferredBeakerCallback(BeakerCallback):
    """olmo-core's Beaker callback with its pre_train in a background thread.

    For :attr:`OlmoEarthWandBCallback.background_init`: the Beaker callback's pre_train
    reads the W&B run (the Beaker URL goes into the run's config, the run's URL into the
    Beaker description), so in the trainer's thread it would wait for the background
    init. Here it runs in its own thread (and waits there); the progress updates of
    ``post_step`` are skipped until it is done. The description updates also run in a
    thread of their own (one at a time), not in the trainer's bookkeeping pool, whose
    shutdown would wait for a hung call. ``post_train`` waits up to
    :data:`END_OF_RUN_WAIT_S` in all for pre_train and the final update, then moves on.
    """

    def __post_init__(self) -> None:
        """No pre_train or description-update thread yet."""
        self._pre_train_thread: threading.Thread | None = None
        self._update_thread: threading.Thread | None = None

    def pre_train(self) -> None:
        """Run olmo-core's pre_train in a background thread."""
        self._pre_train_thread = threading.Thread(
            target=self._pre_train, name="beaker-pre-train", daemon=True
        )
        self._pre_train_thread.start()

    def _pre_train(self) -> None:
        try:
            super().pre_train()
        except Exception:
            logger.exception("Beaker callback pre_train failed (cosmetic, continuing)")

    def post_step(self) -> None:
        """olmo-core's progress update, once pre_train is done."""
        thread = self._pre_train_thread
        if thread is None or not thread.is_alive():
            super().post_step()

    def post_train(self) -> None:
        """Wait for pre_train, then olmo-core's final update (bounded, see the class)."""
        deadline = time.monotonic() + END_OF_RUN_WAIT_S

        def done(thread: threading.Thread | None) -> bool:
            if thread is not None:
                thread.join(max(0.0, deadline - time.monotonic()))
            return thread is None or not thread.is_alive()

        # pre_train (which ends with an update), then any update still running.
        if not (done(self._pre_train_thread) and done(self._update_thread)):
            logger.warning(
                f"Beaker calls still running after {END_OF_RUN_WAIT_S:.0f}s; skipping "
                "the final description update"
            )
            return
        super().post_train()
        if not done(self._update_thread):
            logger.warning("Beaker final description update still running; not waiting")

    def _update(self) -> None:
        """olmo-core's description update, in a daemon thread (skipped while one runs)."""
        if self._update_thread is not None and self._update_thread.is_alive():
            return
        self._update_thread = threading.Thread(
            target=self._set_description_logged, name="beaker-update", daemon=True
        )
        self._update_thread.start()
        self._last_update = time.monotonic()

    def _set_description_logged(self) -> None:
        try:
            self._set_description()
        except Exception:
            logger.exception("Beaker description update failed (cosmetic, continuing)")


HeliosWandBCallback = _deprecated_class_alias(
    OlmoEarthWandBCallback, "helios.train.callbacks.wandb.HeliosWandBCallback"
)
