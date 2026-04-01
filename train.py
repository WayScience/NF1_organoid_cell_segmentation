import argparse
import pathlib
import random
from typing import Any, Callable

import joblib
import mlflow
import numpy as np
import optuna
import torch

from callbacks.Callbacks import Callbacks
from callbacks.utils.SampleImages import SampleImages
from callbacks.utils.SaveEpochSlices import SaveEpochSlices
from callbacks.utils.SaveWholeSlices import SaveWholeSlices
from datasets.dataset_00.CellSlicetoSliceDataset import CellSlicetoSliceDataset
from datasets.dataset_00.utils.image_metadata import get_image_paths, get_image_specs
from datasets.dataset_00.utils.ImagePostProcessor import ImagePostProcessor
from datasets.dataset_00.utils.ImagePreProcessor import ImagePreProcessor
from datasets.dataset_00.utils.ImageSelector import ImageSelector
from datasets.dataset_01.AllSlicesDataset import AllSlicesDataset
from datasets.dataset_01.utils.image_selection import select_unique_image_idxs
from metrics.BCE import BCE
from metrics.ConfusionMetrics import ConfusionMetrics
from metrics.Dice import Dice
from models.UNet import UNet
from splitters.HashSplitter import HashSplitter
from trainers.UNetTrainer import UNetTrainer

# %%


parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--n-trials", type=int, default=4)
parser.add_argument("--max-train-batches", type=int, default=-1)
parser.add_argument("--max-eval-batches", type=int, default=-1)
parser.add_argument("--enable-image-savers", type=int, choices=[0, 1], default=1)
args = parser.parse_args()

max_train_batches = None if args.max_train_batches <= 0 else args.max_train_batches
max_eval_batches = None if args.max_eval_batches <= 0 else args.max_eval_batches


class OptimizationManager:
    """
    Optuna objective function with MLflow logging.
    """

    def __init__(
        self,
        trainer: Any,
        hash_splitter: Any,
        dataset: Any,
        callbacks_args: dict[str, Any],
        model_factory: Callable[[], torch.nn.Module],
        **trainer_kwargs,
    ):
        self.trainer = trainer
        self.hash_splitter = hash_splitter
        self.dataset = dataset
        self.callbacks_args = callbacks_args
        self.model_factory = model_factory
        self.trainer_kwargs = trainer_kwargs

    def __call__(self, trial):
        """
        mask_idx_mapping is a global variable.
        """
        batch_size = trial.suggest_int("batch_size", 4, 13)
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)

        train_dataloader, val_dataloader, test_dataloader = self.hash_splitter(
            batch_size=batch_size
        )
        self.trainer_kwargs["train_dataloader"] = train_dataloader
        self.trainer_kwargs["val_dataloader"] = val_dataloader

        model = self.model_factory()
        self.trainer_kwargs["model"] = model

        optimizer_params = {
            "params": model.parameters(),
            "lr": lr,
            "betas": (0.5, 0.999),
        }

        loss_trainer = BCE(
            is_loss=True,
            use_logits=True,
            device=device,
            dataloader=train_dataloader,
        )

        # We do not care about the gradient stability when evaluating performance
        # This is for recording BCE in mlflow instead of calculating the loss for model updates
        loss_callbacks = BCE(
            mask_idx_mapping=mask_idx_mapping,
            is_loss=True,
            use_logits=True,
            device=device,
        )

        metrics = [
            Dice(
                mask_idx_mapping=mask_idx_mapping,
                use_logits=False,
                prediction_threshold=0.5,
                is_loss=False,
                device=device,
            ),
            ConfusionMetrics(
                mask_idx_mapping=mask_idx_mapping,
                prediction_threshold=0.5,
                device=device,
            ),
        ]

        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
            optimizer = torch.optim.Adam(**optimizer_params)
            self.trainer_kwargs["model_optimizer"] = optimizer

            opt_params = optimizer.param_groups[0].copy()
            del opt_params["params"]
            mlflow.log_params({f"optimizer_{k}": v for k, v in opt_params.items()})
            mlflow.log_param("batch_size", batch_size)
            mlflow.set_tag("optimizer_class", optimizer.__class__.__name__.lower())

            self.trainer_kwargs["callbacks"] = Callbacks(
                **self.callbacks_args | {"metrics": metrics, "loss": loss_callbacks}
            )

            trainer_obj = self.trainer(
                **self.trainer_kwargs | {"model_loss": loss_trainer}
            )
            trainer_obj.train()

            return trainer_obj.best_loss_value


# %% [markdown]
# # Inputs
# %%

big_drive_path = pathlib.Path("big_drive")
root_data_path = (big_drive_path / "NF1_organoid_cell_segmentation").resolve(
    strict=True
)

cache_image_path = big_drive_path / "cached_NF1_organoid_processed_patients"
crop_image_cache_path = cache_image_path / "crop_image_cache"
whole_image_cache_path = cache_image_path / "whole_image_cache"

# The following patient tumor datasets were moved to the holdout set:
# NF0016_T1 because it has the fewest number of FOVs and
# NF0014_T1, because it had the fewest number of FOVs for a single tumor.
# The yokogawa-imaged NF0037_T1 patient, because the acquisition was different.
excluded_data = ["NF0016_T1", "NF0037_T1_CQ1", "NF0014_T1"]

patient_folders = [
    p
    for p in root_data_path.iterdir()
    if p.is_dir() and not any(s in p.name for s in excluded_data)
]
# %%

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

mlflow.log_param("random_seed", 0)

description = """
Optimization of the first semantic segmentation model with the following:
- UNet Generator
- One-to-One slice segmentation mask prediction
- Multiple segmentation masks: background, inner-cell, and cell-boundary
- Does not perform any QC or filtering of image or filtering of slices
- Trained on all slices
- Each input slice is normalized
- Each input is padded to preserve dimensionality (the height and width dimensions will now be divisible by 16)
"""
mlflow.set_tag("mlflow.note.content", description)

# %%

image_paths = get_image_paths(patient_folders=patient_folders)

# Crop margin specifies the cell boundary pixel thickness, because
# there is no way to know what semantic class the pixels of the boarders
# of images belong to.
image_specs = get_image_specs(image_paths=image_paths, crop_margin=2)

# %%

input_crop_shape = (3, 512, 512)

img_selector = ImageSelector(
    input_crop_shape=input_crop_shape,
    target_crop_shape=(1, 512, 512),
    image_specs=image_specs,
    slice_stride=1,
    crop_stride=512,
    device=device,
)

crop_image_preprocessor = ImagePreProcessor(image_specs=image_specs, device=device)
image_postprocessor = ImagePostProcessor()

whole_image_preprocessor = ImagePreProcessor(image_specs=image_specs, device=device)

crop_image_dataset = CellSlicetoSliceDataset(
    image_paths=image_paths,
    image_specs=image_specs,
    image_selector=img_selector,
    image_preprocessor=crop_image_preprocessor,
    image_cache_path=crop_image_cache_path,
)

whole_image_dataset = AllSlicesDataset(
    dataset=crop_image_dataset,
    image_specs=image_specs,
    image_preprocessor=whole_image_preprocessor,
    image_cache_path=whole_image_cache_path,
)

# %%

hash_splitter = HashSplitter(
    dataset=crop_image_dataset,
    train_frac=0.8,
    val_frac=0.1,
)

# Batch size is arbitrary here, it is just to sample images, which won't change with batch_size
_, val_dataloader, _ = hash_splitter(batch_size=10)

# Select image crops to save after each epoch
crop_dataset_idxs = SampleImages(datastruct=val_dataloader, image_fraction=1 / 512)()

# This mapping depends on the instance to semantic segmentation code
mask_idx_mapping = {0: "background", 1: "inner-cell", 2: "cell-boundary"}

image_prediction_saver = SaveEpochSlices(
    image_dataset=val_dataloader.dataset.dataset,
    image_specs=image_specs,
    mask_idx_mapping=mask_idx_mapping,
    image_postprocessor=image_postprocessor,
    image_dataset_idxs=crop_dataset_idxs,
)

unique_crop_dataset_idxs = select_unique_image_idxs(
    image_dataset_idxs=crop_dataset_idxs, image_dataset=crop_image_dataset
)

# Select images to save after each epoch from the unique crop dataset indices
image_dataset_idxs = SampleImages(
    datastruct=crop_image_dataset,
    image_fraction=1 / 2,
    dataset_idxs=unique_crop_dataset_idxs,
)()

whole_image_saver = SaveWholeSlices(
    image_dataset=whole_image_dataset,
    image_dataset_idxs=image_dataset_idxs,
    image_specs=image_specs,
    stride=(1, 256, 256),
    crop_shape=input_crop_shape,
    mask_idx_mapping=mask_idx_mapping,
    pad_mode="reflect",
    image_postprocessor=image_postprocessor,
)

# %%

callbacks_args = {
    "early_stopping_counter_threshold": 5,
    "image_savers": (
        [image_prediction_saver, whole_image_saver]
        if args.enable_image_savers == 1
        else None
    ),
    "image_postprocessor": image_postprocessor,
    "max_eval_batches": max_eval_batches,
}

# %%

optimization_manager = OptimizationManager(
    trainer=UNetTrainer,
    hash_splitter=hash_splitter,
    dataset=crop_image_dataset,
    callbacks_args=callbacks_args,
    model_factory=lambda: UNet(in_channels=3, out_channels=3),
    epochs=args.epochs,
    max_train_batches=max_train_batches,
)

study = optuna.create_study(study_name="model_training", direction="minimize")
study.optimize(optimization_manager, n_trials=args.n_trials)

# %%

joblib.dump(study, "optuna_study.joblib")
mlflow.log_artifact("optuna_study.joblib")
