import pathlib
import tempfile
from typing import Any, Optional

import mlflow
import numpy as np
import tifffile
import torch

from .save_utils import save_image_mlflow
from .border_mask import apply_border_mask


class SaveEpochSlices:
    """
    Save crop-level images for inspection during training.

    Inputs are saved unmasked for context. Target and generated segmentation
    outputs are saved with crop-margin border masking.
    """

    def __init__(
        self,
        image_dataset: torch.utils.data.Dataset,
        image_specs: dict[str, Any],
        mask_idx_mapping: dict[int, str],
        image_postprocessor: Any = lambda x: x,
        image_dataset_idxs: Optional[list[int]] = None,
    ) -> None:
        self.image_dataset = image_dataset
        self.crop_margin = image_specs.get("crop_margin", 0)
        self.mask_idx_mapping = mask_idx_mapping
        self.image_dataset_idxs = image_dataset_idxs
        self.crop_key_order = ["height_start", "height_end", "width_start", "width_end"]
        self.image_postprocessor = image_postprocessor

        self.epoch = None
        self.metadata = None

        self.image_dataset_idxs = (
            range(len(image_dataset))
            if image_dataset_idxs is None
            else image_dataset_idxs
        )

    def save_image(
        self,
        image_path: pathlib.Path,
        image_type: str,
        image: torch.Tensor,
    ) -> bool:
        if not ((image > 0.0) & (image < 1.0)).any():
            if image_type == "input":
                raise ValueError("Pixels should be between 0 and 1 in the input image")

        if image_type == "target":
            image = (image != 0).float()

        image = (image * 255).byte().cpu().numpy()

        # Black segmentation masks will not be saved
        if np.max(image) == 0:
            return False

        input_slices_name = "_".join(map(str, self.metadata["Metadata_Input_Slices"]))
        target_slices_name = "_".join(map(str, self.metadata["Metadata_Target_Slices"]))

        crop_name = "_".join(
            str(self.metadata["Metadata_Crop_Coordinates"][k])
            for k in self.crop_key_order
        )

        image_suffix = ".tiff" if ".tif" in image_path.suffix else image_path.suffix

        fov_well_name = image_path.parent.name
        patient_name = image_path.parents[2].name

        save_image_path_folder = f"cropped_images/epoch_{self.epoch:02}/{patient_name}/{fov_well_name}/{input_slices_name}__{target_slices_name}/{crop_name}"

        if image_type == "input":
            image_filename = f"3D_{image_type}_{image_path.stem}{image_suffix}"
            save_image_mlflow(
                image=image,
                save_image_path_folder=save_image_path_folder,
                image_filename=image_filename,
            )
        else:
            for mask_idx, mask_name in self.mask_idx_mapping.items():
                image_filename = (
                    f"3D_{image_type}_{mask_name}_{image_path.stem}{image_suffix}"
                )
                save_image_mlflow(
                    image=image[mask_idx],
                    save_image_path_folder=save_image_path_folder,
                    image_filename=image_filename,
                )

        return True

    def predict_target(
        self, image: torch.Tensor, model: torch.nn.Module
    ) -> torch.Tensor:
        with torch.no_grad():
            prediction = model(image.unsqueeze(0)).squeeze(0)
        return self.image_postprocessor(prediction)

    def __call__(self, model: torch.nn.Module, epoch: int) -> None:
        """Save selected crop samples for an epoch."""
        self.epoch = epoch
        for sample_idx in self.image_dataset_idxs:
            sample = self.image_dataset[sample_idx]
            self.metadata = sample["metadata"]

            # Mask uncertain segmentation borders for artifact consistency.
            masked_target = apply_border_mask(
                image=sample["target"], crop_margin=self.crop_margin
            )

            sample_image = self.save_image(
                image_path=sample["target_path"],
                image_type="target",
                image=masked_target,
            )

            # Only save these images if the segmentation mask isn't black
            if sample_image:
                self.save_image(
                    image_path=sample["input_path"],
                    image_type="input",
                    image=sample["input"],
                )

                generated_prediction = self.predict_target(
                    image=sample["input"], model=model
                )
                # Keep full input context, but save masked segmentation outputs.
                generated_prediction = apply_border_mask(
                    image=generated_prediction, crop_margin=self.crop_margin
                )

                self.save_image(
                    image_path=sample["target_path"],
                    image_type="generated-prediction",
                    image=generated_prediction,
                )
