import contextlib
import pathlib
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
import tifffile
import torch

from .image_padding_specs import compute_patch_mapping
from .border_mask import apply_border_mask
from .save_utils import save_image_locally, save_image_mlflow


class SaveWholeSlices:
    """
    Save whole-volume inputs and segmentation outputs.

    Inputs are saved at full spatial extent, while target and generated
    segmentation outputs are masked at the crop-margin border.
    """

    def __init__(
        self,
        image_dataset: torch.utils.data.Dataset,
        image_dataset_idxs: list[int],
        image_specs: dict[str, Any],
        stride: tuple[int],
        crop_shape: tuple[int],
        mask_idx_mapping: dict[int, str],
        pad_mode="reflect",
        image_postprocessor: Any = lambda x: x,
        local_save_path: Optional[pathlib.Path] = None,
        accumulation_dtype: Optional[torch.dtype] = None,
        use_amp_for_prediction: bool = True,
    ):
        self.image_dataset = image_dataset
        self.image_dataset_idxs = image_dataset_idxs
        self.image_specs = image_specs
        self.stride = stride
        self.crop_shape = crop_shape
        self.mask_idx_mapping = mask_idx_mapping
        self.pad_mode = pad_mode
        self.image_postprocessor = image_postprocessor
        self.local_save_path = local_save_path
        self.accumulation_dtype = accumulation_dtype
        self.use_amp_for_prediction = use_amp_for_prediction

        self.pad_width, self.original_crop_coords = None, None
        self.epoch = None
        self.crop_margin = image_specs.get("crop_margin", 0)

    def compute_padded_valid_mask(
        self,
        padded_image_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Build a padded valid-region mask used during prediction stitching.

        The mask is defined in padded image coordinates and excludes the outer
        H/W border by ``crop_margin`` within the original (unpadded) field of view.
        Z slices are not margin-masked.
        """
        if self.original_crop_coords is None:
            raise ValueError("original_crop_coords must be set before prediction")

        valid_mask = torch.zeros(padded_image_shape, dtype=dtype, device=device)

        z_slice = self.original_crop_coords[1]
        height_slice = self.original_crop_coords[2]
        width_slice = self.original_crop_coords[3]

        z_start, z_end = z_slice.start, z_slice.stop
        h_start, h_end = height_slice.start, height_slice.stop
        w_start, w_end = width_slice.start, width_slice.stop

        if self.crop_margin <= 0:
            valid_mask[z_start:z_end, h_start:h_end, w_start:w_end] = 1.0
            return valid_mask

        if (h_end - h_start) <= (2 * self.crop_margin) or (w_end - w_start) <= (
            2 * self.crop_margin
        ):
            raise ValueError(
                "crop_margin is too large for the whole-image spatial dimensions."
            )

        valid_mask[
            z_start:z_end,
            h_start + self.crop_margin : h_end - self.crop_margin,
            w_start + self.crop_margin : w_end - self.crop_margin,
        ] = 1.0

        return valid_mask

    def predict_target(
        self, padded_image: torch.Tensor, model: torch.nn.Module
    ) -> torch.Tensor:
        """
        padded_image:
            Expects image of shape: (Z, H, W)
            Z -> Number of Z slices
            H -> Image Height
            W -> Image Width

        Notes
        -----
        Patch predictions are stitched by weighted averaging. Both accumulated
        predictions and accumulation weights are masked so only valid pixels
        (as defined by ``crop_margin``) contribute to the final output.
        """

        accumulation_dtype = self.accumulation_dtype
        if accumulation_dtype is None:
            accumulation_dtype = (
                torch.float16 if padded_image.device.type == "cuda" else torch.float32
            )

        if padded_image.device.type != "cuda" and accumulation_dtype == torch.float16:
            accumulation_dtype = torch.float32

        output = torch.zeros(
            (3, *padded_image.shape),
            dtype=accumulation_dtype,
            device=padded_image.device,
        )
        weight = torch.zeros_like(output)
        valid_mask = self.compute_padded_valid_mask(
            padded_image_shape=padded_image.shape,
            device=padded_image.device,
            dtype=accumulation_dtype,
        )

        spatial_ranges = [
            range(0, s - c + 1, st)
            for s, c, st in zip(padded_image.shape, self.crop_shape, self.stride)
        ]

        for idx in torch.cartesian_prod(
            *[torch.tensor(list(r)) for r in spatial_ranges]
        ):
            start = idx.tolist()
            end = [s + c for s, c in zip(start, self.crop_shape)]

            slices = tuple(slice(s, e) for s, e in zip(start, end))
            crop = padded_image[slices].unsqueeze(0)  # add batch dim

            use_autocast = (
                self.use_amp_for_prediction and padded_image.device.type == "cuda"
            )
            amp_ctx = (
                torch.autocast(device_type="cuda", enabled=True)
                if use_autocast
                else contextlib.nullcontext()
            )
            with torch.no_grad(), amp_ctx:
                generated_prediction = self.image_postprocessor(
                    generated_prediction=model(crop)
                ).squeeze(0)
                generated_prediction = generated_prediction.to(dtype=accumulation_dtype)

            # Keep only valid contributions while stitching overlapped patches.
            crop_valid_mask = valid_mask[slices].unsqueeze(0)
            all_slices = (slice(None), *slices)
            output[all_slices] += generated_prediction * crop_valid_mask
            weight[all_slices] += crop_valid_mask

        valid_weight = weight > 0
        output = torch.where(
            valid_weight,
            output / weight.clamp_min(1e-6),
            output,
        )

        return output[self.original_crop_coords].to(dtype=torch.float32)

    def pad_image(self, input_image: torch.Tensor) -> torch.Tensor:
        """
        input_image:
            Expects image of shape: (Z, H, W)
            Z -> Number of Z slices
            H -> Image Height
            W -> Image Width
        """

        padded_image = np.pad(
            input_image.detach().cpu().numpy(),
            pad_width=self.pad_width,
            mode=self.pad_mode,
        )

        padded_image = torch.from_numpy(padded_image).to(
            dtype=torch.float32, device=input_image.device
        )

        return padded_image

    def save_image(
        self,
        image_path: pathlib.Path,
        image_type: str,
        image: torch.Tensor,
    ) -> bool:
        """
        - Determines if the image is completely black or not.
        - Saves images in the correct format to the hardcoded path.
        """

        if not ((image > 0.0) & (image < 1.0)).any():
            if image_type == "input":
                raise ValueError("Pixels should be between 0 and 1 in the input image")

        if image_type == "target":
            image = (image != 0).float()

        image = (image * 255).byte().cpu().numpy()

        # Black images will not be saved
        if np.max(image) == 0:
            return False

        image_suffix = ".tiff" if ".tif" in image_path.suffix else image_path.suffix

        fov_well_name = image_path.parent.name
        patient_name = image_path.parents[2].name

        save_image_path_folder = f"{patient_name}/{fov_well_name}"
        save_image_path_folder = (
            f"whole_images/epoch_{self.epoch:02}/{save_image_path_folder}"
            if self.epoch is not None
            else save_image_path_folder
        )

        if self.local_save_path is None:
            save_func = save_image_mlflow

        else:
            save_image_path_folder = self.local_save_path / save_image_path_folder
            save_func = save_image_locally

        if image_type == "input":
            filename = f"3D_{image_type}_{image_path.stem}{image_suffix}"
            save_func(
                image=image,
                save_image_path_folder=save_image_path_folder,
                image_filename=filename,
            )
        else:
            for mask_idx, mask_name in self.mask_idx_mapping.items():
                filename = (
                    f"3D_{image_type}_{mask_name}_{image_path.stem}{image_suffix}"
                )
                save_func(
                    image=image[mask_idx, ::],
                    save_image_path_folder=save_image_path_folder,
                    image_filename=filename,
                )

        return True

    def __call__(
        self,
        model: torch.nn.Module,
        epoch: Optional[int] = None,
    ) -> None:
        self.epoch = epoch
        for sample_idx in self.image_dataset_idxs:
            image_sample = self.image_dataset[sample_idx]
            self.image_specs["image_shape"][0] = tifffile.imread(
                image_sample["input_path"]
            ).shape[0]

            # For computing image padding and original crop coordinates
            # Only the z-padding and the z-crop coordinates need to be computed
            # each time, because the number of z-slices isn't consistent across
            # 3D images.
            self.pad_width, self.original_crop_coords = compute_patch_mapping(
                image_specs=self.image_specs,
                crop_shape=self.crop_shape,
                stride=self.stride,
                pad_slices=True,
            )

            masked_target = apply_border_mask(
                image=image_sample["target"], crop_margin=self.crop_margin
            )

            sample_image = self.save_image(
                image_path=image_sample["target_path"],
                image_type="target",
                image=masked_target,
            )

            # Only save these images if the segmentation mask isn't black
            # We expect the model to generate black segmentation crops,
            # which will present regardless of whether or not the whole segmented image
            # is black or not.
            if sample_image:
                padded_image = self.pad_image(input_image=image_sample["input"])

                prediction_start_time = time.perf_counter()
                generated_prediction = self.predict_target(
                    padded_image=padded_image, model=model
                )

                self.save_image(
                    image_path=image_sample["input_path"],
                    image_type="input",
                    image=image_sample["input"],
                )

                self.save_image(
                    image_path=image_sample["target_path"],
                    image_type="generated-prediction",
                    image=generated_prediction,
                )
