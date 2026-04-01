import torch


def apply_border_mask(image: torch.Tensor, crop_margin: int) -> torch.Tensor:
    if crop_margin <= 0:
        return image

    height, width = image.shape[-2], image.shape[-1]

    if (2 * crop_margin) >= height or (2 * crop_margin) >= width:
        raise ValueError("crop_margin is too large for the current image dimensions.")

    masked_image = image.clone()
    masked_image[..., :crop_margin, :] = 0
    masked_image[..., -crop_margin:, :] = 0
    masked_image[..., :, :crop_margin] = 0
    masked_image[..., :, -crop_margin:] = 0

    return masked_image
