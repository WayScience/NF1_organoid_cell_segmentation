from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from .AbstractMetric import AbstractMetric


class BCE(AbstractMetric):
    """
    Computes the Binary Cross Entropy from Logits.
    """

    def __init__(
        self,
        mask_idx_mapping: Optional[dict[int, str]] = None,
        is_loss: bool = False,
        use_logits: bool = True,
        device: Union[str, torch.device] = "cuda",
        mask_weights_alpha: Optional[float] = None,
        dataloader: Optional[torch.utils.data.DataLoader] = None,
    ):
        super().__init__()

        self.mask_idx_mapping = mask_idx_mapping

        if dataloader is not None:
            self.mask_weights = self.compute_mask_weights(
                targets=self.sample_dataloader_targets(
                    dataloader=dataloader, num_samples=40
                )
            )

        else:
            self.mask_weights = torch.ones(3, device=device)

        if self.mask_weights.ndim != 1 or self.mask_weights.shape[0] != 3:
            raise ValueError(
                "The mask_weights torch tensor must have one dimension with three weights."
            )

        if mask_idx_mapping is None and not is_loss:
            raise ValueError(
                "The mask index mapping must be defined if BCE is used as a loss."
            )

        self.is_loss = is_loss
        self.use_logits = use_logits
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.mask_weights_alpha = mask_weights_alpha
        self.bce_fn = None
        self.bce_pixel_func = None
        self.next_mask_weights = None

        if self.is_loss:
            bce_fn = nn.BCEWithLogitsLoss if self.use_logits else nn.BCELoss
            self.bce_fn = bce_fn(reduction="none").to(self.device)

        # For accumulating the BCE across pixels
        self.bce_pixel_func = (
            F.binary_cross_entropy_with_logits  # This function is more efficient if using logits
            if self.use_logits
            else F.binary_cross_entropy
        )

        self.reset()

    def compute_mask_weights(self, targets: torch.Tensor):
        class_pixel_sums = targets.sum(dim=(0, 2, 3, 4))
        next_mask_weights = torch.where(
            class_pixel_sums == 0,
            torch.tensor(
                1e-12, device=class_pixel_sums.device, dtype=class_pixel_sums.dtype
            ),
            1.0 / class_pixel_sums,
        )
        return next_mask_weights / next_mask_weights.sum()

    def sample_dataloader_targets(
        self, dataloader: torch.utils.data.DataLoader, num_samples: int
    ):
        torch.manual_seed(0)
        dataset = dataloader.dataset
        idx = torch.randperm(len(dataset))[:num_samples]
        return torch.stack([dataset[i]["target"] for i in idx], dim=0)

    def reset(self):
        self.total_loss = torch.zeros(3, device=self.device)
        self.total_elements = 0

    @staticmethod
    def _prepare_loss_mask(
        loss_mask: Optional[torch.Tensor], targets: torch.Tensor
    ) -> torch.Tensor:
        """Validate and broadcast a loss mask to match target shape.

        Accepts masks shaped ``(B, 1, Z, H, W)`` or ``(B, 1, H, W)`` and
        broadcasts channels to match ``targets``.
        """
        if loss_mask is None:
            return torch.ones_like(targets[:, :1, :, :, :])

        mask = loss_mask.to(device=targets.device, dtype=targets.dtype)

        if mask.ndim == 4:
            mask = mask.unsqueeze(1)

        if mask.ndim != 5:
            raise ValueError("loss_mask must have 4 or 5 dimensions.")

        if mask.shape[0] != targets.shape[0] or mask.shape[2:] != targets.shape[2:]:
            raise ValueError(
                "loss_mask must match targets batch and spatial dimensions."
            )

        if mask.shape[1] not in {1, targets.shape[1]}:
            raise ValueError(
                "loss_mask channel dimension must be 1 or match targets channels."
            )

        if mask.shape[1] == 1:
            mask = mask.expand(-1, targets.shape[1], -1, -1, -1)

        return mask

    def forward(
        self,
        generated_predictions: torch.Tensor,
        targets: torch.Tensor,
        data_split_logging: Optional[str] = None,
        loss_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict[str, torch.Tensor] | torch.Tensor:
        """
        data_split_logging should not be defined if computing the loss for backpropagation.

        Loss is reduced over valid pixels only when ``loss_mask`` is provided.
        """

        if generated_predictions.shape != targets.shape:
            raise ValueError(
                "The generated predictions and targets must be the same shape."
            )

        if data_split_logging is None and not self.is_loss:
            raise ValueError(
                "If the metric is not a loss, then it must be used for logging."
            )

        if generated_predictions.ndim == 4:
            generated_predictions = generated_predictions.unsqueeze(0)
            targets = targets.unsqueeze(0)

        mask = self._prepare_loss_mask(loss_mask=loss_mask, targets=targets)

        # Exponential Moving Average of semantic mask pixel frequencies
        if self.mask_weights_alpha is not None:
            self.next_mask_weights = self.compute_mask_weights(targets=targets)
            self.mask_weights = (self.mask_weights_alpha * self.next_mask_weights) + (
                (1 - self.mask_weights_alpha) * self.mask_weights
            )

        if data_split_logging is None:
            bce_losses = self.bce_fn(generated_predictions, targets)
            masked_losses = bce_losses * mask
            valid_elements = mask.sum(dim=(0, 2, 3, 4)).clamp_min(1e-12)
            per_mask_losses = masked_losses.sum(dim=(0, 2, 3, 4)) / valid_elements
            return (self.mask_weights * per_mask_losses).sum()

        bce_func = self.bce_fn if data_split_logging is None else self.bce_pixel_func

        per_mask_losses = bce_func(
            generated_predictions,
            targets,
            reduction="none",
        )

        self.data_split_logging = data_split_logging

        masked_losses = per_mask_losses * mask
        self.total_loss += masked_losses.sum(dim=(0, 2, 3, 4)).detach()
        self.total_elements += mask[:, 0, :, :, :].sum().item()

        return None

    def get_metric_data(self) -> dict[str, torch.Tensor]:
        average_loss = (
            self.total_loss / self.total_elements
            if self.total_elements > 0
            else torch.zeros(3, device=self.device)
        )

        metrics = {}
        base_prefix = "_loss_" if self.is_loss else "_"
        component_prefix = f"{base_prefix}component_" if self.is_loss else "_"

        if self.total_elements > 0:
            bce_total = (self.mask_weights * self.total_loss).sum() / (
                3 * self.total_elements
            )
        else:
            bce_total = torch.tensor(0.0, device=self.device)

        metrics[f"bce_total{base_prefix}{self.data_split_logging}"] = bce_total.item()

        for mask_idx, mask_name in self.mask_idx_mapping.items():
            if self.total_elements > 0:
                value = average_loss[mask_idx]
            else:
                value = torch.tensor(0.0, device=self.device)

            metrics[f"bce_{mask_name}{component_prefix}{self.data_split_logging}"] = (
                value.item()
            )

        self.reset()
        return metrics
