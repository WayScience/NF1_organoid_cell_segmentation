from typing import Optional, Union

import torch

from .AbstractMetric import AbstractMetric


class Dice(AbstractMetric):
    """
    Computes the dice score and IOU.
    Assumes generated_predictions are raw logits.
    """

    def __init__(
        self,
        mask_idx_mapping: dict[int, str],
        smooth: float = 1e-6,
        use_logits: bool = True,
        prediction_threshold=0.5,
        is_loss: bool = False,
        device: Union[str, torch.device] = "cuda",
    ):
        """
        mask_idx_mapping:
            Contains the mappings from mask indices to mask names.
        """
        super().__init__()
        self.mask_idx_mapping = mask_idx_mapping

        self.mask_weights = torch.ones(3, device=device)

        if self.mask_weights.ndim != 1 or self.mask_weights.shape[0] != 3:
            raise ValueError(
                "The mask_weights torch tensor must have one dimension with three weights."
            )

        if mask_idx_mapping is None and not is_loss:
            raise ValueError(
                "The mask index mapping must be defined if Dice is used as a loss."
            )

        self.mask_weights_sum = self.mask_weights.sum()

        self.smooth = smooth
        self.use_logits = use_logits
        self.prediction_threshold = prediction_threshold
        self.is_loss = is_loss
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.data_split_logging: Optional[str] = None
        self.reset()

    def reset(self):
        self.total_intersection = torch.zeros(3, device=self.device)
        self.total_denominator = torch.zeros(3, device=self.device)
        self.total_union = torch.zeros(3, device=self.device)

    @staticmethod
    def _prepare_loss_mask(
        loss_mask: Optional[torch.Tensor], targets: torch.Tensor
    ) -> torch.Tensor:
        """Validate and broadcast a loss mask to match target shape."""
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
    ) -> dict[str, torch.Tensor] | None:
        """
        data_split_logging should not be defined if computing the loss for backpropagation.

        Dice/IoU statistics are accumulated over valid pixels only when
        ``loss_mask`` is provided.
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

        batch_size, num_channels, z_slices = generated_predictions.shape[:3]

        preds_flat = (
            (generated_predictions > self.prediction_threshold)
            .float()
            .view(batch_size, num_channels, z_slices, -1)
        )
        targets_flat = targets.view(batch_size, num_channels, z_slices, -1)
        mask_flat = mask.view(batch_size, num_channels, z_slices, -1)

        intersection = (preds_flat * targets_flat * mask_flat).sum(dim=(0, 2, 3))
        denominator = ((preds_flat + targets_flat) * mask_flat).sum(dim=(0, 2, 3))
        union = denominator - intersection

        # Smoothing is used here, because this could be a loss so it should be defined.
        if data_split_logging is None:
            dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
            return (self.mask_weights * dice).sum() / self.mask_weights_sum

        self.data_split_logging = data_split_logging

        self.total_intersection += intersection.detach().to(self.device)
        self.total_denominator += denominator.detach().to(self.device)
        self.total_union += union.detach().to(self.device)

        return None

    def get_metric_data(self) -> dict[str, torch.Tensor]:
        total_dice = torch.where(
            self.total_denominator != 0,
            (2.0 * self.total_intersection) / self.total_denominator,
            torch.tensor(0.0, device=self.device),
        )

        average_dice = (self.mask_weights * total_dice).sum() / self.mask_weights_sum

        total_iou = torch.where(
            self.total_union != 0,
            self.total_intersection / self.total_union,
            torch.tensor(0.0, device=self.device),
        )
        average_iou = (self.mask_weights * total_iou).sum() / self.mask_weights_sum

        base_prefix = "_loss_" if self.is_loss else "_"
        component_prefix = f"{base_prefix}component_" if self.is_loss else "_"

        metrics = {
            f"dice_total{base_prefix}{self.data_split_logging}": average_dice.item(),
            f"iou_total_{self.data_split_logging}": average_iou.item(),
        }

        for mask_idx, mask_name in self.mask_idx_mapping.items():
            metrics.update(
                {
                    f"iou_{mask_name}_{self.data_split_logging}": total_iou[
                        mask_idx
                    ].item(),
                    f"dice_{mask_name}{component_prefix}{self.data_split_logging}": total_dice[
                        mask_idx
                    ].item(),
                }
            )
        self.reset()
        return metrics
