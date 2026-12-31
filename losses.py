import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, num_classes: int = 5, gamma: float = 1.11, reduction: str = 'mean', label_smoothing: float = 0.1):
        super(FocalLoss, self).__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        log_probabilities = F.log_softmax(inputs, dim=1)

        # apply label smooth direct to target vectors
        if self.label_smoothing > 0:
            smooth_targets = targets * (1.0 - self.label_smoothing) + (self.label_smoothing / self.num_classes)
        else:
            smooth_targets = targets

        # calculate cross-entropy through vector dot prod
        ce_loss = -(smooth_targets * log_probabilities).sum(dim=1)

        # calculate modulat factor dyn via exp bounds
        pt = torch.exp(-ce_loss)
        mod_factor = torch.pow(1.0 - pt, self.gamma)

        prod = mod_factor * ce_loss

        # reduction factor
        if self.reduction == 'none' or self.reduction is None:
            return prod
        return prod.mean() if self.reduction == 'mean' else prod.sum()
