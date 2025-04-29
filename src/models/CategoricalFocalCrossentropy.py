import torch
import torch.nn as nn
import torch.nn.functional as F

class CategoricalFocalCrossentropy(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha (list or Tensor): Class weights. Use this for class imbalance. Defaults to None.
            gamma (float): Focusing parameter. Defaults to 2.0.
            reduction (str): Reduction method ('none', 'mean', 'sum'). Defaults to 'mean'.
        """
        super(CategoricalFocalCrossentropy, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        #if isinstance(alpha,(float,int)): self.alpha = torch.Tensor([alpha,1-alpha])
        #if isinstance(alpha,list): self.alpha = torch.Tensor(alpha)
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits (Tensor): Raw model outputs of shape (batch_size, num_classes).
            targets (Tensor): One-hot encoded true labels of shape (batch_size, num_classes).
        """
        # Convert logits to probabilities
        probs = F.softmax(logits, dim=1)
        
        # Clip probabilities to avoid log(0)
        probs = torch.clamp(probs, min=1e-8, max=1.0)
        
        # Calculate focal loss
        targets = targets.float()
        ce_loss = -targets * torch.log(probs)  # Cross-entropy loss
        focal_loss = ce_loss * ((1 - probs) ** self.gamma)
        
        # Apply alpha if specified
        if self.alpha is not None:
            alpha = torch.tensor(self.alpha).to(logits.device)
            focal_loss = focal_loss * alpha.unsqueeze(0)
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
