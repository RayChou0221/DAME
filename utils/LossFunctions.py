import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import _Loss


# 添加Focal Loss处理不平衡
class FocalLossFunction(nn.Module):
    def __init__(self, kappa=2, reduction="mean"):
        super().__init__()
        self.kappa = kappa
        self.reduction = reduction

    def forward(self, logits, target, weight=None):
        ce = F.cross_entropy(logits, target, weight=weight, reduction="none")
        p = torch.exp(-ce)
        focal_weight = (1 - p) ** self.kappa
        loss = focal_weight * ce
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class BalancedLoss(_Loss):
    """
    Balanced Loss
    """

    def __init__(self, mu):
        super(BalancedLoss, self).__init__()
        self.mu = mu

    def forward(self, input, label, sample_per_class, reduction='mean', weight=None, use_adjustment=True):
        return balanced_loss(label, input, sample_per_class, reduction, self.mu, weight, use_adjustment)


def balanced_loss(labels, logits, sample_per_class, reduction, mu=0.5, weight=None, epsilon=1e-8, use_adjustment=True):
    """Compute the Balanced Loss between `logits` and the ground truth `labels`.
    Args:
      labels: A int tensor of size [batch].
      logits: A float tensor of size [batch, no_of_classes].
      sample_per_class: A int tensor of size [no of classes].
      reduction: string. One of "none", "mean", "sum"
    Returns:
      loss: A float tensor. Balanced Softmax Loss.
    """
    if use_adjustment:
        # spc：每个类别的样本计数
        spc = sample_per_class.type_as(logits)
        spc = spc.unsqueeze(0).expand(logits.shape[0], -1)
        # 标准的平衡softmax：logits + log(π)
        # 其中 π = sample_per_class / total_samples
        total_samples = spc.sum(dim=1, keepdim=True)
        prior = spc / total_samples
        logits = logits - mu * torch.log(prior + epsilon)  # epsilon用于防止对数运算出现无穷小
    loss = F.cross_entropy(input=logits, target=labels, reduction=reduction)
    if weight is not None:
        loss = (weight * loss).mean()
    return loss


class BalancedSoftmaxLoss(_Loss):
    """
    Balanced Softmax Loss
    """

    def __init__(self, cls_num):
        super(BalancedSoftmaxLoss, self).__init__()
        self.sample_per_class = torch.tensor(cls_num)

    def forward(self, input, label, reduction='mean', weight=None):
        return balanced_softmax_loss(label, input, self.sample_per_class, reduction)


def balanced_softmax_loss(labels, logits, sample_per_class, reduction):
    """Compute the Balanced Softmax Loss between `logits` and the ground truth `labels`.
    Args:
      labels: A int tensor of size [batch].
      logits: A float tensor of size [batch, no_of_classes].
      sample_per_class: A int tensor of size [no of classes].
      reduction: string. One of "none", "mean", "sum"
    Returns:
      loss: A float tensor. Balanced Softmax Loss.
    """
    spc = sample_per_class.type_as(logits)
    spc = spc.unsqueeze(0).expand(logits.shape[0], -1)
    logits = logits + spc.log()
    loss = F.cross_entropy(input=logits, target=labels, reduction=reduction)
    return loss


class CrossEntropy(nn.Module):
    def __init__(self, class_weight=None):
        super(CrossEntropy, self).__init__()
        self.class_weight = class_weight

    def forward(self, input, target, reduction='mean'):
        return F.cross_entropy(input, target, weight=self.class_weight, reduction=reduction)


class RCEBalancedLoss(_Loss):
    """
    Balanced Loss with Reverse Cross Entropy
    """

    def __init__(self, num_cls, beta):
        super(RCEBalancedLoss, self).__init__()
        self.num_cls = num_cls
        self.beta = beta

    def forward(self, input, label, sample_per_class, reduction='mean', weight=None):
        return rce_balanced_loss(label, input, sample_per_class, reduction, self.num_cls, self.beta, weight)


def rce_balanced_loss(labels, logits, sample_per_class, reduction, num_cls, beta, weight=None):
    """Compute the RCE Balanced Softmax Loss between `logits` and the ground truth `labels`.
    Args:
      labels: A int tensor of size [batch].
      logits: A float tensor of size [batch, no_of_classes].
      sample_per_class: A int tensor of size [no of classes].
      reduction: string. One of "none", "mean", "sum"
    Returns:
      loss: A float tensor. Balanced Softmax Loss.
    """
    spc = sample_per_class.type_as(logits)
    spc = spc.unsqueeze(0).expand(logits.shape[0], -1)
    logits = logits + spc.log()
    loss = F.cross_entropy(input=logits, target=labels, reduction=reduction)
    if weight is not None:
        loss = (weight * loss).mean()

    pred = F.softmax(logits, dim=1)
    pred = torch.clamp(pred, min=1e-7, max=1.0)
    label_one_hot = F.one_hot(labels, num_cls).float().to(labels.device)
    label_one_hot = torch.clamp(label_one_hot, min=1e-4, max=1.0)
    rce = (-1 * torch.sum(pred * torch.log(label_one_hot), dim=1))
    loss += beta * rce.mean()

    return loss
