import torch
import warnings
import numpy as np
from utils.LossFunctions import CrossEntropy
from sklearn.utils.class_weight import compute_class_weight
from .BaseModel import BaseModel

warnings.filterwarnings("ignore")


class ReWeight(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)
        self.class_weight = get_class_weights(labels=self.data.y[self.data.train_mask].cpu().numpy(), device=self.device)
        # Criterion Selection
        self.criterion = CrossEntropy(class_weight=self.class_weight)


def get_class_weights(labels, device='cuda:0'):
    """
    使用 sklearn 计算类别权重
    Args:
        labels: list or np.array
        device: 设备
    """
    classes = np.unique(labels)
    weights = compute_class_weight(
        class_weight='balanced',  # 'balanced' 等同逆频次
        classes=classes,
        y=labels
    )
    return torch.tensor(weights, dtype=torch.float32).to(device)
