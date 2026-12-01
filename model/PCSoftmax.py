import torch
import torch.nn.functional as F
from .BaseModel import BaseModel
import warnings

warnings.filterwarnings("ignore")


class PCSoftmax(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)

    def train_epoch(self, epoch):
        x = self.data.x
        edge_index = self.data.edge_index

        self.model.train()
        self.optimizer.zero_grad()  # 先清除梯度

        logits = self.model(x, edge_index)  # 前向传播
        # 计算post_compensated_softmax_loss
        loss = post_compensated_softmax_loss(
            logits=logits[self.data.train_mask],
            labels=self.data.y[self.data.train_mask],
            sample_per_class=torch.bincount(self.data.y[self.data.train_mask], minlength=self.num_cls)
        )
        loss.backward()

        self.optimizer.step()


def post_compensated_softmax_loss(logits, labels, sample_per_class, reduction="mean"):
    """
    后补偿Softmax的实现
    Args:
        labels: [batch_size] 真实标签
        logits: [batch_size, num_classes] 模型原始输出（训练时最好没用过补偿技巧）
        sample_per_class: [num_classes] 每个类别的样本数量
        reduction: 损失归约方式 ('none', 'mean', 'sum')
    Returns:
      loss: A float tensor. Post-Compensated Loss.
    """
    prior = sample_per_class.type_as(logits) / sample_per_class.sum()
    logits_adjusted = logits - torch.log(prior)
    loss = F.cross_entropy(input=logits_adjusted, target=labels, reduction=reduction)
    return loss
