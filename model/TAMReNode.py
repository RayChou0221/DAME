import torch
import warnings
from .ReNode import ReNode
from utils.MeanAggregation import MeanAggregation
from utils.TAM import adjust_output

warnings.filterwarnings("ignore")


class TAMReNode(ReNode):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)
        self.aggregator = MeanAggregation()

    def train_epoch(self, epoch):
        x = self.data.x
        edge_index = self.data.edge_index
        self.model.train()
        self.optimizer.zero_grad()  # 先清除梯度
        logits = self.model(x, edge_index)  # 前向传播
        # Apply TAM
        sup_logits = adjust_output(self.params, logits, edge_index, self.data.y, self.data.train_mask, self.aggregator,
                                   self.class_num_list, epoch)
        cls_loss = self.renode_loss.compute(sup_logits, self.data.y[self.data.train_mask].to(self.device))
        cls_loss = torch.sum(cls_loss * self.data.rn_weight[self.data.train_mask].to(self.device)) / cls_loss.size(0)
        cls_loss.backward()

        self.optimizer.step()
