import torch
from utils.LossFunctions import BalancedSoftmaxLoss
from .BaseModel import BaseModel
import warnings

warnings.filterwarnings("ignore")


class BalancedSoftmax(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)
        self.criterion = BalancedSoftmaxLoss(self.class_num_list)

    def train_epoch(self, epoch):
        x = self.data.x
        edge_index = self.data.edge_index
        self.model.train()
        self.optimizer.zero_grad()  # 先清除梯度
        output = self.model(x, edge_index)  # 前向传播
        self.criterion(output[self.data.train_mask], self.data.y[self.data.train_mask]).backward()

        self.optimizer.step()
