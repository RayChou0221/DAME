import torch
import warnings
from model import BalancedSoftmax
from utils.LossFunctions import BalancedSoftmaxLoss
from utils.MeanAggregation import MeanAggregation
from utils.TAM import adjust_output

warnings.filterwarnings("ignore")


class TAMBalancedSoftmax(BalancedSoftmax):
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
        output = adjust_output(self.params, logits, edge_index, self.data.y, self.data.train_mask, self.aggregator,
                               self.class_num_list, epoch)
        self.criterion(output, self.data.y[self.data.train_mask]).backward()

        self.optimizer.step()
