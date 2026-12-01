from utils.LossFunctions import FocalLossFunction
from .BaseModel import BaseModel
import warnings

warnings.filterwarnings("ignore")


class FocalLoss(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)
        self.criterion = FocalLossFunction(kappa=self.params['kappa'])

    def train_epoch(self, epoch):
        x = self.data.x
        edge_index = self.data.edge_index
        self.model.train()
        self.optimizer.zero_grad()  # 先清除梯度
        output = self.model(x, edge_index)  # 前向传播
        self.criterion(output[self.data.train_mask], self.data.y[self.data.train_mask]).backward()

        self.optimizer.step()
