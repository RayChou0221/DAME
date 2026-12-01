import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csc_matrix

from utils.LossFunctions import BalancedSoftmaxLoss, RCEBalancedLoss
from .BaseModel import BaseModel
import warnings

warnings.filterwarnings("ignore")


class IceBerg(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)
        self.criterion = BalancedSoftmaxLoss(self.class_num_list)
        self.criterion_u = RCEBalancedLoss(self.num_cls, self.params['beta'])
        self.get_prop_feature()
        self.pred_label = None
        self.pseudo_mask = None
        self.utilize_list = []
        # 初始化模型和损失函数
        self.model, self.optimizer, self.scheduler = self.init_model()
        self.criterion = self.criterion.to(self.device)
        self.criterion_u = self.criterion_u.to(self.device)

    def init_model(self):
        model = Diff(
            nfeat=self.num_features,
            nhid=self.params['hidden'],
            nclass=self.num_cls,
            dropout=self.params['dropout'],
            is_prop=self.params['is_prop'],
            T=self.params['T'],
            alpha=self.params['alpha']
        )

        # 检查参数梯度
        for name, param in model.named_parameters():
            if not param.requires_grad:
                print("警告：参数 {} 未启用梯度！请检查模型定义".format(name))

        # 优化器
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.params['learning_rate'],
            weight_decay=self.params['weight_decay']
        )

        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=self.params['early_stop_patience'],
            verbose=False,
            threshold=1e-4,
            min_lr=1e-6
        )

        return model.to(self.device), optimizer, scheduler

    def get_prop_feature(self):
        edge_index = self.data.edge_index
        x = self.data.x

        adj = edge_index_to_sparse_mx(edge_index.cpu(), self.num_nodes)
        adj = process_adj(adj)
        x_prop = feature_propagation(adj, x, self.params['T'], self.params['alpha'])
        self.x_prop = x_prop.to(self.device)

    @torch.no_grad()
    def get_pred_label(self):
        """
        全量推理：获取所有样本的logits、预测标签、置信度
        作用：用训练好一半的模型，把所有训练 / 验证 / 测试数据全部预测一遍，得到置信度和伪标签，为后面的半监督学习（伪标签训练）做准备。
        """
        model = self.model
        model.eval()  # 切换到评估模式：关闭 Dropout、BatchNorm 这些训练专用层，保证预测稳定准确。
        x, edge_index = self.x_prop, self.data.edge_index

        model.eval()
        logits = model(x, edge_index)

        # 计算置信度 + 预测标签
        confidence, self.pred_label = get_confidence(logits, with_softmax=False)
        self.pred_label[self.data.train_mask] = self.data.y[self.data.train_mask]
        # 伪标签阈值计算：无标签数据的置信度求平均值,大于平均值 → 认为模型确信度高,小于平均值 → 认为模型没把握
        threshold = confidence[self.data.unlabel_mask].mean().item()
        # 生成伪标签掩码，无标签样本可以被当作伪标签使用，需要满足两个条件：1.模型置信度 ≥ 平均置信度；2.它确实是无标签样本
        self.pseudo_mask = confidence.ge(threshold) & self.data.unlabel_mask
        # 记录指标（方便看半监督效果）:记录多少比例无标签数据被用上
        self.utilize_list.append(self.pseudo_mask.sum().item() / self.data.unlabel_mask.sum().item())

    def train_epoch(self, epoch):
        """批量训练：遍历train_loader"""
        model = self.model
        optimizer = self.optimizer
        x, y, edge_index = self.x_prop, self.data.y, self.data.edge_index

        model.train()
        optimizer.zero_grad()
        # 前向传播
        output = model(x, edge_index)
        # 监督损失（有标签样本）
        loss = self.criterion(output[self.data.train_mask], y[self.data.train_mask])

        if not self.params['no_pseudo'] and epoch >= self.params['warmup']:
            # 计算每个类别的伪标签数量（全局统计）
            class_num_list_u = torch.tensor(
                [(self.pred_label[self.pseudo_mask] == i).sum().item() for i in range(self.num_cls)])
            loss += self.criterion_u(output[self.pseudo_mask], self.pred_label[self.pseudo_mask],
                                     class_num_list_u) * self.params['lamda']

        loss.backward()
        optimizer.step()

    def train(self, r):
        self.utilize_list = []
        best_val_bacc_f1 = 0
        best_val_acc = 0
        best_val_bacc = 0
        best_val_f1 = 0
        best_epoch = 0
        early_stop_count = 0

        for epoch in range(1, self.params['epochs'] + 1):

            if not self.params['no_pseudo']:
                self.get_pred_label()  # 生成伪标签

            # 训练一个 epoch
            self.train_epoch(epoch)

            # 验证
            val_acc, val_bacc, val_f1 = self.evaluate(mode="Eval")
            val_bacc_f1 = (val_bacc + val_f1) / 2.0

            if self.params['show_progress']:
                print(
                    "Epoch: {} | ".format(epoch) +
                    "Val Acc: {:.4f} | Val BAcc: {:.4f} | Val F1: {:.4f} | ".format(val_acc, val_bacc, val_f1) +
                    "Best Epoch: {}".format(best_epoch)
                )

            if epoch > 1 and val_bacc > self.params['monitor_value']:
                if self.params['show_progress']:
                    print("\nEarly Stop Triggered! Epoch: {}, ".format(epoch) +
                          "Best Epoch: {}, ".format(best_epoch) +
                          "Best Val Acc: {:.4f}, ".format(best_val_acc) +
                          "Best Val BAcc: {:.4f}, ".format(best_val_bacc) +
                          "Best Val F1: {:.4f}".format(best_val_f1)
                          )
                break

            # 学习率调度
            self.scheduler.step(val_bacc_f1)

            # The early-stop logic
            min_delta = 1e-4
            if (val_bacc_f1 > best_val_bacc_f1 + min_delta):
                best_val_bacc_f1 = val_bacc_f1
                best_val_acc = val_acc
                best_val_bacc = val_bacc
                best_val_f1 = val_f1
                best_epoch = epoch
                early_stop_count = 0  # 重置早停计数器
                self.best_model_state = copy.deepcopy(self.model.state_dict())  # 保存最佳模型
            else:
                early_stop_count += 1

            # 触发早停
            if early_stop_count >= self.params["early_stop_patience"]:
                if self.params['show_progress']:
                    print("\nEarly Stop Triggered! Epoch: {}, ".format(epoch) +
                          "Best Epoch: {}, ".format(best_epoch) +
                          "Best Val Acc: {:.4f}, ".format(best_val_acc) +
                          "Best Val BAcc: {:.4f}, ".format(best_val_bacc) +
                          "Best Val F1: {:.4f}".format(best_val_f1)
                          )
                break


class Diff(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, is_prop, T, alpha):
        super(Diff, self).__init__()
        self.linear1 = nn.Linear(nfeat, nhid)
        self.linear2 = nn.Linear(nhid, nclass)
        self.dropout = dropout
        self.is_prop = is_prop
        self.T = T
        self.alpha = alpha
        self.reg_params = self.linear1.parameters()
        self.non_reg_params = self.linear2.parameters()

    def reset_parameters(self):
        self.linear1.reset_parameters()
        self.linear2.reset_parameters()

    def get_prop_feature(self, x, edge_index):
        adj = edge_index_to_sparse_mx(edge_index.cpu(), x.shape[0])
        adj = process_adj(adj)
        x_prop = feature_propagation(adj, x.cpu(), self.T, self.alpha)
        return x_prop

    def forward(self, x, edge_index=None):
        if self.is_prop:
            x = self.get_prop_feature(x, edge_index).to(x.device)
        x = F.relu(self.linear1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.linear2(x)


def get_confidence(output, with_softmax=False):
    if not with_softmax:
        output = torch.softmax(output, dim=1)
    confidence, pred_label = torch.max(output, dim=1)
    return confidence, pred_label


def edge_index_to_sparse_mx(edge_index, num_nodes):
    edge_weight = np.array([1] * len(edge_index[0]))
    adj = csc_matrix((edge_weight, (edge_index[0], edge_index[1])),
                     shape=(num_nodes, num_nodes)).tolil()
    return adj


def process_adj(adj):
    adj.setdiag(1)
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = normalize_adj(adj)
    adj = sparse_mx_to_torch_sparse_tensor(adj)
    return adj


def normalize_adj(mx):
    """Row-column-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1 / 2).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx).dot(r_mat_inv)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def feature_propagation(adj, features, K, alpha):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    features = features.to(device)
    adj = adj.to(device)
    features_prop = features.clone()
    for _ in range(1, K + 1):
        features_prop = torch.sparse.mm(adj, features_prop)
        features_prop = (1 - alpha) * features_prop + alpha * features
    return features_prop.cpu()
