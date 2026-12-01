import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, MessagePassing

from network.StandardGNN import init_gnn_network
from utils.LossFunctions import BalancedLoss, FocalLossFunction, BalancedSoftmaxLoss, CrossEntropy
from .BaseModel import BaseModel
import warnings

warnings.filterwarnings("ignore")


class DAME(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)
        if self.params['supervised_loss'] == "ce":
            self.criterion = CrossEntropy()
        elif self.params['supervised_loss'] == "focal":
            self.criterion = FocalLossFunction(kappa=self.params['kappa'])
        elif self.params['supervised_loss'] == "bs":
            self.criterion = BalancedSoftmaxLoss(self.class_num_list)

        self.criterion_u = BalancedLoss(mu=self.params['mu'])
        self.pred_label = None
        self.pseudo_mask = None
        self.utilize_list = []
        self.pseudo_acc = []
        # 初始化模型和损失函数
        self.model, self.optimizer, self.scheduler = self.init_model()
        self.criterion = self.criterion.to(self.device)
        self.criterion_u = self.criterion_u.to(self.device)

    def init_model(self):
        model = MultiExpertMessagePassing(data=self.data, dataset=self.dataset, args=self.args, params=self.params)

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

    @torch.no_grad()
    def get_all_preds(self, epoch):
        model = self.model
        model.eval()
        x, edge_index = self.data.x, self.data.edge_index
        logits = model(x, edge_index)
        confidence, self.pred_label = get_confidence(logits, with_softmax=False)
        self.pred_label[self.data.train_mask] = self.data.y[self.data.train_mask]

        unlabel_idx = torch.where(self.data.unlabel_mask)[0]  # 所有无标签样本下标
        pred_u = self.pred_label[unlabel_idx]  # 无标签预测类别
        conf_u = confidence[unlabel_idx]  # 无标签置信度
        pseudo_mask = torch.zeros_like(self.data.unlabel_mask)

        # 1. 根据训练集类别数量计算类别权重，用于动态调整阈值
        train_y = self.data.y[self.data.train_mask]
        cls_count_train = torch.bincount(train_y, minlength=self.num_cls)
        cls_weight = 1.0 / (cls_count_train.float() + 1e-6)
        cls_weight = cls_weight / cls_weight.sum()

        # 超参从params读取，没有则默认
        global_min_conf = self.params.get("tau_min", 0.5)
        base_q = self.params['q']

        for c in range(self.num_cls):
            cls_mask = pred_u == c
            if cls_mask.sum() == 0:
                continue
            cls_conf = conf_u[cls_mask]
            # 少数类权重高 → 降低分位数阈值，避免丢失少数类伪标签
            dynamic_q = base_q * (1 - cls_weight[c] * 0.3)
            dynamic_q = torch.clamp(dynamic_q, 0.3, 0.9)  # 限制分位数区间
            thres = torch.quantile(cls_conf, dynamic_q)
            # 双重过滤：类别自适应分位数 + 全局最低置信门槛
            final_mask = (cls_conf >= thres) & (cls_conf >= global_min_conf)
            select_idx = unlabel_idx[cls_mask][final_mask]
            pseudo_mask[select_idx] = True

        self.pseudo_mask = pseudo_mask

        # 缓存每类伪标签数量，后续做类别加权损失
        self.pseudo_cls_cnt = torch.bincount(self.pred_label[self.pseudo_mask], minlength=self.num_cls)
        self.utilize_list.append(self.pseudo_mask.sum().item() / (self.data.unlabel_mask.sum().item() + 1e-6))

        # 【新增】记录当前 Epoch 的数量和准确率
        pseudo_count = self.pseudo_mask.sum().item()
        if pseudo_count > 0:
            # 因为 pseudo_mask 已经只在 unlabel_mask 上为 True，直接对比真实标签即可
            correct = (self.pred_label[self.pseudo_mask] == self.data.y[self.pseudo_mask]).sum().item()
            acc = correct / pseudo_count
        else:
            acc = 0.0

    def _perturb_edge_index(self, edge_index, epoch):
        if self.model.training:
            num_edges = edge_index.shape[1]
            # 前半轮0.1，后半轮线性降到0.02
            max_drop = 0.1
            min_drop = 0.02
            drop_rate = max_drop - (epoch / self.params['epochs']) * (max_drop - min_drop)
            keep_mask = torch.rand(num_edges, device=edge_index.device) > drop_rate
            return edge_index[:, keep_mask]
        return edge_index

    def _perturb_features(self, x, epoch):
        if self.model.training:
            max_noise = 0.01
            min_noise = 0.002
            noise_scale = max_noise - (epoch / self.params['epochs']) * (max_noise - min_noise)
            noise = torch.randn_like(x) * noise_scale
            return x + noise
        return x

    def train_epoch(self, epoch):
        model = self.model
        optimizer = self.optimizer
        x, y, edge_index = self.data.x, self.data.y, self.data.edge_index

        model.train()
        optimizer.zero_grad()

        output, h = model(x, edge_index, return_emb=True)
        loss = 0

        if self.params['supervised_loss'] in ["ce", "bs"]:
            loss = self.criterion(output[self.data.train_mask], y[self.data.train_mask])
        elif self.params['supervised_loss'] == "focal":
            train_cls_weight = 1.0 / (torch.bincount(y[self.data.train_mask]) + 1e-6)
            train_cls_weight = train_cls_weight.to(self.device)
            loss = self.criterion(output[self.data.train_mask], y[self.data.train_mask], weight=train_cls_weight)

        if not self.params['no_pseudo'] and epoch >= self.params['warmup']:
            class_num_list_u = torch.tensor(
                [(self.pred_label[self.pseudo_mask] == i).sum().item() for i in range(self.num_cls)])
            pseudo_cls_weight = 1.0 / (self.pseudo_cls_cnt.float() + 1e-6)
            pseudo_y = self.pred_label[self.pseudo_mask]
            sample_weights = pseudo_cls_weight[pseudo_y]

            loss_u = self.criterion_u(
                output[self.pseudo_mask],
                pseudo_y,
                class_num_list_u,
                weight=sample_weights,
                reduction='none',
                use_adjustment=True
            )
            loss += loss_u * self.params['lamda']

            # 一致性正则化
            if self.pseudo_mask.sum() > 0:
                edge_index_perturbed = self._perturb_edge_index(edge_index, epoch)
                x_perturbed = self._perturb_features(x, epoch)

                # 同时获取扰动视图的 logits 和 APU 输出 h_perturbed
                output_perturbed, h_perturbed = model(x_perturbed, edge_index_perturbed, return_emb=True)

                pseudo_indices = torch.where(self.pseudo_mask)[0]
                if len(pseudo_indices) > 0:
                    # 对称 KL
                    log_pert = F.log_softmax(output_perturbed[pseudo_indices], dim=1)
                    soft_ori = F.softmax(output[pseudo_indices].detach(), dim=1)
                    kl1 = F.kl_div(log_pert, soft_ori, reduction='batchmean')

                    log_ori = F.log_softmax(output[pseudo_indices].detach(), dim=1)
                    soft_pert = F.softmax(output_perturbed[pseudo_indices], dim=1)
                    kl2 = F.kl_div(log_ori, soft_pert, reduction='batchmean')
                    sym_kl = (kl1 + kl2) / 2.0

                    # 用 APU 输出 h 计算余弦相似度
                    feat_ori = h[pseudo_indices].detach()
                    feat_pert = h_perturbed[pseudo_indices]
                    cos_sim = F.cosine_similarity(feat_ori, feat_pert, dim=-1).mean()
                    consistency_loss = sym_kl - 0.1 * cos_sim

                    loss += self.params['gamma'] * consistency_loss

        loss.backward()
        optimizer.step()

    def train(self, r):
        self.utilize_list = []
        self.pseudo_acc = []

        best_val_bacc_f1 = 0
        best_val_acc = 0
        best_val_bacc = 0
        best_val_f1 = 0
        best_epoch = 0
        early_stop_count = 0

        for epoch in range(1, self.params['epochs'] + 1):

            if not self.params['no_pseudo']:
                self.get_all_preds(epoch)  # 生成伪标签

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


# PT专家网络
class PTExpert(MessagePassing):
    def __init__(self, params, in_channel, out_channel, dropout, network):
        super(PTExpert, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout
        self.network = network
        self.norm = nn.LayerNorm(in_channel)
        self.bn = nn.BatchNorm1d(out_channel)
        # 先图卷积层，再线性变换
        if self.network == 'SAGE':
            self.convs.append(SAGEConv(in_channel, out_channel))
        elif self.network == 'GCN':
            self.convs.append(GCNConv(in_channel, out_channel))
        elif self.network == 'GAT':
            self.convs.append(GATConv(in_channel, out_channel // 4, heads=4, concat=True))
        self.convs.append(nn.Linear(out_channel, out_channel))
        self.alpha = nn.Parameter(torch.tensor(params['alpha']), requires_grad=True)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        self.bn.reset_parameters()
        self.norm.reset_parameters()

    def forward(self, x, edge_index, res):
        # 先图卷积
        x = self.convs[0](x, edge_index)
        # 再线性变换
        x = self.convs[1](x)
        # ReLU激活函数+dropout
        x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        # 自适应残差连接+层归一化
        x = self.bn(x)
        x = self.norm((1 - self.alpha) * x + self.alpha * res)
        return x

    def message(self, x):
        return x


# TP专家网络
class TPExpert(MessagePassing):
    def __init__(self, params, in_channel, out_channel, dropout, network):
        super(TPExpert, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout
        self.network = network
        self.norm = nn.LayerNorm(in_channel)
        self.bn = nn.BatchNorm1d(out_channel)
        # 先线性变换
        self.convs.append(nn.Linear(in_channel, out_channel))
        # 再图卷积层
        if self.network == 'SAGE':
            self.convs.append(SAGEConv(in_channel, out_channel))
        elif self.network == 'GCN':
            self.convs.append(GCNConv(in_channel, out_channel))
        elif self.network == 'GAT':
            self.convs.append(GATConv(in_channel, out_channel // 4, heads=4, concat=True))
        self.alpha = nn.Parameter(torch.tensor(params['alpha']), requires_grad=True)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        self.bn.reset_parameters()
        self.norm.reset_parameters()

    def forward(self, x, edge_index, res):
        # 先线性变换
        x = self.convs[0](x)
        # ReLU激活函数+dropout
        x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        # 再图卷积
        x = self.convs[1](x, edge_index)
        # 自适应残差连接+层归一化
        x = self.bn(x)
        x = self.norm((1 - self.alpha) * x + self.alpha * res)
        return x


# TT专家网络
class TTExpert(nn.Module):
    def __init__(self, params, in_channel, out_channel, dropout, network):
        super(TTExpert, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout
        self.network = network
        # 两个线性层，不需要MessagePassing（也就是卷积）
        self.linears = nn.ModuleList([nn.Linear(in_channel, out_channel), nn.Linear(in_channel, out_channel)])
        self.norm = nn.LayerNorm(in_channel)
        self.bn = nn.BatchNorm1d(out_channel)
        self.alpha = nn.Parameter(torch.tensor(params['alpha']), requires_grad=True)

    def reset_parameters(self):
        for linear in self.linears:
            linear.reset_parameters()
        self.bn.reset_parameters()
        self.norm.reset_parameters()

    def forward(self, x, edge_index, res):
        for linear in self.linears:
            # 线性变换
            x = linear(x)
            # ReLU激活函数+dropout
            x = F.dropout(F.relu(x), p=self.dropout, training=self.training)

        x = self.bn(x)
        # 自适应残差连接+层归一化
        x = self.norm((1 - self.alpha) * x + self.alpha * res)
        return x


# PP专家网络
class PPExpert(MessagePassing):
    def __init__(self, params, in_channel, out_channel, dropout, network):
        super(PPExpert, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout
        self.network = network
        self.norm = nn.LayerNorm(in_channel)
        self.bn = nn.BatchNorm1d(out_channel)
        # 直接两次MessagePassing（也就是两个卷积层），不需要线性变换
        if self.network == 'SAGE':
            self.convs.append(SAGEConv(in_channel, out_channel))
            self.convs.append(SAGEConv(in_channel, out_channel))
        elif self.network == 'GCN':
            self.convs.append(GCNConv(in_channel, out_channel))
            self.convs.append(GCNConv(in_channel, out_channel))
        elif self.network == 'GAT':
            self.convs.append(GATConv(in_channel, out_channel // 4, 4, concat=True))
            self.convs.append(GATConv(in_channel, out_channel // 4, 4, concat=True))
        self.alpha = nn.Parameter(torch.tensor(params['alpha']), requires_grad=True)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        self.bn.reset_parameters()
        self.norm.reset_parameters()

    def forward(self, x, edge_index, res):
        x = self.convs[0](x, edge_index)
        x = self.convs[1](x, edge_index)
        x = self.bn(x)
        x = self.norm((1 - self.alpha) * x + self.alpha * res)
        return x


# 门控网络，用于计算专家权重
class GatingNetwork(nn.Module):
    def __init__(self, in_channels, num_experts):
        super(GatingNetwork, self).__init__()
        # 门控网络结构：线性层 → ReLU → 线性层 → Softmax
        self.gate = nn.Sequential(
            nn.Linear(in_channels, in_channels),  # W1线性变换
            nn.ReLU(),
            nn.Linear(in_channels, num_experts)  # W2线性变换
        )

    def reset_parameters(self):
        for layer in self.gate:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()

    def forward(self, x):
        # 返回专家权重分布
        logits = self.gate(x)
        return F.softmax(logits, dim=-1)


# 门控单元层
class GLULayer(nn.Module):
    def __init__(self, hidden, activate):
        super(GLULayer, self).__init__()
        self.w3 = nn.Linear(hidden, hidden)  # W3线性变换
        self.w4 = nn.Linear(hidden, hidden)  # W4线性变换
        self.w5 = nn.Linear(hidden, hidden)  # W5线性变换
        self.activate = activate

    def reset_parameters(self):
        self.w3.reset_parameters()
        self.w4.reset_parameters()
        self.w5.reset_parameters()

    def forward(self, x):
        # 不同的GLU变体实现
        if self.activate == 'SwishGLU':
            x = self.w5(F.silu(self.w3(x)) * self.w4(x))  # SwishGLU
        elif self.activate == 'GEGLU':
            x = self.w5(F.gelu(self.w3(x)) * self.w4(x))  # gelu
        elif self.activate == 'ReGLU':
            x = self.w5(F.relu(self.w3(x)) * self.w4(x))  # relu
        return x


# Adaptive Propagation Units
class AdaptivePropagationUnits(nn.Module):
    def __init__(self, args, params):
        super(AdaptivePropagationUnits, self).__init__()
        self.args = args
        self.params = params
        self.hidden = getattr(self.params, 'hidden', 256)
        self.dropout = getattr(self.params, 'dropout', 0.5)
        self.network = getattr(self.args, 'network', "GCN")
        self.num_experts = getattr(self.params, 'num_experts', 4)

        # 创建四种类型的专家
        self.experts = nn.ModuleList(
            [PTExpert(self.params, self.hidden, self.hidden, self.dropout, self.network),
             TPExpert(self.params, self.hidden, self.hidden, self.dropout, self.network),
             TTExpert(self.params, self.hidden, self.hidden, self.dropout, self.network),
             PPExpert(self.params, self.hidden, self.hidden, self.dropout, self.network)])
        # 创建门控网络
        self.gating = GatingNetwork(self.hidden, self.num_experts)

    def reset_parameters(self):
        for expert in self.experts:
            expert.reset_parameters()
        self.gating.reset_parameters()

    def forward(self, x, edge_index):
        res = x
        gating_weights = self.gating(x)  # [N, K]

        # 【新增这行】截获并保存路由权重
        self.last_gating_weights = gating_weights.detach()

        expert_outputs = [expert(x, edge_index, res) for expert in self.experts]

        combined_output = torch.zeros_like(expert_outputs[0])
        for i, output in enumerate(expert_outputs):
            combined_output += gating_weights[:, i].unsqueeze(1) * output
        return combined_output


# Output Layers
class OutputLayer(nn.Module):
    def __init__(self, args, params):
        super(OutputLayer, self).__init__()
        self.args = args
        self.params = params
        self.hidden = getattr(self.params, 'hidden', 256)

        # 创建三种GLU专家
        self.GLUList = nn.ModuleList(
            [GLULayer(self.hidden, 'SwishGLU'),
             GLULayer(self.hidden, 'GEGLU'),
             GLULayer(self.hidden, 'ReGLU')])
        # FFNGate：前馈网络门控
        self.FFNGate = nn.Linear(self.hidden, 3)

    def reset_parameters(self):
        self.FFNGate.reset_parameters()
        for layer in self.GLUList:
            layer.reset_parameters()

    def forward(self, x):
        # 计算 Gumbel-Softmax 权重
        if self.training:
            gate = F.gumbel_softmax(self.FFNGate(x), tau=self.params['phi'], hard=False, dim=-1)
        else:
            gate = F.softmax(self.FFNGate(x), dim=-1)

        # 【新增】保存 GLU 权重用于路由分析
        self.last_glu_weights = gate.detach()

        x = torch.stack([layer(x) for layer in self.GLUList], dim=1)  # 堆叠所有专家输出
        x = torch.sum(x * gate.unsqueeze(-1), dim=1)  # 加权求和
        return x


# MultiExpertMessagePassing Module
class MultiExpertMessagePassing(nn.Module):
    def __init__(self, data, dataset, args, params):
        super(MultiExpertMessagePassing, self).__init__()
        # 模型参数
        self.args = args
        self.params = params
        self.data = data
        self.dropout = getattr(self.params, 'dropout', 0.5)
        self.hidden = getattr(self.params, 'hidden', 256)
        self.n_layer = getattr(self.args, 'n_layers', 1)

        # 输入层
        self.InputLayer = nn.Linear(self.data.num_node_features, self.hidden)

        # 自适应传播单元
        self.AdaptivePropagationUnits = nn.ModuleList([AdaptivePropagationUnits(args, params) for _ in range(self.n_layer)])

        # 输出层
        self.OutputLayer = OutputLayer(args, params)

        # 分类头
        self.classification_head = nn.Linear(self.hidden, dataset.num_classes)

        # 残差权重和归一化
        self.beta = nn.Parameter(torch.tensor(params['beta']), requires_grad=True)
        self.norm = nn.LayerNorm(self.hidden)
        self.bn = nn.BatchNorm1d(self.hidden)

    def reset_parameters(self):
        self.InputLayer.reset_parameters()
        self.classification_head.reset_parameters()

        for layer in self.AdaptivePropagationUnits:
            layer.reset_parameters()
        self.OutputLayer.reset_parameters()
        self.bn.reset_parameters()
        self.norm.reset_parameters()

    def forward(self, x, edge_index, return_emb=False):
        # 输入层
        x = self.InputLayer(x)
        initial_x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        res = initial_x

        # 多层 MultiExpertMessagePassing 特征提取（APU 输出）
        for i, layer in enumerate(self.AdaptivePropagationUnits):
            if i == 0:
                x = layer(initial_x, edge_index)
            else:
                x = layer(x, edge_index)

        # 保存 APU 输出
        h = x  # AdaptivePropagationUnits 的输出，即进入 Output Layer 之前的表示

        # 输出层和残差处理
        x = self.OutputLayer(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.bn(x)
        x = self.norm((1 - self.beta) * x + self.beta * res)
        logits = self.classification_head(x)

        if return_emb:
            return logits, h
        return logits


def get_confidence(output, with_softmax=False):
    if not with_softmax:
        output = torch.softmax(output, dim=1)
    confidence, pred_label = torch.max(output, dim=1)
    return confidence, pred_label
