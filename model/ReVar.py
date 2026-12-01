import copy
import torch
import warnings
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils.dropout import dropout_adj
from torch_geometric.transforms import Compose
from .BaseModel import BaseModel
from collections import defaultdict
from torch_geometric.nn import BatchNorm, GCNConv, Sequential, GATConv, SAGEConv
from sklearn.metrics import balanced_accuracy_score, f1_score

warnings.filterwarnings("ignore")


class ReVar(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        self.hidden_layers = [params['hidden'] for i in range(args.n_layers)]
        self.encoder = GNN(args=args, layer_sizes=[data.x.size(1)] + self.hidden_layers)
        self.sampler = Sampler(args, data, data.y, data.train_mask, device)
        self.unique_labels = data.y.unique()
        self.num_classes = len(self.unique_labels)
        self.classifier = Classifier(self.hidden_layers[-1], self.num_classes)
        self.transform1 = get_graph_drop_transform(drop_edge_p=params['de_1'], drop_feat_p=params['df_1'])
        self.transform2 = get_graph_drop_transform(drop_edge_p=params['de_2'], drop_feat_p=params['df_2'])
        super().__init__(args, params, dataset, data, device)

    def init_model(self):
        model = RVGNN(self.encoder, self.classifier, self.unique_labels, self.params['tau'], self.params['thres'],
                      device=self.device).to(self.device)
        # 检查参数梯度
        for name, param in model.named_parameters():
            if not param.requires_grad:
                print("警告：参数 {} 未启用梯度！请检查模型{}定义".format(name, self.args.network))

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
    def evaluate(self, mode="Eval"):
        self.model.eval()
        _, pred = self.model.cls(self.data)

        if mode == "Test":
            mask = self.data.test_mask
        else:
            mask = self.data.val_mask

        y_pred = pred[mask].cpu().numpy()
        y_true = self.data.y[mask].cpu().numpy()
        acc = pred[mask].eq(self.data.y[mask]).sum().item() / mask.sum().item()
        bacc = balanced_accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='macro')

        return acc, bacc, f1

    def train_epoch(self, epoch):
        self.model.train()
        self.optimizer.zero_grad()  # 先清除梯度

        anchor = self.transform1(self.data)
        positive = self.transform2(self.data)

        label_matrix, support_index, self.batch_size = self.sampler.sample()

        anchor_rep = self.model(anchor)
        pos_rep = self.model(positive)

        anchor_support_rep = anchor_rep[support_index]
        pos_support_rep = pos_rep[support_index]

        anchor_centroid, pos_centroid, matrix = classcenter(self.num_classes, anchor_rep, pos_rep, self.data.y,
                                                            self.data.train_mask, self.device)

        if self.params['balancedmask']:
            snn_mask = 0

        else:
            snn_mask = self.data.train_mask

        if self.params['classcenter']:
            consistency_loss = self.model.loss(anchor_rep, pos_rep, anchor_centroid, pos_centroid, matrix,
                                               self.data.y, snn_mask)
        else:
            consistency_loss = self.model.loss(anchor_rep, pos_rep, anchor_support_rep, pos_support_rep,
                                               label_matrix, self.data.y, snn_mask)

        sup_loss = 0.
        logits, _ = self.model.cls(anchor)
        sup_loss += F.cross_entropy(logits[self.data.train_mask], self.data.y[self.data.train_mask])
        logits, _ = self.model.cls(positive)
        sup_loss += F.cross_entropy(logits[self.data.train_mask], self.data.y[self.data.train_mask])
        sup_loss /= 2

        # unsupervised loss
        if self.params['supervised']:
            unsup_loss = supconloss2(anchor_rep, pos_rep, self.data.train_mask, self.data.y,
                                     self.num_classes)
        else:
            unsup_loss = 2 - 2 * F.cosine_similarity(anchor_rep, pos_rep, dim=-1).mean()

        loss = sup_loss + self.params['lam'] * consistency_loss + self.params['lam2'] * unsup_loss

        loss.backward()

        self.optimizer.step()


class RVGNN(nn.Module):
    def __init__(self, encoder, classifier, unique_labels, tau=0.1, thres=0.9, device=0):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier
        self.tau = tau
        self.thres = thres
        self.softmax = nn.Softmax(dim=1)
        self.num_unique_labels = len(unique_labels)
        self.device = device
        self.reset_parameters()

    def forward(self, x):
        rep = self.encoder(x)
        return rep

    def snn(self, query, supports, labels):
        query = F.normalize(query)
        supports = F.normalize(supports)
        return self.softmax(query @ supports.T / self.tau) @ labels

    def loss(self, anchor, pos, anchor_supports, pos_supports, labels, gt_labels, train_mask):
        with torch.no_grad():
            gt_labels = gt_labels[train_mask].unsqueeze(-1)
            matrix = torch.zeros(train_mask.sum().item(), self.num_unique_labels).to(self.device)
            gt_matrix = matrix.scatter_(1, gt_labels, 1)

        probs1 = self.snn(anchor, anchor_supports, labels)
        with torch.no_grad():
            targets1 = self.snn(pos, pos_supports, labels)
            values, _ = targets1.max(dim=1)
            boolean = torch.logical_or(values > self.thres, train_mask)
            indices1 = torch.nonzero(boolean).squeeze()
            targets1[targets1 < 1e-4] *= 0
            targets1[train_mask] = gt_matrix
            targets1 = targets1[indices1]

        probs1 = probs1[indices1]
        loss = torch.mean(torch.sum(torch.log(probs1 ** (-targets1)), dim=1))
        return loss

    def cls(self, x):
        out = self.encoder(x)
        return self.classifier(out)

    def reset_parameters(self):
        reset(self.encoder)
        reset(self.classifier)


def reset(value):
    if hasattr(value, 'reset_parameters'):
        value.reset_parameters()
    else:
        for child in value.children() if hasattr(value, 'children') else []:
            reset(child)


def get_graph_drop_transform(drop_edge_p, drop_feat_p):
    transforms = list()

    # make copy of graph，
    transforms.append(copy.deepcopy)

    # drop edges
    if drop_edge_p > 0.:
        transforms.append(DropEdges(drop_edge_p))

    # drop features
    if drop_feat_p > 0.:
        transforms.append(DropFeatures(drop_feat_p))

    return Compose(transforms)


class DropFeatures:
    r"""Drops node features with probability p."""

    def __init__(self, p=None, precomputed_weights=True):
        assert 0. < p < 1., 'Dropout probability has to be between 0 and 1, but got %.2f' % p
        self.p = p

    def __call__(self, data):
        drop_mask = torch.empty((data.x.size(1),), dtype=torch.float32, device=data.x.device).uniform_(0, 1) < self.p
        data.x[:, drop_mask] = 0
        return data

    def __repr__(self):
        return '{}(p={})'.format(self.__class__.__name__, self.p)


class DropEdges:
    r"""Drops edges with probability p."""

    def __init__(self, p, force_undirected=False):
        assert 0. < p < 1., 'Dropout probability has to be between 0 and 1, but got %.2f' % p
        self.p = p
        self.force_undirected = force_undirected

    def __call__(self, data):
        edge_index = data.edge_index
        edge_attr = data.edge_attr if 'edge_attr' in data else None
        edge_index, edge_attr = dropout_adj(edge_index, edge_attr, p=self.p, force_undirected=self.force_undirected)
        data.edge_index = edge_index
        if edge_attr is not None:
            data.edge_attr = edge_attr
        return data

    def __repr__(self):
        return '{}(p={}, force_undirected={})'.format(self.__class__.__name__, self.p, self.force_undirected)


def set_batch_size(keepdict):
    num_sample = [len(v) for v in keepdict.values()]
    batch_size = min(num_sample)
    return batch_size


def make_label_dict(targets, mask):
    label_dict = defaultdict(list)
    for idx in range(len(mask)):
        if mask[idx].item():
            label_dict[f'{targets[idx].item()}'].append(idx)
    return label_dict


def make_labels_matrix(batch_size, num_classes, device):
    total = batch_size * num_classes
    label_matrix = torch.zeros(total, num_classes).to(device)
    for i in range(num_classes):
        label_matrix[i * batch_size: (i + 1) * batch_size][:, i] = 1.
    return label_matrix


# class Sampler():
#     def __init__(self, args, data, labels, mask, device):
#         self.args = args
#         self.data = data
#         self.num_classes = len(torch.unique(labels))
#         self.device = device
#         nodes = torch.arange(0, self.data.num_nodes).cuda(device)
#         self.labeled_node_list = nodes[mask].tolist()
#         self.label_dict = make_label_dict(labels, mask)
#         self.batch_size = set_batch_size(self.label_dict)
#         self.label_matrix = make_labels_matrix(self.batch_size, self.num_classes, self.device)
#
#     def sample(self):
#         samples = []
#         for t in range(self.num_classes):
#             t_indices = self.label_dict[f'{t}']
#             try:
#                 sample = np.random.choice(t_indices, self.batch_size, replace=False)
#             except:
#                 sample = np.random.choice(t_indices, self.batch_size, replace=True)
#             samples.append(sample)
#
#         idx_sample = np.concatenate(samples)
#
#         return self.label_matrix, idx_sample, self.batch_size
class Sampler():
    def __init__(self, args, data, labels, mask, device):
        self.args = args
        self.data = data
        self.num_classes = len(torch.unique(labels))
        self.device = device
        nodes = torch.arange(0, self.data.num_nodes).to(device)
        self.labeled_node_list = nodes[mask].tolist()
        self.label_dict = make_label_dict(labels, mask)

        # 检查哪些类别有样本
        self.valid_classes = [t for t in range(self.num_classes) if len(self.label_dict[f'{t}']) > 0]
        self.empty_classes = [t for t in range(self.num_classes) if len(self.label_dict[f'{t}']) == 0]

        if self.empty_classes:
            print(f"警告: 以下类别没有训练样本: {self.empty_classes}")
            print(f"有效类别: {self.valid_classes}")

        # 只对有样本的类别计算 batch_size
        valid_counts = [len(self.label_dict[f'{t}']) for t in self.valid_classes]
        self.batch_size = min(valid_counts) if valid_counts else 1

        # 只对有样本的类别创建 label_matrix
        self.num_valid_classes = len(self.valid_classes)
        self.label_matrix = make_labels_matrix(self.batch_size, self.num_valid_classes, self.device)

        # 创建类别到索引的映射
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.valid_classes)}

    def sample(self):
        samples = []
        # 只对有样本的类别进行采样
        for cls in self.valid_classes:
            t_indices = self.label_dict[f'{cls}']

            # 如果 t_indices 为空，跳过
            if len(t_indices) == 0:
                continue

            try:
                sample = np.random.choice(t_indices, self.batch_size, replace=False)
            except ValueError:
                # 如果样本数少于 batch_size，使用有放回采样
                sample = np.random.choice(t_indices, self.batch_size, replace=True)
            samples.append(sample)

        # 如果没有样本，返回空的 label_matrix
        if len(samples) == 0:
            print("警告: 没有找到任何训练样本")
            return torch.zeros(0, self.num_valid_classes).to(self.device), torch.tensor([], dtype=torch.long).to(
                self.device), 0

        idx_sample = np.concatenate(samples)

        # 返回对应的 label_matrix
        return self.label_matrix, torch.tensor(idx_sample, dtype=torch.long).to(self.device), self.batch_size


class GNN(nn.Module):
    def __init__(self, args, layer_sizes, batchnorm_mm=0.99):
        super().__init__()

        self.input_size, self.representation_size = layer_sizes[0], layer_sizes[-1]
        layers = []
        for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:]):

            if args.network == 'GCN':
                layers.append((GCNConv(in_dim, out_dim), 'x, edge_index -> x'), )
            elif args.network == 'GAT':
                layers.append((GATConv(in_dim, out_dim // 8, heads=8), 'x, edge_index -> x'), )
            elif args.network == 'SAGE':
                layers.append((SAGEConv(in_dim, out_dim), 'x, edge_index -> x'), )

            layers.append(BatchNorm(out_dim, momentum=batchnorm_mm))

            layers.append(nn.PReLU())

        self.model = Sequential('x, edge_index', layers)

    def forward(self, data):
        return self.model(data.x, data.edge_index)

    def reset_parameters(self):
        self.model.reset_parameters()


class Classifier(nn.Module):

    def __init__(self, hidden_size, num_class):
        super().__init__()
        self.linear = nn.Linear(hidden_size, num_class, bias=True)
        self.reset_parameters()

    def forward(self, x):
        logits = self.linear(x)
        prediction = torch.argmax(logits, dim=1)
        return logits, prediction

    def reset_parameters(self):
        # kaiming_uniform
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()


def classcenter(num_classes, anchor_rep, pos_rep, labels, train_mask, device):
    anchor_centroid_list = []
    pos_centroid_list = []
    for m in range(num_classes):
        m_mask = torch.logical_and(labels == m, train_mask)
        m_anchor_rep = anchor_rep[m_mask]
        m_pos_rep = pos_rep[m_mask]
        m_anchor_centroid = m_anchor_rep.mean(0)
        m_pos_centroid = m_pos_rep.mean(0)
        anchor_centroid_list.append(m_anchor_centroid)
        pos_centroid_list.append(m_pos_centroid)
    anchor_centroid = torch.stack(anchor_centroid_list).to(device)
    pos_centroid = torch.stack(pos_centroid_list).to(device)
    matrix = torch.eye(num_classes).to(device)

    return anchor_centroid, pos_centroid, matrix


def supconloss2(anchor_rep, pos_rep, mask, label, n_cls):
    loss_labeled = 0.
    N = 0.
    for m in range(n_cls):
        m_mask = torch.logical_and(label == m, mask)
        m_anchor_rep = anchor_rep[m_mask]
        m_pos_rep = pos_rep[m_mask]
        m_rep = torch.cat((m_anchor_rep, m_pos_rep), 0)
        # shape [N, N]
        l = m_rep.shape[0]
        N += l * (l - 1)
        m_cos_similarity = F.cosine_similarity(m_rep[None, :, :], m_rep[:, None, :], dim=-1)
        not_eye = 1 - torch.eye(m_cos_similarity.shape[0], requires_grad=False, device=m_cos_similarity.device)
        m_cos_similarity *= not_eye  # [N, N]
        loss_labeled += (m_cos_similarity.sum())

    loss_unlabeled = F.cosine_similarity(anchor_rep[~mask], pos_rep[~mask], dim=-1).mean()
    loss = 2 - 2 * (loss_labeled / (N) + loss_unlabeled)

    return loss
