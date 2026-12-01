import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv
from torch_geometric.nn import SAGEConv
from torch_geometric.nn import GATConv


# 一层GNN
class StandGNN1(nn.Module):
    def __init__(self, model, nfeat, nclass):
        super(StandGNN1, self).__init__()

        if model == 'GCN':
            self.conv1 = GCNConv(in_channels=nfeat, out_channels=nclass)
        elif model == 'SAGE':
            self.conv1 = SAGEConv(in_channels=nfeat, out_channels=nclass)
        elif model == 'GAT':
            self.conv1 = GATConv(in_channels=nfeat, out_channels=nclass, heads=1, concat=False)

    def reset_parameters(self):
        self.conv1.reset_parameters()

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        return x


# 两层GNN
class StandGNN2(nn.Module):
    def __init__(self, model, nfeat, hidden, nclass, dropout):
        super(StandGNN2, self).__init__()

        if model == 'GCN':
            self.conv1 = GCNConv(in_channels=nfeat, out_channels=hidden)
            self.conv2 = GCNConv(in_channels=hidden, out_channels=nclass)
        elif model == 'SAGE':
            self.conv1 = SAGEConv(in_channels=nfeat, out_channels=hidden)
            self.conv2 = SAGEConv(in_channels=hidden, out_channels=nclass)
        elif model == 'GAT':
            num_head = 4
            head_dim = hidden // num_head
            self.conv1 = GATConv(in_channels=nfeat, out_channels=head_dim, heads=num_head, concat=True)
            self.conv2 = GATConv(in_channels=hidden, out_channels=nclass, heads=1, concat=False)

        self.dropout = dropout

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    def forward(self, x, edge_index, edge_weight=None, return_emb=False):
        x = self.conv1(x, edge_index, edge_weight)
        emb_hidden = F.relu(x)  # ✅ hidden维节点嵌入，用于t‑SNE
        x = F.dropout(emb_hidden, p=self.dropout, training=self.training)
        logits = self.conv2(x, edge_index, edge_weight)
        if return_emb:
            return logits, emb_hidden
        return logits

    # def forward(self, x, edge_index, edge_weight=None):
    #     x = self.conv1(x, edge_index, edge_weight)
    #     x = F.relu(x)
    #     x = F.dropout(x, p=self.dropout, training=self.training)
    #     x = self.conv2(x, edge_index, edge_weight)
    #     return x


# 多层GNN
class StandGNNX(nn.Module):
    def __init__(self, model, nfeat, hidden, nclass, dropout, nlayer=3):
        super(StandGNNX, self).__init__()

        if model == 'GCN':
            self.conv1 = GCNConv(in_channels=nfeat, out_channels=hidden)
            self.convx = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(nlayer - 2)])
            self.conv2 = GCNConv(in_channels=hidden, out_channels=nclass)
        elif model == 'SAGE':
            self.conv1 = SAGEConv(in_channels=nfeat, out_channels=hidden)
            self.convx = nn.ModuleList([SAGEConv(hidden, hidden) for _ in range(nlayer - 2)])
            self.conv2 = SAGEConv(in_channels=hidden, out_channels=nclass)
        elif model == 'GAT':
            num_head = 4
            head_dim = hidden // num_head
            self.conv1 = GATConv(in_channels=nfeat, out_channels=head_dim, heads=num_head, concat=True)
            self.convx = nn.ModuleList([GATConv(hidden, head_dim, heads=num_head) for _ in range(nlayer - 2)])
            self.conv2 = GATConv(in_channels=hidden, out_channels=nclass, heads=1, concat=False)

        self.dropout = dropout

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        for iter_layer in self.convx:
            iter_layer.reset_parameters()

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))

        for iter_layer in self.convx:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(iter_layer(x, edge_index))

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)

        return x


def init_gnn_network(model, nfeat, hidden, nclass, dropout, nlayer):
    if nlayer == 1:
        return StandGNN1(model, nfeat, nclass)
    elif nlayer == 2:
        return StandGNN2(model, nfeat, hidden, nclass, dropout)
    else:
        return StandGNNX(model, nfeat, hidden, nclass, dropout, nlayer)
