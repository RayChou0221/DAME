import torch
import warnings
import numpy as np
import torch.nn.functional as F
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import spmm, degree
from sklearn_extra.cluster import KMedoids
from .BaseModel import BaseModel

warnings.filterwarnings("ignore")


class NodeImport(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)

        self.class_num_tensor = torch.Tensor(self.class_num_list).to(device).float()

        # Sample a meta set for our method using KMedoid
        data_meta_mask = torch.zeros_like(self.data.y).bool()

        if self.params['context_emb'] == 'SSGC':
            P_KM = SSGC_Embedding(self.data.x, self.data.edge_index,
                                  k=self.params['km_depth'], alpha=self.params['km_alpha'])
        elif self.params['context_emb'] == 'APPNP':
            P_KM = APPNP_Embedding(self.data.x, self.data.edge_index,
                                   k=self.params['km_depth'], alpha=self.params['km_alpha'])
        else:
            raise NotImplementedError("Undefined Embedding!")
        P_KM = P_KM.cpu().numpy()

        new_idx_info = []
        meta_idx_info = []
        for i in range(self.num_cls):
            class_idx_tensor = self.idx_info[i]
            tmp_num_nodes = class_idx_tensor.size(0)
            class_idx_numpy = class_idx_tensor.cpu().numpy()
            train_emb = P_KM[class_idx_numpy]
            tmp_kmedoids = KMedoids(n_clusters=self.params['meta_size'], method=self.params['km_method'],
                                    metric=self.params['km_metric'], init=self.params['km_init']).fit(train_emb)

            selected_local_idx = torch.tensor(tmp_kmedoids.medoid_indices_).to(self.device)
            selected_mask = torch.zeros(tmp_num_nodes).bool().to(device)
            selected_mask[selected_local_idx] = True
            tmp_meta = class_idx_tensor[selected_mask]
            non_selected_mask = torch.logical_not(selected_mask)
            new_idx_info.append(class_idx_tensor[non_selected_mask])
            meta_idx_info.append(tmp_meta)
            # recompute the mask
            data_meta_mask[tmp_meta] = True
            self.data.train_mask[tmp_meta] = False

        # self.idx_info = new_idx_info
        self.meta_idx_info = meta_idx_info

        # Prepare for Importance Calculation #
        if self.params['context_emb'] == 'SSGC':
            self.context_embedding = SSGC_Embedding
        elif self.params['context_emb'] == 'APPNP':
            self.context_embedding = APPNP_Embedding
        else:
            raise NotImplementedError("Undefined Architecture!")

        self.filtering_mask_train = torch.ones(torch.sum(self.data.train_mask).item()).bool().to(self.device)
        self.filtering_mask_syn = None
        self.filtering_mask_unlabeled = None
        self.pesudo_y = None

        self.in_neighbor_dist = get_in_neighbor_dist(self.data.edge_index, self.data.x.size(0))
        self.aux_pool_idx = torch.cat(self.idx_info)
        self.aux_pool_label = self.data.y[self.aux_pool_idx]
        self.beta = torch.distributions.beta.Beta(2, 2)

        self.Y = F.one_hot(data.y, num_classes=self.num_cls)

    def train_epoch(self, epoch):
        self.model.train()
        self.optimizer.zero_grad()  # 先清除梯度

        if epoch > 1:
            # Synthesize nodes
            center_idx, aux_idx = sample_synthesis_pair(self.class_num_tensor, self.idx_info, self.aux_pool_idx,
                                                        self.aux_pool_label)

            lambdas = self.beta.sample((center_idx.size(0), 1)).to(self.device)
            new_edge_index = sample_neighbors(self.data.edge_index, self.data.x.size(0),
                                              self.in_neighbor_dist, center_idx, aux_idx,
                                              lambdas, self.train_node_mask)
            new_x = mix_feature(self.data.x, center_idx, aux_idx, lambdas)
            new_y = torch.cat([self.data.y, self.data.y[center_idx]])
            Y_mixed = lambdas * F.one_hot(self.data.y[center_idx], num_classes=self.num_cls) + (
                    1 - lambdas) * F.one_hot(
                self.data.y[aux_idx], num_classes=self.num_cls)
            new_Y = torch.cat([self.Y, Y_mixed], dim=0)

            # Recalculate the mask
            not_syn_mask = torch.zeros_like(center_idx).bool()
            tmp_data_train_mask = torch.cat([self.data.train_mask, not_syn_mask])
            tmp_data_unlabeled_mask = torch.cat([self.data.unlabel_mask, not_syn_mask])

            tmp_data_meta_mask = subsample_meta_mask(self.meta_idx_info,
                                                     int(self.params['meta_size'] * (1 - self.params['meta_drop'])),
                                                     self.data.x.size(0))
            tmp_data_meta_mask = tmp_data_meta_mask.to(self.device)
            tmp_data_meta_mask = torch.cat([tmp_data_meta_mask, not_syn_mask])

            tmp_data_syn_mask = torch.cat([torch.zeros_like(self.data.train_mask).bool(),
                                           torch.ones_like(center_idx).bool()])

            # Calculate node importance
            P = self.context_embedding(new_x, new_edge_index, k=self.params['depth'], alpha=self.params['alpha'])
            output = self.model(new_x, new_edge_index, None)
            S = F.softmax(output, dim=1)

            # for training nodes
            individual_importance = calculate_importance(P[tmp_data_train_mask], P[tmp_data_meta_mask],
                                                         S[tmp_data_train_mask], S[tmp_data_meta_mask],
                                                         new_Y[tmp_data_train_mask], new_Y[tmp_data_meta_mask])
            self.filtering_mask_train = individual_importance > 0.

            # for unlabeled nodes
            self.pesudo_y = torch.max(S, dim=1)[1]
            pesudo_Y = F.one_hot(self.pesudo_y, num_classes=self.num_cls)
            individual_importance_unlabeled = calculate_importance(P[tmp_data_unlabeled_mask],
                                                                   P[tmp_data_meta_mask],
                                                                   S[tmp_data_unlabeled_mask],
                                                                   S[tmp_data_meta_mask],
                                                                   pesudo_Y[tmp_data_unlabeled_mask],
                                                                   new_Y[tmp_data_meta_mask])
            self.filtering_mask_unlabeled = individual_importance_unlabeled > 0.

            # for synthetic nodes
            individual_importance_syn = calculate_importance(P[tmp_data_syn_mask], P[tmp_data_meta_mask],
                                                             S[tmp_data_syn_mask], S[tmp_data_meta_mask],
                                                             new_Y[tmp_data_syn_mask], new_Y[tmp_data_meta_mask])
            self.lambdas = lambdas
            self.tmp_data_syn_mask = tmp_data_syn_mask
            self.center_idx=center_idx
            self.aux_idx=aux_idx
            self.tmp_data_unlabeled_mask=tmp_data_unlabeled_mask

        else:
            tmp_data_train_mask = self.data.train_mask.clone()
            tmp_data_unlabeled_mask = self.data.unlabel_mask.clone()
            new_x = self.data.x.clone()
            new_edge_index = self.data.edge_index.clone()
            new_y = self.data.y.clone()

        output = self.model(new_x, new_edge_index)  # 前向传播

        # loss for labeled nodes
        loss = self.criterion(output[tmp_data_train_mask][self.filtering_mask_train],
                              new_y[tmp_data_train_mask][self.filtering_mask_train])

        # loss for synthetic nodes
        if self.filtering_mask_syn is not None:
            syn_loss_1 = self.lambdas[self.filtering_mask_syn, 0] * F.cross_entropy(
                output[self.tmp_data_syn_mask][self.filtering_mask_syn],
                self.data.y[self.center_idx][self.filtering_mask_syn],
                reduction='none')
            syn_loss_2 = (1 - self.lambdas[self.filtering_mask_syn, 0]) * F.cross_entropy(
                output[self.tmp_data_syn_mask][self.filtering_mask_syn], self.data.y[self.aux_idx][self.filtering_mask_syn],
                reduction='none')
            syn_loss = torch.mean(syn_loss_1 + syn_loss_2)
            loss += self.params['syn_scale'] * syn_loss

        # loss for unlabeled nodes
        if self.pesudo_y is not None and epoch > self.params['ul_warmup']:
            tmp_scale = ul_scale_schedule(epoch, self.params['ul_decay_epoch']) * self.params['ul_scale']
            ul_loss = self.criterion(output[tmp_data_unlabeled_mask][self.filtering_mask_unlabeled],
                                     self.pesudo_y[self.tmp_data_unlabeled_mask][self.filtering_mask_unlabeled])
            loss += tmp_scale * ul_loss

        loss.backward()

        self.optimizer.step()


@torch.no_grad()
def sample_synthesis_pair(class_num_tensor, idx_info, aux_pool_idx, aux_pool_label):
    max_num = class_num_tensor.max().long().item()

    # Sampling center nodes
    center_idx = []
    for l, item in enumerate(idx_info):
        class_size = item.size(0)
        tmp_idx = torch.randint(class_size, (max_num - class_size,))
        center_idx.append(item[tmp_idx])
    center_idx = torch.cat(center_idx, dim=0)

    # Sampling auxiliary nodes
    prob = torch.log(class_num_tensor) / class_num_tensor
    aux_pool_prob = prob[aux_pool_label]
    tmp_idx = torch.multinomial(aux_pool_prob, center_idx.size(0), replacement=True)
    aux_idx = aux_pool_idx[tmp_idx]

    # Sort source nodes
    center_idx, sorted_idx = torch.sort(center_idx)
    aux_idx = aux_idx[sorted_idx]

    return center_idx, aux_idx


def normalize_adjacency(edge_index, num_nodes):
    edge_index, edge_weight = gcn_norm(edge_index, None, num_nodes, False,
                                       True, 'source_to_target')
    sp_adj = torch.sparse_coo_tensor(edge_index, edge_weight,
                                     (num_nodes, num_nodes))
    return sp_adj.t()  # return sp_adj -> Old Version


def SSGC_Embedding(x, edge_index, k: int, alpha: float):
    sp_adj = normalize_adjacency(edge_index, x.size(0))
    ret_x = torch.zeros_like(x)
    tmp_x = x
    for _ in range(k):
        tmp_x = spmm(sp_adj, tmp_x)
        ret_x += (1 - alpha) * tmp_x + alpha * x
    return ret_x / k


def APPNP_Embedding(x, edge_index, k: int, alpha: float):
    sp_adj = normalize_adjacency(edge_index, x.size(0))
    x_0 = x.clone()
    for _ in range(k):
        x = (1 - alpha) * spmm(sp_adj, x) + alpha * x_0
    return x


def get_in_neighbor_dist(edge_index, num_nodes):
    src, dst = edge_index

    adj_list = []
    for i in range(num_nodes):
        adj_i = torch.zeros(num_nodes, dtype=torch.float32).to(edge_index.device)
        src_idx = src[dst == i]
        for j in src_idx:
            adj_i[j] = adj_i[j] + 1
        adj_list.append(adj_i)

    adj_list = torch.stack(adj_list, dim=0)
    adj_list = F.normalize(adj_list, p=1.0, dim=1)
    return adj_list


def sample_neighbors(edge_index, num_nodes, in_neighbor_dist, center_idx, aux_idx, lambdas, train_node_mask=None):
    src, dst = edge_index

    mixed_neig_prob = lambdas * in_neighbor_dist[center_idx] + (1 - lambdas) * in_neighbor_dist[aux_idx]

    # sample degree
    in_degree = degree(dst, num_nodes=num_nodes)
    max_degree = in_degree.max().int().item() + 1
    degree_dist = torch.zeros((max_degree,)).to(dst.device)
    if train_node_mask is None:
        train_node_mask = torch.ones_like(in_degree).bool()
    degree_dist.scatter_add_(0, in_degree[train_node_mask].long(),
                             torch.ones_like(in_degree[train_node_mask]))
    degree_dist = degree_dist.repeat((center_idx.size(0), 1))
    sampled_degree = torch.multinomial(degree_dist, 1).squeeze(dim=1)
    sampled_degree = torch.min(sampled_degree, in_degree[center_idx])

    # Sample neighbor
    sampled_neighbors = torch.multinomial(mixed_neig_prob + 1e-12, max_degree)
    tmp_idx = torch.arange(max_degree).to(dst.device)
    new_neighbor = sampled_neighbors[(tmp_idx.unsqueeze(dim=0) - sampled_degree.unsqueeze(dim=1)) < 0]
    new_nodes = torch.arange(sampled_degree.size(0)).to(dst.device) + num_nodes
    new_nodes = torch.repeat_interleave(new_nodes, sampled_degree.long())

    new_src = torch.cat([src, new_neighbor], dim=0)
    new_dst = torch.cat([dst, new_nodes], dim=0)

    return torch.stack([new_src, new_dst], dim=0)


def mix_feature(old_x, center_idx, aux_idx, lambdas):
    new_x = old_x.clone()

    # feature mixup
    aug_x = lambdas * new_x[center_idx] + (1 - lambdas) * new_x[aux_idx]

    return torch.cat([new_x, aug_x], dim=0)


def subsample_meta_mask(meta_idx_info, subsampled_size, num_nodes):
    ret_mask = torch.zeros(num_nodes).bool().to(meta_idx_info[0].device)
    subsampled_size = max(subsampled_size, 1)

    for item in meta_idx_info:
        shuffled_item = item[torch.randperm(item.size(0))]
        ret_mask[shuffled_item[:subsampled_size]] = True

    return ret_mask


def ul_scale_schedule(cur_epoch, maxi_epoch: int = 500):
    if cur_epoch > maxi_epoch:
        return 0.0
    else:
        return np.cos((cur_epoch / maxi_epoch) * np.pi * 0.5)


def calculate_importance(P_train, P_val, S_train, S_val, Y_train, Y_val):
    """
    Calculate the importance of training samples in a machine learning model.

    Parameters:
    P_train (Tensor): Aggregated features for training data, represented as (\tilde{A}_{train}X).
                      Size is (n_train, d), where n_train is the number of training samples
                      and d is the feature dimension.
    P_val (Tensor): Aggregated features for validation data, represented as (\tilde{A}_{valid}X).
                    Size is (n_valid, d), where n_valid is the number of validation samples
                    and d is the feature dimension.
    S_train (Tensor): Softmax output from the model for training data.
                      Size is (n_train, c), where c is the number of classes.
    S_val (Tensor): Softmax output from the model for validation data.
                    Size is (n_valid, c), where c is the number of classes.
    Y_train (Tensor): Label matrix for training data.
                      Size is (n_train, c), where c is the number of classes.
    Y_val (Tensor): Label matrix for validation data.
                    Size is (n_valid, c), where c is the number of classes.

    Returns:
    Tensor: A vector of importance scores for each training sample.
    """
    # Compute the dot product of aggregated feature matrices for training and validation data.
    # This results in a matrix of size (n_train, n_valid) representing feature similarities.
    u = torch.matmul(P_train, P_val.T)

    # Compute the dot product of the discrepancy matrices between softmax outputs and actual labels
    # for training and validation data. This results in a matrix of size (n_train, n_valid)
    # representing prediction discrepancies.
    v = torch.matmul(S_train - Y_train, (S_val - Y_val).T)

    # Sum the element-wise product of the two matrices along the second dimension (n_valid).
    # This results in a vector of size (n_train) representing the importance score of each training sample.
    imp = torch.sum(u * v, dim=1)

    return imp
