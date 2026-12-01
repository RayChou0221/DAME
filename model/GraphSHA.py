import torch
import torch.nn.functional as F
from torch_scatter import scatter_add
import numpy as np
from scipy.linalg import expm
import warnings
from .BaseModel import BaseModel
from torch_geometric.utils import to_dense_batch

warnings.filterwarnings("ignore")


class GraphSHA(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)
        self.prev_out = None
        self.get_local_idx_info()
        if params['gdc'] == 'ppr':
            self.neighbor_dist_list = get_PPR_adj(data.x, data.edge_index, alpha=0.05, k=128)
        elif params['gdc'] == 'hk':
            self.neighbor_dist_list = get_heat_adj(data.x, data.edge_index, t=5.0, eps=0.0001)
        elif params['gdc'] == 'none':
            self.neighbor_dist_list = get_ins_neighbor_dist(data.y.size(0), data.edge_index, self.data.train_mask,
                                                            device)

    def get_local_idx_info(self):
        self.train_idx = self.data.train_mask.nonzero().squeeze()
        train_idx_list = self.train_idx.cpu().tolist()
        local2global = {i: train_idx_list[i] for i in range(len(train_idx_list))}
        global2local = dict([val, key] for key, val in local2global.items())
        idx_info_list = [item.cpu().tolist() for item in self.idx_info]
        self.idx_info_local = [torch.tensor(list(map(global2local.get, cls_idx))) for cls_idx in idx_info_list]

    def train_epoch(self, epoch):
        x = self.data.x
        edge_index = self.data.edge_index

        self.model.train()
        self.optimizer.zero_grad()

        # Augment nodes
        if epoch > self.params['warmup']:
            # identifying source samples
            prev_out_local = self.prev_out[self.train_idx]
            sampling_src_idx, sampling_dst_idx = sampling_node_source(self.class_num_list, prev_out_local,
                                                                      self.idx_info_local,
                                                                      self.train_idx, self.params['tau'],
                                                                      self.params['max'], self.params['no_mask'])

            # semimxup
            new_edge_index = neighbor_sampling(x.size(0), edge_index, sampling_src_idx, self.neighbor_dist_list)
            beta = torch.distributions.beta.Beta(1, 100)
            lam = beta.sample((len(sampling_src_idx),)).unsqueeze(1)
            new_x = saliency_mixup(x, sampling_src_idx, sampling_dst_idx, lam)

        else:
            sampling_src_idx, sampling_dst_idx = sampling_idx_individual_dst(self.class_num_list, self.idx_info,
                                                                             self.device)
            beta = torch.distributions.beta.Beta(2, 2)
            lam = beta.sample((len(sampling_src_idx),)).unsqueeze(1)
            new_edge_index = duplicate_neighbor(x.size(0), edge_index, sampling_src_idx)
            new_x = saliency_mixup(x, sampling_src_idx, sampling_dst_idx, lam)

        # Get predictions
        output = self.model(new_x, new_edge_index)
        self.prev_out = (output[:x.size(0)]).detach().clone()

        # Train_mask modification
        add_num = output.shape[0] - self.data.train_mask.shape[0]
        new_train_mask = torch.ones(add_num, dtype=torch.bool, device=x.device)
        new_train_mask = torch.cat((self.data.train_mask, new_train_mask), dim=0)

        # Label modification
        new_y = self.data.y[sampling_src_idx].clone()
        new_y = torch.cat((self.data.y[self.data.train_mask], new_y), dim=0)

        # Compute Loss
        loss = self.criterion(output[new_train_mask], new_y)
        loss.backward()
        self.optimizer.step()


@torch.no_grad()
def get_ins_neighbor_dist(num_nodes, edge_index, train_mask, device):
    """
    Compute adjacent node distribution.
    """
    ## Utilize GPU ##
    train_mask = train_mask.clone().to(device)
    edge_index = edge_index.clone().to(device)
    row, col = edge_index[0], edge_index[1]

    # Compute neighbor distribution
    neighbor_dist_list = []
    for j in range(num_nodes):
        neighbor_dist = torch.zeros(num_nodes, dtype=torch.float32).to(device)

        idx = row[(col == j)]
        neighbor_dist[idx] = neighbor_dist[idx] + 1
        neighbor_dist_list.append(neighbor_dist)

    neighbor_dist_list = torch.stack(neighbor_dist_list, dim=0)
    neighbor_dist_list = F.normalize(neighbor_dist_list, dim=1, p=1)

    return neighbor_dist_list


def get_adj_matrix(x, edge_index) -> np.ndarray:
    num_nodes = x.shape[0]
    adj_matrix = np.zeros(shape=(num_nodes, num_nodes))
    for i, j in zip(edge_index[0], edge_index[1]):
        adj_matrix[i, j] = 1.
    return adj_matrix


def get_heat_matrix(
        adj_matrix: np.ndarray,
        t: float = 5.0) -> np.ndarray:
    num_nodes = adj_matrix.shape[0]
    A_tilde = adj_matrix + np.eye(num_nodes)
    D_tilde = np.diag(1 / np.sqrt(A_tilde.sum(axis=1)))
    H = D_tilde @ A_tilde @ D_tilde
    return expm(-t * (np.eye(num_nodes) - H))


def get_top_k_matrix(A: np.ndarray, k: int = 128) -> np.ndarray:
    num_nodes = A.shape[0]
    row_idx = np.arange(num_nodes)
    A[A.argsort(axis=0)[:num_nodes - k], row_idx] = 0.
    norm = A.sum(axis=0)
    norm[norm <= 0] = 1  # avoid dividing by zero
    return A / norm


def get_ppr_matrix(
        adj_matrix: np.ndarray,
        alpha: float = 0.05) -> np.ndarray:
    num_nodes = adj_matrix.shape[0]
    A_tilde = adj_matrix + np.eye(num_nodes)
    D_tilde = np.diag(1 / np.sqrt(A_tilde.sum(axis=1)))
    H = D_tilde @ A_tilde @ D_tilde
    return alpha * np.linalg.inv(np.eye(num_nodes) - (1 - alpha) * H)  # numpy, [N, N]


def get_clipped_matrix(A: np.ndarray, eps: float = 0.01) -> np.ndarray:
    num_nodes = A.shape[0]
    A[A < eps] = 0.
    norm = A.sum(axis=0)
    norm[norm <= 0] = 1  # avoid dividing by zero
    return A / norm


def get_PPR_adj(x, edge_index, alpha=0.05, k=None, eps=None):
    assert ((k == None and eps != None) or (k != None and eps == None))

    adj_matrix = get_adj_matrix(x, edge_index)
    ppr_matrix = get_ppr_matrix(adj_matrix, alpha=alpha)

    if k != None:
        ppr_matrix = get_top_k_matrix(ppr_matrix, k=k)
    elif eps != None:
        ppr_matrix = get_clipped_matrix(ppr_matrix, eps=eps)
    else:
        raise ValueError

    return torch.tensor(ppr_matrix).float().to(x.device)


def get_heat_adj(x, edge_index, t=5.0, k=None, eps=None):
    assert ((k == None and eps != None) or (k != None and eps == None))
    adj_matrix = get_adj_matrix(x, edge_index)
    heat_matrix = get_heat_matrix(adj_matrix, t=t)

    if k != None:
        heat_matrix = get_top_k_matrix(heat_matrix, k=k)
    elif eps != None:
        heat_matrix = get_clipped_matrix(heat_matrix, eps=eps)
    else:
        raise ValueError

    return torch.tensor(heat_matrix).float().to(x.device)


@torch.no_grad()
def neighbor_sampling(total_node, edge_index, sampling_src_idx,
                      neighbor_dist_list, train_node_mask=None):
    """
    Neighbor Sampling - Mix adjacent node distribution and samples neighbors from it
    Input:
        total_node:         # of nodes; scalar
        edge_index:         Edge index; [2, # of edges]
        sampling_src_idx:   Source node index for augmented nodes; [# of augmented nodes]
        sampling_dst_idx:   Target node index for augmented nodes; [# of augmented nodes]
        neighbor_dist_list: Adjacent node distribution of whole nodes; [# of nodes, # of nodes]
        prev_out:           Model prediction of the previous step; [# of nodes, n_cls]
        train_node_mask:    Mask for not removed nodes; [# of nodes]
    Output:
        new_edge_index:     original edge index + sampled edge index
        dist_kl:            kl divergence of target nodes from source nodes; [# of sampling nodes, 1]
    """
    ## Exception Handling ##
    device = edge_index.device
    sampling_src_idx = sampling_src_idx.clone().to(device)

    # Find the nearest nodes and mix target pool
    mixed_neighbor_dist = neighbor_dist_list[sampling_src_idx]

    # Compute degree
    col = edge_index[1]
    degree = scatter_add(torch.ones_like(col), col)
    if len(degree) < total_node:
        degree = torch.cat([degree, degree.new_zeros(total_node - len(degree))], dim=0)
    if train_node_mask is None:
        train_node_mask = torch.ones_like(degree, dtype=torch.bool)
    degree_dist = scatter_add(torch.ones_like(degree[train_node_mask]), degree[train_node_mask]).to(device).type(
        torch.float32)

    # Sample degree for augmented nodes
    prob = degree_dist.unsqueeze(dim=0).repeat(len(sampling_src_idx), 1)
    aug_degree = torch.multinomial(prob, 1).to(device).squeeze(dim=1)  # (m)
    max_degree = degree.max().item() + 1
    aug_degree = torch.min(aug_degree, degree[sampling_src_idx])

    # Sample neighbors
    new_tgt = torch.multinomial(mixed_neighbor_dist + 1e-12, max_degree)
    tgt_index = torch.arange(max_degree).unsqueeze(dim=0).to(device)
    new_col = new_tgt[(tgt_index - aug_degree.unsqueeze(dim=1) < 0)]
    new_row = (torch.arange(len(sampling_src_idx)).to(device) + total_node)
    new_row = new_row.repeat_interleave(aug_degree)
    inv_edge_index = torch.stack([new_col, new_row], dim=0)
    new_edge_index = torch.cat([edge_index, inv_edge_index], dim=1)

    return new_edge_index


@torch.no_grad()
def sampling_node_source(class_num_list, prev_out_local, idx_info_local, train_idx, tau=2, max_flag=False,
                         no_mask=False):
    max_num, n_cls = max(class_num_list), len(class_num_list)
    if not max_flag:  # mean
        max_num = sum(class_num_list) / n_cls
    sampling_list = max_num * torch.ones(n_cls) - torch.tensor(class_num_list)

    prev_out_local = F.softmax(prev_out_local / tau, dim=1)
    prev_out_local = prev_out_local.cpu()

    src_idx_all = []
    dst_idx_all = []
    for cls_idx, num in enumerate(sampling_list):
        num = int(num.item())
        if num <= 0:
            continue

        # 获取当前类别的样本索引
        cls_indices = idx_info_local[cls_idx]

        # 如果该类别没有样本，跳过
        if len(cls_indices) == 0:
            continue

        # first sampling - 确保 prob 是 1D 张量
        # prob = 1 - prev_out_local[cls_indices][:, cls_idx]
        prob = 1 - prev_out_local[cls_indices, cls_idx]  # 更简洁的索引方式

        # 确保 prob 是 1D
        if prob.dim() == 0:
            prob = prob.unsqueeze(0)

        # 如果 prob 中所有值都接近 0，添加小的 epsilon
        if prob.sum() < 1e-12:
            prob = torch.ones_like(prob) / len(prob)
        else:
            prob = prob + 1e-12

        # 确保采样数量不超过可用样本数
        actual_num = min(num, len(prob))
        if actual_num <= 0:
            continue

        src_idx_local = torch.multinomial(prob, actual_num, replacement=True)
        src_idx = train_idx[cls_indices[src_idx_local]]

        # second sampling
        conf_src = prev_out_local[cls_indices[src_idx_local]]
        if not no_mask:
            conf_src[:, cls_idx] = 0

        # 处理 conf_src 维度问题
        if conf_src.dim() == 1:
            conf_src = conf_src.unsqueeze(0)

        # 确保每行的概率和为1
        conf_src = conf_src + 1e-12
        conf_src = conf_src / conf_src.sum(dim=1, keepdim=True)

        # 采样邻居类别
        neighbor_cls = torch.multinomial(conf_src, 1).squeeze().tolist()

        # 如果 neighbor_cls 是 int，转换为 list
        if isinstance(neighbor_cls, int):
            neighbor_cls = [neighbor_cls]

        # third sampling
        dst_idx = []
        for i, cls in enumerate(neighbor_cls):
            # 检查类别是否存在
            if cls >= len(idx_info_local) or len(idx_info_local[cls]) == 0:
                # 如果类别不存在，使用当前类别
                cls = cls_idx

            cls_indices_dst = idx_info_local[cls]
            if len(cls_indices_dst) == 0:
                continue

            # 获取该类别的概率
            neighbor_prob = prev_out_local[cls_indices_dst, cls_idx]

            # 确保是 1D
            if neighbor_prob.dim() == 0:
                neighbor_prob = neighbor_prob.unsqueeze(0)

            # 添加 epsilon 并归一化
            neighbor_prob = neighbor_prob + 1e-12
            neighbor_prob = neighbor_prob / neighbor_prob.sum()

            # 采样一个目标节点
            dst_idx_local = torch.multinomial(neighbor_prob, 1)[0]
            dst_idx.append(train_idx[cls_indices_dst[dst_idx_local]])

        # 如果采样的目标节点数量与源节点数量不匹配，调整
        if len(dst_idx) == 0:
            continue

        dst_idx = torch.tensor(dst_idx).to(src_idx.device)

        # 确保 dst_idx 长度与 src_idx 相同
        if len(dst_idx) != len(src_idx):
            # 如果目标节点少于源节点，补充
            if len(dst_idx) < len(src_idx):
                # 使用最后一个目标节点补充
                extra = dst_idx[-1].repeat(len(src_idx) - len(dst_idx))
                dst_idx = torch.cat([dst_idx, extra])
            else:
                # 如果目标节点多于源节点，截断
                dst_idx = dst_idx[:len(src_idx)]

        src_idx_all.append(src_idx)
        dst_idx_all.append(dst_idx)

    # 如果没有采样到任何节点，返回空张量
    if not src_idx_all:
        return torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)

    src_idx_all = torch.cat(src_idx_all)
    dst_idx_all = torch.cat(dst_idx_all)

    return src_idx_all, dst_idx_all


# @torch.no_grad()
# def sampling_node_source(class_num_list, prev_out_local, idx_info_local, train_idx, tau=2, max_flag=False,
#                          no_mask=False):
#     max_num, n_cls = max(class_num_list), len(class_num_list)
#     if not max_flag:  # mean
#         max_num = sum(class_num_list) / n_cls
#     sampling_list = max_num * torch.ones(n_cls) - torch.tensor(class_num_list)
#
#     prev_out_local = F.softmax(prev_out_local / tau, dim=1)
#     prev_out_local = prev_out_local.cpu()
#
#     src_idx_all = []
#     dst_idx_all = []
#     for cls_idx, num in enumerate(sampling_list):
#         num = int(num.item())
#         if num <= 0:
#             continue
#
#         # first sampling
#         prob = 1 - prev_out_local[idx_info_local[cls_idx]][:, cls_idx].squeeze()
#         src_idx_local = torch.multinomial(prob + 1e-12, num, replacement=True)
#         src_idx = train_idx[idx_info_local[cls_idx][src_idx_local]]
#
#         # second sampling
#         conf_src = prev_out_local[idx_info_local[cls_idx][src_idx_local]]
#         if not no_mask:
#             conf_src[:, cls_idx] = 0
#         neighbor_cls = torch.multinomial(conf_src + 1e-12, 1).squeeze().tolist()
#
#         # third sampling
#         neighbor = [prev_out_local[idx_info_local[cls]][:, cls_idx] for cls in neighbor_cls]
#         dst_idx = []
#         for i, item in enumerate(neighbor):
#             dst_idx_local = torch.multinomial(item + 1e-12, 1)[0]
#             dst_idx.append(train_idx[idx_info_local[neighbor_cls[i]][dst_idx_local]])
#         dst_idx = torch.tensor(dst_idx).to(src_idx.device)
#
#         src_idx_all.append(src_idx)
#         dst_idx_all.append(dst_idx)
#
#     src_idx_all = torch.cat(src_idx_all)
#     dst_idx_all = torch.cat(dst_idx_all)
#
#     return src_idx_all, dst_idx_all


def saliency_mixup(x, sampling_src_idx, sampling_dst_idx, lam):
    new_src = x[sampling_src_idx.to(x.device), :].clone()
    new_dst = x[sampling_dst_idx.to(x.device), :].clone()
    lam = lam.to(x.device)

    mixed_node = lam * new_src + (1 - lam) * new_dst
    new_x = torch.cat([x, mixed_node], dim=0)
    return new_x


@torch.no_grad()
def sampling_idx_individual_dst(class_num_list, idx_info, device):
    # Selecting src & dst nodes
    max_num, n_cls = max(class_num_list), len(class_num_list)
    sampling_list = max_num * torch.ones(n_cls) - torch.tensor(class_num_list)
    new_class_num_list = torch.Tensor(class_num_list).to(device)

    # Compute # of source nodes
    sampling_src_idx = [cls_idx[torch.randint(len(cls_idx), (int(samp_num.item()),))]
                        for cls_idx, samp_num in zip(idx_info, sampling_list)]
    sampling_src_idx = torch.cat(sampling_src_idx)

    # Generate corresponding destination nodes
    prob = torch.log(new_class_num_list.float()) / new_class_num_list.float()
    prob = prob.repeat_interleave(new_class_num_list.long())
    temp_idx_info = torch.cat(idx_info)
    dst_idx = torch.multinomial(prob, sampling_src_idx.shape[0], True)
    sampling_dst_idx = temp_idx_info[dst_idx]

    # Sorting src idx with corresponding dst idx
    sampling_src_idx, sorted_idx = torch.sort(sampling_src_idx)
    sampling_dst_idx = sampling_dst_idx[sorted_idx]

    return sampling_src_idx, sampling_dst_idx


@torch.no_grad()
def duplicate_neighbor(total_node, edge_index, sampling_src_idx):
    """Duplicate edges of source nodes for sampled nodes."""
    device = edge_index.device
    row, col = edge_index

    # 为每个采样源节点分配新节点ID
    new_node_ids = torch.arange(len(sampling_src_idx), device=device) + total_node

    # 收集所有要添加的边
    new_rows = []
    new_cols = []

    for i, src in enumerate(sampling_src_idx):
        # 获取源节点的所有出边
        mask = (row == src)
        neighbors = col[mask]

        if len(neighbors) > 0:
            # 新节点连接到源节点的所有邻居
            new_rows.append(torch.full_like(neighbors, new_node_ids[i]))
            new_cols.append(neighbors)

    # 如果没有边要添加
    if not new_rows:
        return edge_index

    # 拼接所有新边 (new_row -> new_col)
    new_row = torch.cat(new_rows)
    new_col = torch.cat(new_cols)
    inv_edge_index = torch.stack([new_row, new_col], dim=0)

    # 合并原始边和新边
    new_edge_index = torch.cat([edge_index, inv_edge_index], dim=1)

    return new_edge_index
