import torch
from torch_geometric.utils import to_dense_batch
from torch_scatter import scatter_add
from network.EnsGNN import create_gcn, create_sage, create_gat
import torch.nn.functional as F
from utils.MeanAggregation import MeanAggregation
import warnings
from .BaseModel import BaseModel

warnings.filterwarnings("ignore")


class GraphENS(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)
        self.aggregator = MeanAggregation()
        self.prev_out = None
        self.saliency = None
        self.neighbor_dist_list = self.get_ins_neighbor_dist(data.y.size(0), data.edge_index, self.data.train_mask,
                                                             device)

    def backward_hook(self, module, grad_input, grad_output):
        """Hook 函数，保存梯度作为 saliency"""
        self.saliency = grad_input[0].data

    def init_model(self):
        if self.args.network == 'GCN':
            model = create_gcn(nfeat=self.num_features, nhid=self.params['hidden'],
                               nclass=self.num_cls, dropout=self.params['dropout'], nlayer=self.args.n_layers)
        elif self.args.network == 'GAT':
            model = create_gat(nfeat=self.num_features, nhid=self.params['hidden'],
                               nclass=self.num_cls, dropout=self.params['dropout'], nlayer=self.args.n_layers)
        elif self.args.network == "SAGE":
            model = create_sage(nfeat=self.num_features, nhid=self.params['hidden'],
                                nclass=self.num_cls, dropout=self.params['dropout'], nlayer=self.args.n_layers)
        else:
            raise NotImplementedError("GNN network {} not Implemented!".format(self.args.network))

        # 检查参数梯度
        for name, param in model.named_parameters():
            if not param.requires_grad:
                print("警告：参数 {} 未启用梯度！请检查模型{}定义".format(name, self.args.network))

        # 注册 hook
        if hasattr(model, 'conv1') and hasattr(model.conv1, 'temp_weight'):
            model.conv1.temp_weight.register_backward_hook(self.backward_hook)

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

    def train_epoch(self, epoch):
        x = self.data.x
        edge_index = self.data.edge_index

        self.model.train()
        self.optimizer.zero_grad()

        self.saliency = None

        # 注册 hook（如果还没注册）
        if hasattr(self.model, 'conv1') and hasattr(self.model.conv1, 'temp_weight'):
            # 先移除已有的 hook 避免重复
            if hasattr(self.model.conv1.temp_weight, '_backward_hooks'):
                self.model.conv1.temp_weight._backward_hooks.clear()
            self.model.conv1.temp_weight.register_backward_hook(self.backward_hook)

        # Sampling source and destination nodes
        sampling_src_idx, sampling_dst_idx = self.sampling_idx_individual_dst(
            self.class_num_list, self.idx_info, self.device
        )
        beta = torch.distributions.beta.Beta(2, 2)
        lam = beta.sample((len(sampling_src_idx),)).unsqueeze(1)

        # 使用实例变量 saliency
        ori_saliency = self.saliency[:x.shape[0]] if (self.saliency is not None) else None

        # Augment nodes
        if epoch > self.params['warmup']:
            with torch.no_grad():
                prev_out = self.aggregator(self.prev_out, edge_index)
                prev_out = F.softmax(prev_out / self.params['pred_temp'], dim=1).detach().clone()

            new_edge_index, dist_kl = self.neighbor_sampling(
                x.size(0), edge_index, sampling_src_idx, sampling_dst_idx,
                self.neighbor_dist_list, prev_out
            )
            new_x = self.saliency_mixup(x, sampling_src_idx, sampling_dst_idx, lam, ori_saliency, dist_kl=dist_kl,
                                        keep_prob=self.params['keep_prob'])
        else:
            new_edge_index = self.duplicate_neighbor(x.size(0), edge_index, sampling_src_idx)
            dist_kl, ori_saliency = None, None
            new_x = self.saliency_mixup(x, sampling_src_idx, sampling_dst_idx, lam, ori_saliency, dist_kl=dist_kl)

        new_x.requires_grad = True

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
    def get_ins_neighbor_dist(self, num_nodes, edge_index, train_mask, device):
        """Compute adjacent node distribution."""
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

    @torch.no_grad()
    def sampling_idx_individual_dst(self, class_num_list, idx_info, device):
        """Samples source and target nodes"""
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
    def neighbor_sampling(self, total_node, edge_index, sampling_src_idx, sampling_dst_idx,
                          neighbor_dist_list, prev_out, train_node_mask=None):
        """Neighbor Sampling"""
        device = edge_index.device
        n_candidate = 1
        sampling_src_idx = sampling_src_idx.clone().to(device)

        # Find the nearest nodes and mix target pool
        if prev_out is not None:
            sampling_dst_idx = sampling_dst_idx.clone().to(device)
            dist_kl = self.get_dist_kl(prev_out, sampling_src_idx, sampling_dst_idx)
            ratio = F.softmax(torch.cat([dist_kl.new_zeros(dist_kl.size(0), 1), -dist_kl], dim=1), dim=1)
            mixed_neighbor_dist = ratio[:, :1] * neighbor_dist_list[sampling_src_idx]
            for i in range(n_candidate):
                mixed_neighbor_dist += ratio[:, i + 1:i + 2] * neighbor_dist_list[
                    sampling_dst_idx.unsqueeze(dim=1)[:, i]]
        else:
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
        aug_degree = torch.multinomial(prob, 1).to(device).squeeze(dim=1)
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

        return new_edge_index, dist_kl

    def get_dist_kl(self, prev_out, sampling_src_idx, sampling_dst_idx):
        """Compute KL divergence"""
        device = prev_out.device
        dist_kl = F.kl_div(torch.log(prev_out[sampling_dst_idx.to(device)]),
                           prev_out[sampling_src_idx.to(device)],
                           reduction='none').sum(dim=1, keepdim=True)
        dist_kl[dist_kl < 0] = 0
        return dist_kl

    def saliency_mixup(self, x, sampling_src_idx, sampling_dst_idx, lam, saliency=None, dist_kl=None, keep_prob=0.3):
        """Saliency-based node mixing"""
        # Mixup
        new_src = x[sampling_src_idx.to(x.device), :].clone()
        new_dst = x[sampling_dst_idx.to(x.device), :].clone()
        lam = lam.to(x.device)

        # Saliency Mixup
        if saliency is not None:
            node_dim = saliency.shape[1]
            saliency_dst = saliency[sampling_dst_idx].abs()
            saliency_dst += 1e-10
            saliency_dst /= torch.sum(saliency_dst, dim=1).unsqueeze(1)

            K = int(node_dim * keep_prob)
            mask_idx = torch.multinomial(saliency_dst, K)
            lam = lam.expand(-1, node_dim).clone()
            if dist_kl is not None:  # Adaptive
                kl_mask = (torch.sigmoid(dist_kl / 3.) * K).squeeze().long()
                idx_matrix = (torch.arange(K).unsqueeze(dim=0).to(kl_mask.device) >= kl_mask.unsqueeze(dim=1))
                zero_repeat_idx = mask_idx[:, 0:1].repeat(1, mask_idx.size(1))
                mask_idx[idx_matrix] = zero_repeat_idx[idx_matrix]

            lam[torch.arange(lam.shape[0]).unsqueeze(1), mask_idx] = 1.

        mixed_node = lam * new_src + (1 - lam) * new_dst
        new_x = torch.cat([x, mixed_node], dim=0)
        return new_x

    # @torch.no_grad()
    # def duplicate_neighbor(self, total_node, edge_index, sampling_src_idx):
    #     """Duplicate edges of source nodes for sampled nodes."""
    #     device = edge_index.device
    #
    #     # Assign node index for augmented nodes
    #     row, col = edge_index[0], edge_index[1]
    #     row, sort_idx = torch.sort(row)
    #     col = col[sort_idx]
    #     degree = scatter_add(torch.ones_like(col), col)
    #     new_row = (torch.arange(len(sampling_src_idx)).to(device) + total_node).repeat_interleave(
    #         degree[sampling_src_idx])
    #     temp = scatter_add(torch.ones_like(sampling_src_idx), sampling_src_idx).to(device)
    #
    #     # Duplicate the edges of source nodes
    #     node_mask = torch.zeros(total_node, dtype=torch.bool, device=device)
    #     unique_src = torch.unique(sampling_src_idx)
    #     node_mask[unique_src] = True
    #     row_mask = node_mask[row]
    #     edge_mask = col[row_mask]
    #     b_idx = torch.arange(len(unique_src)).to(device).repeat_interleave(degree[unique_src])
    #     edge_dense, _ = to_dense_batch(edge_mask, b_idx, fill_value=-1)
    #     if len(temp[temp != 0]) != edge_dense.shape[0]:
    #         cut_num = len(temp[temp != 0]) - edge_dense.shape[0]
    #         cut_temp = temp[temp != 0][:-cut_num]
    #     else:
    #         cut_temp = temp[temp != 0]
    #     edge_dense = edge_dense.repeat_interleave(cut_temp, dim=0)
    #     new_col = edge_dense[edge_dense != -1]
    #     inv_edge_index = torch.stack([new_col, new_row], dim=0)
    #     new_edge_index = torch.cat([edge_index, inv_edge_index], dim=1)
    #
    #     return new_edge_index
    @torch.no_grad()
    def duplicate_neighbor(self, total_node, edge_index, sampling_src_idx):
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
