import copy
import torch
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from network.StandardGNN import init_gnn_network
from torch_scatter import scatter_add
import warnings
from utils.DataUtils import get_step_sampling, get_idx_info
from utils.LossFunctions import CrossEntropy

warnings.filterwarnings("ignore")


class BaseModel():
    def __init__(self, args, params, dataset, data, device):
        self.data = data.to(device)
        self.dataset = dataset
        self.args = args
        self.params = params
        self.num_features = data.x.shape[1]
        self.num_nodes = data.x.shape[0]
        self.num_cls = data.y.max().item() + 1
        self.num_edges = data.edge_index.shape[1]
        self.device = device
        self.init_data_imb()
        self.criterion = CrossEntropy()
        # 初始化模型和损失函数
        self.model, self.optimizer, self.scheduler = self.init_model()
        self.criterion = self.criterion.to(self.device)

        if self.params['show_progress']:
            # 计算每个类别的样本数
            train_labels = data.y[data.train_mask]
            class_counts = torch.bincount(train_labels)
            # 获取非零的类别计数
            valid_mask = class_counts > 0
            valid_counts = class_counts[valid_mask]

            if valid_counts.numel() > 1:
                max_count = valid_counts.max().item()
                min_count = valid_counts.min().item()
                imbalance_ratio = max_count / min_count
                print(f"不平衡率: {imbalance_ratio:.4f}")
                print(f"类别分布: {class_counts.tolist()}")
            else:
                print("警告: 训练集中只有一个类别")
                print(f"类别分布: {class_counts.tolist()}")

    def init_model(self):
        if self.args.network in ['GCN', 'SAGE', 'GAT']:
            model = init_gnn_network(
                model=self.args.network,
                nfeat=self.num_features,
                hidden=self.params['hidden'],
                nclass=self.num_cls,
                dropout=self.params['dropout'],
                nlayer=self.args.n_layers
            )

        else:
            raise NotImplementedError("GNN network {} not Implemented!".format(self.args.network))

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

    # 阶梯式采样
    def _step_sampling(self):
        class_num_list = torch.bincount(self.data.y[self.data.train_mask]).tolist()
        idx_info = get_idx_info(self.data.y, self.num_cls, self.data.train_mask)

        # for artificial imbalanced setting: only the last imb_class_num classes are imbalanced
        imb_class_num = self.num_cls // 2
        new_class_num_list = []
        max_num = np.max(class_num_list[:self.num_cls - imb_class_num])
        for i in range(self.num_cls):
            if self.args.imb_ratio > 1 and i > self.num_cls - 1 - imb_class_num:  # only imbalance the last classes
                new_class_num_list.append(min(int(max_num * (1. / self.args.imb_ratio)), class_num_list[i]))
            else:
                new_class_num_list.append(class_num_list[i])
        self.class_num_list = new_class_num_list

        if self.args.imb_ratio > 1:
            # 保存原始的训练掩码
            original_train_mask = self.data.train_mask.clone()
            self.data.train_mask, self.idx_info = get_step_sampling(len(self.data.x), class_num_list, self.num_cls,
                                                                    new_class_num_list, idx_info, self.device)
            # 计算被删除的训练节点（原始训练集中但不在新训练集中的节点）
            removed_train_nodes = original_train_mask & (~self.data.train_mask)
            # 初始化节点掩码
            self.train_node_mask = torch.ones(len(self.data.x), dtype=torch.bool, device=self.data.x.device)
            # 将删除的训练节点标记为 False
            if removed_train_nodes.sum() > 0:
                self.train_node_mask[removed_train_nodes] = False
            # 计算边掩码（只保留两个端点都在 train_node_mask 中的边）
            row, col = self.data.edge_index[0], self.data.edge_index[1]
            row_mask = self.train_node_mask[row]
            col_mask = self.train_node_mask[col]
            self.train_edge_mask = row_mask & col_mask
            self.data.edge_index = self.data.edge_index[:, self.train_edge_mask]

        self.data.unlabel_mask = ~self.data.train_mask

    # 长尾采样
    def _longtailed_sampling(self):
        # Sort from major to minor
        n_data = torch.bincount(self.data.y[self.data.train_mask]).tolist()
        n_data = torch.tensor(n_data)
        sorted_n_data, indices = torch.sort(n_data, descending=True)
        inv_indices = np.zeros(self.num_cls, dtype=np.int64)
        for i in range(self.num_cls):
            inv_indices[indices[i].item()] = i

        # 确保每个类别至少保留1个样本
        min_samples = 1
        max_samples = sorted_n_data[0].item()

        # 如果最频繁类的样本数少于类别数，直接保留所有样本
        if max_samples < self.num_cls:
            return

        # 计算目标样本数
        class_num_list = []
        # 使用指数衰减，但确保最后几个类别至少有 min_samples 个样本
        for i in range(self.num_cls):
            # 计算目标比例
            ratio = np.power(1 / self.args.imb_ratio, i / (self.num_cls - 1))
            target = max(min_samples, max_samples * ratio)
            # 确保不超过原始样本数
            target = min(target, sorted_n_data[i].item())
            # 确保至少为1
            target = max(1, int(np.round(target)))
            class_num_list.append(target)

        # 确保严格递减
        for i in range(1, len(class_num_list)):
            class_num_list[i] = min(class_num_list[i], class_num_list[i - 1])

        # 根据 imb_ratio 调整迭代次数
        n_round = []
        for i in range(self.num_cls):
            if i < 1:
                n_round.append(1)
            else:
                # 如果要移除的样本比例较大，增加迭代次数
                remove_ratio = (sorted_n_data[i].item() - class_num_list[i]) / max(1, sorted_n_data[i].item())
                n_round.append(max(1, int(10 * remove_ratio + 1)))

        class_num_list = np.array(class_num_list)[inv_indices]
        n_round = np.array(n_round)[inv_indices]

        # Compute the number of nodes which would be removed for each class
        remove_class_num_list = [n_data[i].item() - class_num_list[i] for i in range(self.num_cls)]
        remove_idx_list = [[] for _ in range(self.num_cls)]
        cls_idx_list = []
        index_list = torch.arange(len(self.data.train_mask)).to(self.device)
        original_mask = self.data.train_mask.clone()
        for i in range(self.num_cls):
            cls_idx_list.append(index_list[(self.data.y == i) & original_mask])

        for i in indices.numpy():
            for r in range(1, n_round[i] + 1):
                # Find removed nodes
                node_mask = self.data.y.new_ones(self.data.y.size(), dtype=torch.bool)
                node_mask[sum(remove_idx_list, [])] = False

                # Remove connection with removed nodes
                row, col = self.data.edge_index[0], self.data.edge_index[1]
                row_mask = node_mask[row]
                col_mask = node_mask[col]
                edge_mask = row_mask & col_mask

                # Compute degree
                degree = scatter_add(torch.ones_like(col[edge_mask]), col[edge_mask], dim_size=self.data.y.size(0)).to(
                    row.device)
                degree = degree[cls_idx_list[i]]

                # Remove nodes with low degree first (number increases as round increases)
                # Accumulation does not be problem since
                _, remove_idx = torch.topk(degree, (r * remove_class_num_list[i]) // n_round[i], largest=False)
                remove_idx = cls_idx_list[i][remove_idx]
                remove_idx_list[i] = list(remove_idx.cpu().numpy())

        # Find removed nodes
        node_mask = self.data.y.new_ones(self.data.y.size(), dtype=torch.bool)
        node_mask[sum(remove_idx_list, [])] = False

        # Remove connection with removed nodes
        row, col = self.data.edge_index[0], self.data.edge_index[1]
        row_mask = node_mask[row]
        col_mask = node_mask[col]
        edge_mask = row_mask & col_mask

        train_mask = node_mask & self.data.train_mask
        idx_info = []
        for i in range(self.num_cls):
            cls_indices = index_list[(self.data.y == i) & train_mask]
            idx_info.append(cls_indices)

        self.class_num_list = list(class_num_list)
        self.data.train_mask, self.idx_info = train_mask, idx_info

        self.train_edge_mask = edge_mask
        self.data.edge_index = self.data.edge_index[:, edge_mask]
        self.train_node_mask = node_mask
        self.data.unlabel_mask = ~self.data.train_mask

    def stat_head_tail(self):
        """实验A：头部类 vs 尾部类的平均度 + 邻域同质性"""
        y, edge_index = self.data.y, self.data.edge_index
        N = y.size(0)
        train_mask = self.data.train_mask.clone()  # 采样前调用，保证是原始掩码

        # 1) 头尾类：按训练样本数降序，前一半=Head，后一半=Tail
        counts = torch.bincount(y[train_mask], minlength=self.num_cls).float()
        order = torch.argsort(counts, descending=True)
        split = self.num_cls // 2
        head_cls, tail_cls = order[:split], order[split:]

        # 2) 节点度（无向图双向存储时，按 col 累加即得真实度）
        degree = scatter_add(torch.ones_like(edge_index[1]),
                             edge_index[1], dim_size=N)

        # 3) 邻域同质性：同类边数 / 度数
        same = (y[edge_index[0]] == y[edge_index[1]]).float()
        same_cnt = scatter_add(same, edge_index[0], dim_size=N)
        homo = same_cnt / degree.clamp(min=1)

        def agg(cls_list):
            m = torch.zeros(N, dtype=torch.bool)
            for c in cls_list.tolist():
                m |= ((y == c) & train_mask)  # 口径：只统计训练集的头尾类节点
            return degree[m].mean().item(), homo[m].mean().item()

        h_deg, h_homo = agg(head_cls)
        t_deg, t_homo = agg(tail_cls)
        return {"head_avg_degree": h_deg, "head_homophily": h_homo,
                "tail_avg_degree": t_deg, "tail_homophily": t_homo}

    def init_data_imb(self):
        if self.params['show_progress']:
            print("正在初始化不平衡训练数据...")
        if self.params['sampling_type'] == "step":
            self._step_sampling()
        elif self.params['sampling_type'] == "long-tailed":
            self._longtailed_sampling()
        else:
            raise NotImplementedError(f"Unknown sampling type: {self.params['sampling_type']}")

    def train_epoch(self, epoch):
        x = self.data.x
        edge_index = self.data.edge_index
        self.model.train()
        self.optimizer.zero_grad()  # 先清除梯度
        logits = self.model(x, edge_index)  # 前向传播
        loss = self.criterion(logits[self.data.train_mask], self.data.y[self.data.train_mask])  # 逐样本损失
        loss.backward()
        self.optimizer.step()

    @torch.no_grad()
    def evaluate(self, mode="Eval"):
        x, y, edge_index = self.data.x, self.data.y, self.data.edge_index

        if mode == "Test":
            mask = self.data.test_mask
            self.model.load_state_dict(self.best_model_state)
        else:
            mask = self.data.val_mask

        self.model.eval()
        logits = self.model(x, edge_index)

        pred = logits[mask].max(1)[1]
        y_pred = pred.cpu().numpy()
        y_true = y[mask].cpu().numpy()
        acc = pred.eq(y[mask]).sum().item() / mask.sum().item()
        bacc = balanced_accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='macro')

        return acc, bacc, f1

    def train(self, r):
        best_val_bacc_f1 = 0
        best_val_acc = 0
        best_val_f1 = 0
        best_val_bacc = 0
        best_epoch = 0
        early_stop_count = 0

        for epoch in range(1, self.params["epochs"] + 1):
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

    def test(self):
        test_acc, test_bacc, test_f1 = self.evaluate(mode="Test")
        # 输出最终结果
        if self.params['show_progress']:
            print("Final Test Results:")
            print("Test Acc: {:.4f} | Test BAcc: {:.4f} | Test F1: {:.4f}".format(test_acc, test_bacc, test_f1))
        return test_acc, test_bacc, test_f1
