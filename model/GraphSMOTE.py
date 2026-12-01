import torch
import numpy as np
import random
from scipy.spatial.distance import pdist, squareform
from .BaseModel import BaseModel


class GraphSMOTE(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)

        # 执行 SMOTE 过采样
        new_edge_index, new_features, new_labels, new_train_mask, new_val_mask, new_test_mask = self.src_smote(
            edge_index=data.edge_index,
            features=data.x,
            labels=data.y,
            train_mask=data.train_mask,
            val_mask=data.val_mask,
            test_mask=data.test_mask,
            portion=params.get('portion', 1.0),
            im_class_num=self.num_cls // 2
        )

        # 更新数据
        self.data.edge_index = new_edge_index
        self.data.x = new_features
        self.data.y = new_labels
        self.data.train_mask = new_train_mask
        self.data.val_mask = new_val_mask
        self.data.test_mask = new_test_mask
        self.data.unlabel_mask = ~new_train_mask

        # 更新节点数等属性
        self.num_nodes = new_features.shape[0]
        self.num_features = new_features.shape[1]
        self.num_edges = new_edge_index.shape[1]

    def src_smote(self, edge_index, features, labels, train_mask, val_mask, test_mask, portion=1.0, im_class_num=3):
        device = self.device

        # 获取训练集索引
        idx_train = torch.where(train_mask)[0]
        if self.params['show_progress']:
            print(f"\n原始数据统计:")
            print(f"  节点数: {features.shape[0]}")
            print(f"  训练集节点数: {idx_train.shape[0]}")
            print(f"  类别数: {labels.max().item() + 1}")

        # 统计原始类别分布
        unique_labels = torch.unique(labels)
        class_counts = {}
        for label in unique_labels:
            count = (labels[idx_train] == label).sum().item()
            class_counts[label.item()] = count

        if self.params['show_progress']:
            print(f"  原始训练集类别分布: {class_counts}")

        c_largest = labels.max().item()
        chosen = None
        new_features_list = []

        # 计算平均样本数（用于 portion=0 的情况）
        avg_number = int(idx_train.shape[0] / (c_largest + 1))
        if self.params['show_progress']:
            print(f"\n开始 SMOTE 过采样:")
            print(f"  最大类别标签: {c_largest}")
            print(f"  目标平均样本数: {avg_number}")
            print(f"  过采样比例: {portion}")
            print(f"  需要处理的少数类数量: {im_class_num}")

        # 用于存储所有生成的节点及其对应的源节点
        all_generated_src = []
        all_generated_nodes = []

        # 遍历需要过采样的类别
        for i in range(im_class_num):
            target_class = c_largest - i
            new_chosen = idx_train[labels[idx_train] == target_class]

            if len(new_chosen) == 0:
                print(f"  类别 {target_class}: 没有训练样本，跳过")
                continue

            current_count = new_chosen.shape[0]

            # 计算需要生成的样本数
            if portion == 0:  # 平衡到平均数量
                c_portion = int(avg_number / current_count)
                portion_rest = (avg_number / current_count) - c_portion
                target_count = avg_number
            else:  # 按比例生成
                c_portion = int(portion)
                portion_rest = portion - c_portion
                target_count = int(current_count * (1 + portion))

            if self.params['show_progress']:
                print(f"  类别 {target_class}: 当前 {current_count} 个样本 -> 目标 {target_count} 个样本")

            # 存储当前类别生成的节点
            class_chosen = []
            class_features = []

            # 生成整数部分的样本
            for j in range(c_portion):
                num = int(new_chosen.shape[0])
                class_chosen_temp = new_chosen[:num]

                # 获取特征并计算距离
                chosen_embed = features[class_chosen_temp, :]
                chosen_embed_cpu = chosen_embed.cpu().detach().numpy()
                distance = squareform(pdist(chosen_embed_cpu))
                np.fill_diagonal(distance, distance.max() + 100)

                # 找到最近邻
                idx_neighbor = distance.argmin(axis=-1)
                interp_place = random.random()

                # 生成新样本
                chosen_embed_tensor = chosen_embed
                neighbor_embed = chosen_embed_tensor[idx_neighbor]
                embed = chosen_embed_tensor + (neighbor_embed - chosen_embed_tensor) * interp_place

                class_chosen.append(class_chosen_temp)
                class_features.append(embed)

            # 生成小数部分的样本
            num = int(new_chosen.shape[0] * portion_rest)
            if num > 0:
                class_chosen_part = new_chosen[:num]

                chosen_embed = features[class_chosen_part, :]
                chosen_embed_cpu = chosen_embed.cpu().detach().numpy()
                distance = squareform(pdist(chosen_embed_cpu))
                np.fill_diagonal(distance, distance.max() + 100)

                idx_neighbor = distance.argmin(axis=-1)
                interp_place = random.random()

                chosen_embed_tensor = chosen_embed
                neighbor_embed = chosen_embed_tensor[idx_neighbor]
                embed = chosen_embed_tensor + (neighbor_embed - chosen_embed_tensor) * interp_place

                class_chosen.append(class_chosen_part)
                class_features.append(embed)

            # 合并当前类别的生成结果
            if class_chosen:
                class_chosen_tensor = torch.cat(class_chosen, dim=0)
                class_features_tensor = torch.cat(class_features, dim=0)

                if chosen is None:
                    chosen = class_chosen_tensor
                    new_features_list.append(class_features_tensor)
                else:
                    chosen = torch.cat([chosen, class_chosen_tensor], dim=0)
                    new_features_list.append(class_features_tensor)

        # 如果没有生成新样本，返回原始数据
        if chosen is None or len(new_features_list) == 0:
            if self.params['show_progress']:
                print("\n没有生成新样本，返回原始数据")
            return edge_index, features, labels, train_mask, val_mask, test_mask

        # 合并所有新生成的特征
        new_features_tensor = torch.cat(new_features_list, dim=0)
        add_num = chosen.shape[0]

        if self.params['show_progress']:
            print(f"\n生成统计:")
            print(f"  生成新样本数: {add_num}")

        # 确保 chosen 在正确的设备上
        chosen = chosen.to(device)

        # ============ 关键修改：使用稀疏矩阵操作 ============
        # 1. 合并特征和标签
        features_append = new_features_tensor.to(device)
        labels_append = labels[chosen]
        new_features = torch.cat([features, features_append], dim=0)
        new_labels = torch.cat([labels, labels_append], dim=0)

        # 2. 构建新的边索引（稀疏方式）
        num_original = features.shape[0]

        # 2.1 原始边保持不变
        new_edge_index = edge_index.clone()

        # 2.2 为新节点创建边：复制 chosen 节点的邻居关系
        # 获取 chosen 节点的所有出边
        row, col = edge_index
        all_new_rows = []
        all_new_cols = []

        # 对每个生成的节点，复制其源节点的边
        for i, src in enumerate(chosen):
            # 获取源节点的所有出边（从源节点到邻居）
            src_mask = (row == src)
            neighbors = col[src_mask]

            if len(neighbors) > 0:
                # 新节点的ID
                new_node_id = num_original + i
                # 创建从新节点到相同邻居的边
                all_new_rows.append(torch.full_like(neighbors, new_node_id))
                all_new_cols.append(neighbors)

        # 如果生成了新的边
        if all_new_rows:
            new_row = torch.cat(all_new_rows)
            new_col = torch.cat(all_new_cols)
            new_edges = torch.stack([new_row, new_col], dim=0)
            new_edge_index = torch.cat([new_edge_index, new_edges], dim=1)

            # 添加对称边（从邻居到新节点）
            inv_edges = torch.stack([new_col, new_row], dim=0)
            new_edge_index = torch.cat([new_edge_index, inv_edges], dim=1)

        # 3. 创建新的掩码
        new_size = new_features.shape[0]
        new_train_mask = torch.zeros(new_size, dtype=torch.bool, device=device)
        new_val_mask = torch.zeros(new_size, dtype=torch.bool, device=device)
        new_test_mask = torch.zeros(new_size, dtype=torch.bool, device=device)

        # 原始节点保持原来的掩码
        new_train_mask[:num_original] = train_mask
        new_val_mask[:num_original] = val_mask
        new_test_mask[:num_original] = test_mask

        # 新节点只加入训练集
        new_train_mask[num_original:] = True

        # 打印过采样后的类别分布
        if self.params['show_progress']:
            print(f"\n过采样后统计:")
        new_idx_train = torch.where(new_train_mask)[0]
        new_class_counts = {}
        for label in unique_labels:
            count = (new_labels[new_idx_train] == label).sum().item()
            new_class_counts[label.item()] = count

        if self.params['show_progress']:
            print(f"  新训练集类别分布: {new_class_counts}")
            print(f"  总节点数: {new_size}")
            print(f"  总边数: {new_edge_index.shape[1]}")

        return new_edge_index, new_features, new_labels, new_train_mask, new_val_mask, new_test_mask
    # def src_smote(self, edge_index, features, labels, train_mask, val_mask, test_mask, portion=1.0, im_class_num=3):
    #     device = self.device
    #
    #     # 获取训练集索引
    #     idx_train = torch.where(train_mask)[0]
    #     if self.params['show_progress']:
    #         print(f"\n原始数据统计:")
    #         print(f"  节点数: {features.shape[0]}")
    #         print(f"  训练集节点数: {idx_train.shape[0]}")
    #         print(f"  类别数: {labels.max().item() + 1}")
    #
    #     # 统计原始类别分布
    #     unique_labels = torch.unique(labels)
    #     class_counts = {}
    #     for label in unique_labels:
    #         count = (labels[idx_train] == label).sum().item()
    #         class_counts[label.item()] = count
    #
    #     if self.params['show_progress']:
    #         print(f"  原始训练集类别分布: {class_counts}")
    #
    #     # 构建密集邻接矩阵
    #     num_nodes = features.shape[0]
    #     adj_dense = torch.zeros(num_nodes, num_nodes, device=device)
    #     adj_dense[edge_index[0], edge_index[1]] = 1
    #
    #     c_largest = labels.max().item()
    #     chosen = None
    #     new_features_list = []
    #
    #     # 计算平均样本数（用于 portion=0 的情况）
    #     avg_number = int(idx_train.shape[0] / (c_largest + 1))
    #     if self.params['show_progress']:
    #         print(f"\n开始 SMOTE 过采样:")
    #         print(f"  最大类别标签: {c_largest}")
    #         print(f"  目标平均样本数: {avg_number}")
    #         print(f"  过采样比例: {portion}")
    #         print(f"  需要处理的少数类数量: {im_class_num}")
    #
    #     # 遍历需要过采样的类别（最大的 im_class_num 个类别被认为是少数类）
    #     for i in range(im_class_num):
    #         target_class = c_largest - i
    #         # 获取当前类别的训练集索引
    #         new_chosen = idx_train[labels[idx_train] == target_class]
    #
    #         if len(new_chosen) == 0:
    #             print(f"  类别 {target_class}: 没有训练样本，跳过")
    #             continue
    #
    #         current_count = new_chosen.shape[0]
    #
    #         # 计算需要生成的样本数
    #         if portion == 0:  # 平衡到平均数量
    #             c_portion = int(avg_number / current_count)
    #             portion_rest = (avg_number / current_count) - c_portion
    #             target_count = avg_number
    #         else:  # 按比例生成
    #             c_portion = int(portion)
    #             portion_rest = portion - c_portion
    #             target_count = int(current_count * (1 + portion))
    #
    #         if self.params['show_progress']:
    #             print(f"  类别 {target_class}: 当前 {current_count} 个样本 -> 目标 {target_count} 个样本")
    #
    #         # 生成整数部分的样本
    #         for j in range(c_portion):
    #             num = int(new_chosen.shape[0])
    #             new_chosen = new_chosen[:num]
    #
    #             # 获取特征并计算距离
    #             chosen_embed = features[new_chosen, :]
    #             chosen_embed_cpu = chosen_embed.cpu().detach().numpy()
    #             distance = squareform(pdist(chosen_embed_cpu))
    #             np.fill_diagonal(distance, distance.max() + 100)
    #
    #             # 找到最近邻
    #             idx_neighbor = distance.argmin(axis=-1)
    #             interp_place = random.random()
    #
    #             # 生成新样本
    #             chosen_embed_tensor = chosen_embed
    #             neighbor_embed = chosen_embed_tensor[idx_neighbor]
    #             embed = chosen_embed_tensor + (neighbor_embed - chosen_embed_tensor) * interp_place
    #
    #             if chosen is None:
    #                 chosen = new_chosen
    #                 new_features_list.append(embed)
    #             else:
    #                 chosen = torch.cat([chosen, new_chosen], dim=0)
    #                 new_features_list.append(embed)
    #
    #         # 生成小数部分的样本
    #         num = int(new_chosen.shape[0] * portion_rest)
    #         if num > 0:
    #             new_chosen_part = new_chosen[:num]
    #
    #             chosen_embed = features[new_chosen_part, :]
    #             chosen_embed_cpu = chosen_embed.cpu().detach().numpy()
    #             distance = squareform(pdist(chosen_embed_cpu))
    #             np.fill_diagonal(distance, distance.max() + 100)
    #
    #             idx_neighbor = distance.argmin(axis=-1)
    #             interp_place = random.random()
    #
    #             chosen_embed_tensor = chosen_embed
    #             neighbor_embed = chosen_embed_tensor[idx_neighbor]
    #             embed = chosen_embed_tensor + (neighbor_embed - chosen_embed_tensor) * interp_place
    #
    #             if chosen is None:
    #                 chosen = new_chosen_part
    #                 new_features_list.append(embed)
    #             else:
    #                 chosen = torch.cat([chosen, new_chosen_part], dim=0)
    #                 new_features_list.append(embed)
    #
    #     # 如果没有生成新样本，返回原始数据
    #     if chosen is None or len(new_features_list) == 0:
    #         if self.params['show_progress']:
    #             print("\n没有生成新样本，返回原始数据")
    #         return edge_index, features, labels, train_mask, val_mask, test_mask
    #
    #     # 合并所有新生成的特征
    #     new_features_tensor = torch.cat(new_features_list, dim=0)
    #     add_num = chosen.shape[0]
    #
    #     if self.params['show_progress']:
    #         print(f"\n生成统计:")
    #         print(f"  生成新样本数: {add_num}")
    #
    #     # 确保 chosen 在正确的设备上
    #     chosen = chosen.to(device)
    #
    #     # 构建新的邻接矩阵
    #     new_size = adj_dense.shape[0] + add_num
    #     new_adj_dense = torch.zeros(new_size, new_size, device=device)
    #
    #     # 复制原始邻接矩阵
    #     new_adj_dense[:adj_dense.shape[0], :adj_dense.shape[0]] = adj_dense
    #
    #     # 新节点与原始节点的连接（复制所选节点的连接关系）
    #     new_adj_dense[adj_dense.shape[0]:, :adj_dense.shape[0]] = adj_dense[chosen, :]
    #     new_adj_dense[:adj_dense.shape[0], adj_dense.shape[0]:] = adj_dense[:, chosen]
    #     new_adj_dense[adj_dense.shape[0]:, adj_dense.shape[0]:] = adj_dense[chosen, :][:, chosen]
    #
    #     # 转换回 edge_index 格式
    #     new_edge_index = new_adj_dense.to_sparse().indices()
    #
    #     # 合并特征和标签
    #     features_append = new_features_tensor.to(device)
    #     labels_append = labels[chosen]
    #
    #     new_features = torch.cat([features, features_append], dim=0)
    #     new_labels = torch.cat([labels, labels_append], dim=0)
    #
    #     # 创建新的掩码（新节点只加入训练集）
    #     new_train_mask = torch.zeros(new_size, dtype=torch.bool, device=device)
    #     new_val_mask = torch.zeros(new_size, dtype=torch.bool, device=device)
    #     new_test_mask = torch.zeros(new_size, dtype=torch.bool, device=device)
    #
    #     # 原始节点保持原来的掩码
    #     new_train_mask[:adj_dense.shape[0]] = train_mask
    #     new_val_mask[:adj_dense.shape[0]] = val_mask
    #     new_test_mask[:adj_dense.shape[0]] = test_mask
    #
    #     # 新节点只加入训练集
    #     new_train_mask[adj_dense.shape[0]:] = True
    #
    #     # 打印过采样后的类别分布
    #     if self.params['show_progress']:
    #         print(f"\n过采样后统计:")
    #     new_idx_train = torch.where(new_train_mask)[0]
    #     new_class_counts = {}
    #     for label in unique_labels:
    #         count = (new_labels[new_idx_train] == label).sum().item()
    #         new_class_counts[label.item()] = count
    #
    #     if self.params['show_progress']:
    #         print(f"  新训练集类别分布: {new_class_counts}")
    #         print(f"  总节点数: {new_size}")
    #         print(f"  总边数: {new_edge_index.shape[1]}")
    #
    #     return new_edge_index, new_features, new_labels, new_train_mask, new_val_mask, new_test_mask
