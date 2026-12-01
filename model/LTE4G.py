import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from .BaseModel import BaseModel


def _metrics(logits, target, offset=0):
    """在已经裁剪好的节点集合上计算 Acc / BAcc / Macro-F1（均为 0~1 小数）。"""
    if target.numel() == 0:
        return 0.0, 0.0, 0.0
    pred = logits.argmax(dim=1)
    tgt = target - offset
    acc = pred.eq(tgt).float().mean().item()
    y_true = tgt.detach().cpu().numpy()
    y_pred = pred.detach().cpu().numpy()
    bacc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    return float(acc), float(bacc), float(f1)


def _make_conv(network, in_ch, out_ch):
    if network == 'GCN':
        return GCNConv(in_ch, out_ch)
    if network == 'SAGE':
        return SAGEConv(in_ch, out_ch)
    if network == 'GAT':
        return GATConv(in_ch, out_ch, heads=1, concat=False)
    raise NotImplementedError("GNN network {} not Implemented!".format(network))


class LTEEncoder(nn.Module):
    """一层 GNN 编码器：conv -> ReLU -> dropout，输出 hidden 维节点表示。"""

    def __init__(self, network, nfeat, nhid, dropout):
        super().__init__()
        self.conv = _make_conv(network, nfeat, nhid)
        self.dropout = float(dropout)

    def forward(self, x, edge_index):
        x = F.relu(self.conv(x, edge_index))
        return F.dropout(x, p=self.dropout, training=self.training)


class LTEClassifier(nn.Module):
    """一层 GNN + 线性头；``use_conv=False`` 时退化为纯 MLP（大图省时间）。"""

    def __init__(self, network, nhid, nclass, dropout, use_conv=True):
        super().__init__()
        self.use_conv = bool(use_conv)
        self.conv = _make_conv(network, nhid, nhid) if self.use_conv else None
        self.mlp = nn.Linear(nhid, nclass)
        self.dropout = float(dropout)
        nn.init.normal_(self.mlp.weight, std=0.05)
        if self.mlp.bias is not None:
            nn.init.zeros_(self.mlp.bias)

    def forward(self, x, edge_index):
        if self.use_conv:
            x = F.relu(self.conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.mlp(x)


class LTEDecoder(nn.Module):
    """GraphSMOTE 式边重建头（输出 N x N，仅 ``rec: True`` 且小图时启用）。"""

    def __init__(self, nhid):
        super().__init__()
        self.de_weight = nn.Parameter(torch.empty(nhid, nhid))
        stdv = 1.0 / math.sqrt(nhid)
        nn.init.uniform_(self.de_weight, -stdv, stdv)

    def forward(self, h):
        combine = F.linear(h, self.de_weight)
        return torch.sigmoid(combine @ combine.t())


class LTE4GNet(nn.Module):
    """容器：encoder / classifier_og / 四个教师 / 两个学生 / 可选 decoder。"""

    def __init__(self, args, params, nfeat, nclass, sep_point):
        super().__init__()
        hidden = int(params['hidden'])
        dropout = float(params['dropout'])
        use_conv_cls = str(params.get('cls_og', 'GNN')).upper() != 'MLP'
        expert_conv = bool(params.get('expert_use_conv', True))

        n_head_cls = int(sep_point)
        n_tail_cls = int(nclass - sep_point)

        self.encoder = LTEEncoder(args.network, nfeat, hidden, dropout)
        self.classifier_og = LTEClassifier(args.network, hidden, nclass, dropout, use_conv=use_conv_cls)

        self.teachers = nn.ModuleDict({
            'HH': LTEClassifier(args.network, hidden, n_head_cls, dropout, expert_conv),
            'HT': LTEClassifier(args.network, hidden, n_head_cls, dropout, expert_conv),
            'TH': LTEClassifier(args.network, hidden, n_tail_cls, dropout, expert_conv),
            'TT': LTEClassifier(args.network, hidden, n_tail_cls, dropout, expert_conv),
        })
        self.students = nn.ModuleDict({
            'H': LTEClassifier(args.network, hidden, n_head_cls, dropout, expert_conv),
            'T': LTEClassifier(args.network, hidden, n_tail_cls, dropout, expert_conv),
        })
        self.decoder = LTEDecoder(hidden) if bool(params.get('rec', False)) else None

    def forward(self, x, edge_index, return_emb=False):
        h = self.encoder(x, edge_index)
        logits = self.classifier_og(h, edge_index)
        if return_emb:
            return logits, h
        return logits


class LTE4G(BaseModel):
    def __init__(self, args, params, dataset, data, device):
        self.sep_point = None
        super().__init__(args, params, dataset, data, device)
        # 推理缓存
        self.prototypes = None
        self.final_pred = None
        self.test_routing = None
        self.trained_experts = {sep: False for sep in ('HH', 'HT', 'TH', 'TT')}
        self.trained_students = {'H': False, 'T': False}

    def init_data_imb(self):
        """先按训练集频次重排标签（LTE4G 的 head/tail 需要连续标签），再走 DAME 的采样。"""
        self._relabel_by_train_frequency()
        super().init_data_imb()
        self._build_degree_splits()

    def init_model(self):
        if self.sep_point is None:
            raise RuntimeError("sep_point 未初始化：请确认 init_data_imb() 先于 init_model() 执行。")
        model = LTE4GNet(
            self.args, self.params,
            nfeat=self.num_features,
            nclass=self.num_cls,
            sep_point=self.sep_point,
        )

        for name, param in model.named_parameters():
            if not param.requires_grad:
                print("警告：参数 {} 未启用梯度！请检查模型定义".format(name))

        # 这里的优化器/调度器只用于兼容 BaseModel 接口；LTE4G 各阶段自建优化器。
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(self.params['lr']),
            weight_decay=float(self.params.get('weight_decay', 5e-4)),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5,
            patience=int(self.params.get('early_stop_patience', 50)),
            verbose=False, threshold=1e-4, min_lr=1e-6,
        )
        return model.to(self.device), optimizer, scheduler

    @torch.no_grad()
    def _relabel_by_train_frequency(self):
        y, mask = self.data.y, self.data.train_mask
        counts = torch.bincount(y[mask], minlength=self.num_cls)
        order = torch.argsort(counts, descending=True, stable=True)
        perm = torch.empty(self.num_cls, dtype=torch.long, device=y.device)
        perm[order] = torch.arange(self.num_cls, device=y.device)
        self.data.y = perm[y]
        self.label_perm = perm
        self._log("标签重排（训练样本数降序, 旧->新）: {}".format(perm.tolist()))

    def _degree_threshold(self, deg, train_mask):
        mode = self.params.get('sep_degree', 'auto')
        if isinstance(mode, str):
            d = deg[train_mask]
            if d.numel() == 0:
                return 0.0
            if mode.lower() == 'median':
                return float(d.median().item())
            return float(d.mean().item())
        return float(mode)

    @torch.no_grad()
    def _build_degree_splits(self):
        """按 (标签 head/tail) x (度数 head/tail) 把 train/val/test 各切成四组。"""
        y = self.data.y
        deg = torch.bincount(self.data.edge_index[1], minlength=self.num_nodes).float()
        self.degrees = deg

        train_counts = torch.bincount(y[self.data.train_mask], minlength=self.num_cls)
        self.class_num_mat = train_counts

        sep_ratio = float(self.params.get('sep_ratio', 0.7))
        sep_point = int(round(self.num_cls * sep_ratio))
        sep_point = max(1, min(self.num_cls - 1, sep_point))
        self.sep_point = sep_point
        self.args.sep_point = sep_point

        below = self._degree_threshold(deg, self.data.train_mask)
        above = below + 1.0
        self.above_head, self.below_tail = above, below

        def _split(mask):
            idx = mask.nonzero(as_tuple=False).view(-1)
            d = deg[idx]
            is_head_cls = y[idx] < sep_point
            gap_head = (d - above).abs()
            gap_tail = (d - below).abs()
            deg_is_head = gap_head < gap_tail
            tie = gap_head == gap_tail
            if bool(tie.any()):
                deg_is_head = deg_is_head | (tie & (torch.rand(idx.numel(), device=idx.device) < 0.5))
            return {
                'HH': idx[is_head_cls & deg_is_head],
                'HT': idx[is_head_cls & (~deg_is_head)],
                'TH': idx[(~is_head_cls) & deg_is_head],
                'TT': idx[(~is_head_cls) & (~deg_is_head)],
            }

        self.splits_train = _split(self.data.train_mask)
        self.splits_val = _split(self.data.val_mask)
        self.splits_test = _split(self.data.test_mask)

        self._log(
            "sep_point={}/{} (head 类占比 {:.2f}), 度数阈值 below={:.2f} above={:.2f}".format(
                sep_point, self.num_cls, sep_ratio, below, above)
        )
        self._log("训练集四组样本数: " + ", ".join(
            "{}={}".format(k, v.numel()) for k, v in self.splits_train.items()))

    def train(self, r):
        """完整五阶段流程：编码器预训练 -> 原型/路由 -> 四专家 -> 两学生 -> 推理。"""
        self.trained_experts = {sep: False for sep in ('HH', 'HT', 'TH', 'TT')}
        self.trained_students = {'H': False, 'T': False}

        self._log("=" * 70)
        self._log("[Stage 1/5] 编码器预训练")
        self._train_encoder()

        h = self._frozen_embedding()

        self._log("[Stage 2/5] 类原型与 head/tail 路由")
        self._build_prototypes(h)

        self._log("[Stage 3/5] 训练四个 degree/class 专家")
        self._train_experts(h)

        self._log("[Stage 4/5] 训练 H/T 学生（KD 课程）")
        self._train_students(h)

        self._log("[Stage 5/5] 融合推理")
        self._inference()
        acc, bacc, f1 = self.evaluate(mode="Test")
        self._log("Test Acc: {:.4f} | BAcc: {:.4f} | F1: {:.4f}".format(acc, bacc, f1))
        self._log("=" * 70)

    def _log(self, msg):
        if self.params.get('show_progress', False):
            print(msg)

    def _focal_ce(self, logits, target, class_weight=None):
        ce = F.cross_entropy(logits, target, weight=class_weight, reduction='none')
        pt = torch.exp(-ce.detach())
        loss = ((1.0 - pt) ** float(self.params.get('gamma', 1.0))) * ce
        if class_weight is None:
            loss = loss * float(self.params.get('alpha', 0.6))
        return loss.mean()

    def _class_weight(self):
        if not bool(self.params.get('class_weight', True)):
            return None
        cnt = torch.bincount(self.data.y[self.data.train_mask], minlength=self.num_cls).float()
        cnt = cnt.clamp(min=1.0)
        # 逆频率权重并按“样本加权后均值为 1”归一，保持损失量级与普通 CE 一致
        weight = (cnt.sum() / (self.num_cls * cnt))
        return weight.to(self.device)

    def _train_encoder(self):
        p = self.params
        model = self.model
        x, edge_index = self.data.x, self.data.edge_index
        y, tr, va = self.data.y, self.data.train_mask, self.data.val_mask

        if bool(p.get('pretrained_encoder', False)):
            print("警告：DAME 工程内没有 pretrained/ 目录，pretrained_encoder 被忽略。")

        weight = self._class_weight()
        learnable = list(model.encoder.parameters()) + list(model.classifier_og.parameters())
        if model.decoder is not None:
            learnable += list(model.decoder.parameters())
        optimizer = torch.optim.Adam(
            learnable,
            lr=float(p['lr']),
            weight_decay=float(p.get('weight_decay', 5e-4)),
        )

        ep, patience = int(p['ep']), int(p.get('ep_early', 100))
        best_state, best_score, best_epoch = None, -1.0, 0

        for epoch in range(1, ep + 1):
            model.train()
            optimizer.zero_grad()
            h = model.encoder(x, edge_index)
            logits = model.classifier_og(h, edge_index)
            loss = self._focal_ce(logits[tr], y[tr], weight)
            if model.decoder is not None:
                loss = loss + float(p.get('rw', 1e-6)) * self._recon_loss(model.decoder(h))
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                h_eval = model.encoder(x, edge_index)
                val_logits = model.classifier_og(h_eval, edge_index)
            if va.numel() > 0:
                _, val_bacc, val_f1 = _metrics(val_logits[va], y[va])
                score = 0.5 * (val_bacc + val_f1)
            else:
                score = -float(loss.item())

            if score > best_score + 1e-4:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())

            if self.params.get('show_progress', False) and (epoch == 1 or epoch % 50 == 0):
                print("  [Pretrain][Epoch {}] loss={:.4f} val_score={:.4f} best={}".format(
                    epoch, float(loss.item()), score, best_epoch))
            if epoch - best_epoch >= patience:
                self._log("  编码器早停于 epoch {}（best={}）".format(epoch, best_epoch))
                break

        if best_state is not None:
            model.load_state_dict(best_state)

    def _recon_loss(self, adj_rec):
        """GraphSMOTE 式重建损失，按行分块，避免额外 N x N 目标矩阵。"""
        n = adj_rec.size(0)
        if n > 20000:
            raise ValueError(
                "rec=True 需要 O(N^2) 的重建计算，N={} 过大；请在 config/model/LTE4G.yaml 中关闭 rec。".format(n))
        edge_index = self.data.edge_index
        num_edges = max(1, edge_index.size(1))
        neg_weight = num_edges / max(1.0, float(n * n - num_edges))

        row, col = edge_index[0], edge_index[1]
        order = torch.argsort(row, stable=True)
        row_s, col_s = row[order], col[order]

        chunk = max(1, int(2e7 // max(1, n)))
        total = adj_rec.new_zeros(())
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            block = adj_rec[start:end]
            in_block = (row_s >= start) & (row_s < end)
            rr = row_s[in_block] - start
            cc = col_s[in_block]
            pos = block[rr, cc]
            all_sq = (block ** 2).sum()
            total = total + ((1.0 - pos) ** 2).sum() + neg_weight * (all_sq - (pos ** 2).sum())
        return total / float(n * n)

    @torch.no_grad()
    def _frozen_embedding(self):
        self.model.eval()
        return self.model.encoder(self.data.x, self.data.edge_index)

    def _drop_ids(self, pool, drop):
        if pool.numel() == 0 or drop.numel() == 0:
            return pool
        table = torch.zeros(self.num_nodes, dtype=torch.bool, device=pool.device)
        table[drop] = True
        return pool[~table[pool]]

    def _neighbor_pool(self, centers):
        """centers 的一跳邻居（稀疏 edge_index 直接索引，不做稠密化）。"""
        row, col = self.data.edge_index[0], self.data.edge_index[1]
        table = torch.zeros(self.num_nodes, dtype=torch.bool, device=row.device)
        table[centers] = True
        return torch.unique(col[table[row]])

    def _similar_pool(self, h_norm, centers, k=10, max_centers=2000):
        """特征空间 top-k 相似节点，分块计算以控制显存。

        类中心数超过 ``max_centers`` 时随机下采样中心（大图上 O(C*N*N) 否则不可接受）；
        Cora/CiteSeer/PubMed 的中心数远小于该上限，不影响与原版的一致性。
        """
        if centers.numel() > max_centers:
            pick = torch.randperm(centers.numel(), device=centers.device)[:max_centers]
            centers = centers[pick]
        n = h_norm.size(0)
        chunk = max(1, int(2e7 // max(1, n)))
        out = []
        for start in range(0, centers.numel(), chunk):
            part = centers[start:start + chunk]
            sim = h_norm[part] @ h_norm.t()
            kk = min(k + 1, sim.size(1))
            out.append(sim.topk(kk, dim=1).indices.reshape(-1))
        return torch.unique(torch.cat(out))

    @torch.no_grad()
    def _build_prototypes(self, h):
        p = self.params
        model = self.model
        model.eval()

        logits = model.classifier_og(h, self.data.edge_index)
        prob = torch.softmax(logits, dim=1)
        h_norm = F.normalize(h, dim=1)

        y, tr = self.data.y, self.data.train_mask
        counts = torch.bincount(y[tr], minlength=self.num_cls)
        present = counts[counts > 0].float()
        criterion = str(p.get('proto_criterion', 'mean')).lower()
        if present.numel() == 0:
            target = 1
        elif criterion == 'max':
            target = int(present.max().item())
        elif criterion == 'median':
            target = int(present.median().item())
        else:
            target = int(present.mean().item())
        target = max(target, 1)

        topk = int(p.get('proto_topk', 10))
        idx_train = tr.nonzero(as_tuple=False).view(-1)
        all_nodes = torch.arange(self.num_nodes, device=self.device)

        protos = h.new_zeros(self.num_cls, h.size(1))
        sizes = torch.zeros(self.num_cls, dtype=torch.long, device=self.device)

        for c in range(self.num_cls):
            centers = idx_train[y[idx_train] == c]
            chosen = centers
            if chosen.numel() < target:
                if centers.numel() > 0:
                    candidates = (
                        self._neighbor_pool(centers),
                        self._similar_pool(h_norm, centers, k=topk),
                    )
                else:  # 该类在训练集中没有样本：退化为全图按置信度挑选
                    candidates = (all_nodes,)
                for pool in candidates:
                    if chosen.numel() >= target:
                        break
                    pool = self._drop_ids(pool, chosen)
                    take = min(target - chosen.numel(), pool.numel())
                    if take <= 0:
                        continue
                    top = pool[prob[pool, c].topk(take).indices]
                    chosen = torch.cat([chosen, top])
            if chosen.numel() == 0:
                chosen = all_nodes
            protos[c] = h[chosen].mean(dim=0)
            sizes[c] = chosen.numel()

        self.prototypes = protos
        self.proto_sizes = sizes
        self.proto_target = target
        self._log("  原型目标样本数={} (criterion={}), 各类实际用量={}".format(
            target, criterion, sizes.tolist()))

    @torch.no_grad()
    def _route_nodes(self, h, node_idx):
        """top-1 原型相似度决定该节点走 H 还是 T 学生（返回预测类别）。"""
        sim = F.normalize(h[node_idx], dim=1) @ F.normalize(self.prototypes, dim=1).t()
        return sim.argmax(dim=1)

    def _train_experts(self, h):
        p = self.params
        model = self.model
        y, edge_index = self.data.y, self.data.edge_index
        ep, patience = int(p.get('expert_ep', 200)), int(p.get('expert_early', 100))

        for sep in ('HH', 'HT', 'TH', 'TT'):
            tr_idx = self.splits_train[sep]
            va_idx = self.splits_val[sep]
            if tr_idx.numel() == 0:
                print("警告：专家 {} 的训练样本为空，跳过（该区域推理回退到 classifier_og）。".format(sep))
                continue

            if sep == 'HT' and self.trained_experts.get('HH', False):
                clf = copy.deepcopy(model.teachers['HH'])  # head 类、tail 度数：由 HH 微调
            elif sep == 'TT' and self.trained_experts.get('TH', False):
                clf = copy.deepcopy(model.teachers['TH'])  # tail 类、tail 度数：由 TH 微调
            else:
                clf = model.teachers[sep]

            clf = clf.to(self.device)
            offset = self.sep_point if sep[0] == 'T' else 0
            optimizer = torch.optim.Adam(
                clf.parameters(), lr=float(p.get('lr_expert', 0.01)),
                weight_decay=float(p.get('weight_decay', 5e-4)),
            )

            best_clf, best_score, best_epoch = None, -1.0, 0
            for epoch in range(1, ep + 1):
                clf.train()
                optimizer.zero_grad()
                logits = clf(h, edge_index)
                loss = F.cross_entropy(logits[tr_idx], y[tr_idx] - offset)
                loss.backward()
                optimizer.step()

                clf.eval()
                with torch.no_grad():
                    logits = clf(h, edge_index)
                if va_idx.numel() > 0:
                    _, val_bacc, val_f1 = _metrics(logits[va_idx], y[va_idx], offset)
                    score = 0.5 * (val_bacc + val_f1)
                else:
                    score = -float(loss.item())

                if score > best_score + 1e-4:
                    best_score, best_epoch = score, epoch
                    best_clf = copy.deepcopy(clf)

                if self.params.get('show_progress', False) and (epoch == 1 or epoch % 100 == 0):
                    print("  [Expert-{}][Epoch {}] loss={:.4f} val_score={:.4f} best={}".format(
                        sep, epoch, float(loss.item()), score, best_epoch))
                if epoch - best_epoch >= patience:
                    self._log("  专家 {} 早停于 epoch {}（best={}）".format(sep, epoch, best_epoch))
                    break

            if best_clf is not None:
                model.teachers[sep] = best_clf
                self.trained_experts[sep] = True
                self._log("  专家 {} 完成：best_epoch={} val_score={:.4f}".format(sep, best_epoch, best_score))

    def _train_students(self, h):
        p = self.params
        model = self.model
        y, edge_index = self.data.y, self.data.edge_index
        ep = int(p.get('curriculum_ep', 300))
        temperature = float(p.get('T', 1.0))

        for sep in ('H', 'T'):
            idx_h = self.splits_train[sep + 'H']
            idx_t = self.splits_train[sep + 'T']
            tr_idx = torch.cat([idx_h, idx_t])
            va_idx = torch.cat([self.splits_val[sep + 'H'], self.splits_val[sep + 'T']])
            if tr_idx.numel() == 0:
                print("警告：学生 {} 的训练样本为空，跳过。".format(sep))
                continue

            offset = 0 if sep == 'H' else self.sep_point
            student = model.students[sep].to(self.device)
            optimizer = torch.optim.Adam(
                student.parameters(), lr=float(p.get('lr_expert', 0.01)),
                weight_decay=float(p.get('weight_decay', 5e-4)),
            )

            # 教师固定，输出只需算一次
            teacher_h = teacher_t = None
            if self.trained_experts.get(sep + 'H', False):
                with torch.no_grad():
                    model.teachers[sep + 'H'].eval()
                    teacher_h = model.teachers[sep + 'H'](h, edge_index).detach()
            if self.trained_experts.get(sep + 'T', False):
                with torch.no_grad():
                    model.teachers[sep + 'T'].eval()
                    teacher_t = model.teachers[sep + 'T'](h, edge_index).detach()

            best_student, best_score, best_epoch = None, -1.0, 0
            for epoch in range(1, ep + 1):
                alpha = math.cos(epoch * math.pi / (2.0 * max(1, ep)))  # 1 -> 0：先 head 后 tail
                student.train()
                optimizer.zero_grad()

                logits = student(h, edge_index)
                loss = F.cross_entropy(logits[tr_idx], y[tr_idx] - offset)

                kd_head, kd_tail = logits.new_zeros(()), logits.new_zeros(())
                if teacher_h is not None and idx_h.numel() > 0:
                    kd_head = F.kl_div(
                        F.log_softmax(logits[idx_h] / temperature, dim=1),
                        F.softmax(teacher_h[idx_h] / temperature, dim=1),
                        reduction='mean',
                    ) * temperature * temperature
                if teacher_t is not None and idx_t.numel() > 0:
                    kd_tail = F.kl_div(
                        F.log_softmax(logits[idx_t] / temperature, dim=1),
                        F.softmax(teacher_t[idx_t] / temperature, dim=1),
                        reduction='mean',
                    ) * temperature * temperature

                loss = loss + alpha * kd_head + (1.0 - alpha) * kd_tail
                loss.backward()
                optimizer.step()

                student.eval()
                with torch.no_grad():
                    logits = student(h, edge_index)
                if va_idx.numel() > 0:
                    _, val_bacc, val_f1 = _metrics(logits[va_idx], y[va_idx], offset)
                    score = 0.5 * (val_bacc + val_f1)
                else:
                    score = -float(loss.item())

                if score > best_score + 1e-4:
                    best_score, best_epoch = score, epoch
                    best_student = copy.deepcopy(student)

                if self.params.get('show_progress', False) and (epoch == 1 or epoch % 100 == 0):
                    print("  [Student-{}][Epoch {}] loss={:.4f} alpha={:.3f} val_score={:.4f}".format(
                        sep, epoch, float(loss.item()), alpha, score))

            if best_student is not None:
                model.students[sep] = best_student
                self.trained_students[sep] = True
                self._log("  学生 {} 完成：best_epoch={} val_score={:.4f}".format(sep, best_epoch, best_score))

    @torch.no_grad()
    def _inference(self):
        model = self.model
        model.eval()
        h = model.encoder(self.data.x, self.data.edge_index)
        nclass, sep_point = self.num_cls, self.sep_point

        test_idx = self.data.test_mask.nonzero(as_tuple=False).view(-1)
        final = torch.full((test_idx.numel(), nclass), -1e9, device=self.device)
        if test_idx.numel() == 0:
            self.final_pred = final
            return final

        routing = self._route_nodes(h, test_idx)
        is_head = routing < sep_point
        positions = torch.arange(test_idx.numel(), device=self.device)

        if self.trained_students.get('H', False) and bool(is_head.any()):
            sel = positions[is_head]
            final[sel, :sep_point] = model.students['H'](h, self.data.edge_index)[test_idx[sel]]
        if self.trained_students.get('T', False) and bool((~is_head).any()):
            sel = positions[~is_head]
            final[sel, sep_point:] = model.students['T'](h, self.data.edge_index)[test_idx[sel]]

        uncovered = final.max(dim=1).values <= -1e8
        if bool(uncovered.any()):
            og = model.classifier_og(h, self.data.edge_index)[test_idx[uncovered]]
            final[uncovered] = og
            self._log("  {} 个测试节点未被学生覆盖，回退到 classifier_og".format(int(uncovered.sum())))

        self.final_pred = final
        self.test_routing = routing
        return final

    @torch.no_grad()
    def evaluate(self, mode="Eval"):
        if mode == "Test":
            final = self.final_pred if self.final_pred is not None else self._inference()
            target = self.data.y[self.data.test_mask]

            return _metrics(final, target)

        model = self.model
        model.eval()
        h = model.encoder(self.data.x, self.data.edge_index)
        logits = model.classifier_og(h, self.data.edge_index)
        mask = self.data.val_mask

        return _metrics(logits[mask], self.data.y[mask])

    def test(self):
        acc, bacc, f1 = self.evaluate(mode="Test")
        if self.params['show_progress']:
            print("Final Test Results:")
            print("Test Acc: {:.4f} | Test BAcc: {:.4f} | Test F1: {:.4f}".format(acc, bacc, f1))
        return acc, bacc, f1
