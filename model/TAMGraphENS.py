import torch
from model import GraphENS
import torch.nn.functional as F
import warnings

from utils.TAM import adjust_output

warnings.filterwarnings("ignore")


class TAMGraphENS(GraphENS):
    def __init__(self, args, params, dataset, data, device):
        super().__init__(args, params, dataset, data, device)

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
        _new_y = self.data.y[sampling_src_idx].clone()
        new_y = torch.cat((self.data.y[self.data.train_mask], _new_y), dim=0)

        # Apply TAM
        output = adjust_output(self.params, output, new_edge_index, torch.cat((self.data.y, _new_y), dim=0),
                               new_train_mask, self.aggregator, self.class_num_list, epoch)

        # Compute Loss
        self.criterion(output, new_y).backward()

        self.optimizer.step()
