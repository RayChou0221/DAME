import statistics
import warnings
import os.path as osp
import torch
import time

from model import get_model
from utils.DataUtils import get_dataset, split_semi_dataset, seed_everything
from utils.LoadParams import load_config
from utils.args import parse_args

warnings.filterwarnings("ignore")

if __name__ == '__main__':
    # 读取参数
    args = parse_args()
    params = load_config(args)
    print("=" * 80)
    print("Using dataset: {}".format(args.dataset))
    print("Using Network: {}".format(args.network))
    print("Using Model: {}".format(args.model))
    print("n_layers: {}".format(args.n_layers))
    print("imb_ratio: {}".format(args.imb_ratio))
    print("Use gpu: {}".format(args.gpu_id))
    if args.model == 'DAME':
        print("warmup:", params['warmup'])
        print("lamda:", params['lamda'])
        print("mu:", params['mu'])
        print("alpha:", params['alpha'])
        print("beta:", params['beta'])
        print("phi:", params['phi'])
        print("q:", params['q'])
        print("gamma:", params['gamma'])
        print("kappa:", params['kappa'])
        print("tau_min:", params['tau_min'])
        print("supervised_loss:", params['supervised_loss'])
    # 项目存放下载数据集的地址
    path = osp.join(osp.dirname(osp.realpath(__file__)), 'dataset', args.dataset)
    dataset = get_dataset(args.dataset, path, split_type=params['split_type'], feat_norm=params['feat_norm'])
    # 获取第一个图数据
    data = dataset[0]

    if args.dataset in ['Corafull', 'CS', 'Physics', 'Photo', 'Computers', 'ogbn-arxiv']:
        data = split_semi_dataset(data)

    if args.dataset in ['Chameleon', 'Squirrel', 'Wisconsin', 'Roman-Empire', 'Penn94']:
        data.train_mask = data.train_mask[:, 0]
        data.val_mask = data.val_mask[:, 0]
        data.test_mask = data.test_mask[:, 0]

    if args.dataset == 'ogbn-arxiv':
        data.y = data.y.reshape(1, -1)[0]

    if params['show_progress']:
        # 计算每个类别的样本数
        train_labels = data.y[data.train_mask]
        class_counts = torch.bincount(train_labels)
        # 获取非零的类别计数
        valid_counts = class_counts[class_counts > 0]
        if valid_counts.numel() > 1:
            max_count = valid_counts.max().item()
            min_count = valid_counts.min().item()
            imbalance_ratio = max_count / min_count
            print(f"原始不平衡率: {imbalance_ratio:.4f}")
            print(f"类别分布: {class_counts.tolist()}")
        else:
            print("警告: 训练集中只有一个类别")
            print(f"类别分布: {class_counts.tolist()}")

    # 初始化设备
    device = torch.device(
        "cuda:{}".format(args.gpu_id) if args.gpu_id >= 0 and torch.cuda.is_available() else "cpu")

    avg_test_acc, avg_test_bacc, avg_test_f1 = [], [], []

    for run in range(1, params['runs'] + 1):
        # 固定随机种子
        seed_everything(params['seed'] + run)

        # 初始化模型并开始训练
        model = get_model(model_name=args.model, args=args, params=params, dataset=dataset, data=data, device=device)

        # 开始训练，直至模型收敛
        start_time = time.time()
        model.train(run)
        end_time = time.time()
        if params['show_progress']:
            print("Trainer执行时间: {:.4f} 秒".format(end_time - start_time))

        # 模型收敛后，开始测试
        start_time = time.time()
        test_acc, test_bacc, test_f1 = model.test()
        end_time = time.time()

        if params['show_progress']:
            print("Inferencer执行时间: {:.4f} 秒".format(end_time - start_time))

        avg_test_acc.append(test_acc)
        avg_test_bacc.append(test_bacc)
        avg_test_f1.append(test_f1)

    acc_CI = (statistics.stdev(avg_test_acc) / (params['runs'] ** (1 / 2)))
    bacc_CI = (statistics.stdev(avg_test_bacc) / (params['runs'] ** (1 / 2)))
    f1_CI = (statistics.stdev(avg_test_f1) / (params['runs'] ** (1 / 2)))
    avg_acc = statistics.mean(avg_test_acc)
    avg_bacc = statistics.mean(avg_test_bacc)
    avg_f1 = statistics.mean(avg_test_f1)
    print("-" * 80)
    print('Test Acc: {:.2f}±{:.2f}, '
          'BAcc: {:.2f}±{:.2f}, '
          'F1: {:.2f}±{:.2f}'.format(avg_acc * 100, acc_CI * 100, avg_bacc * 100,
                                     bacc_CI * 100, avg_f1 * 100, f1_CI * 100))
    print("=" * 80)
