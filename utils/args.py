import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./config/', help='The config directory.')
    parser.add_argument('--gpu_id', type=int, default=1, help='The id of GPU device(s).')
    # 同质图数据集
    parser.add_argument('--dataset', type=str, default='Cora', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='CiteSeer', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='PubMed', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='CS', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='Physics', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='Photo', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='Computers', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='Corafull', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='ogbn-arxiv', help='Dataset Name')
    # 异质图数据集
    # parser.add_argument('--dataset', type=str, default='Chameleon', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='Squirrel', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='Wisconsin', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='Roman-Empire', help='Dataset Name')
    # parser.add_argument('--dataset', type=str, default='Penn94', help='Dataset Name')

    # parser.add_argument('--imb_ratio', type=float, default=10, help='The class-imbalance ratio of the input dataset.')
    parser.add_argument('--imb_ratio', type=float, default=20, help='The class-imbalance ratio of the input dataset.')

    parser.add_argument('--network', type=str, default='GCN', help='GNN network: SAGE, GCN or GAT.')
    # parser.add_argument('--network', type=str, default='GAT', help='GNN network: SAGE, GCN or GAT.')
    # parser.add_argument('--network', type=str, default='SAGE', help='GNN network: SAGE, GCN or GAT.')

    # parser.add_argument('--n_layers', type=int, default=1, help='The number of GNN layers.')
    parser.add_argument('--n_layers', type=int, default=2, help='The number of GNN layers.')

    # parser.add_argument('--model', type=str, default='Vanilla', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='ReWeight', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='BalancedSoftmax', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='TAMBalancedSoftmax', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='FocalLoss', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='PCSoftmax', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='GraphSMOTE', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='GraphENS', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='TAMGraphENS', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='ReNode', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='TAMReNode', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='GraphSHA', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='ReVar', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='NodeImport', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='IceBerg', help='The baseline model.')
    # parser.add_argument('--model', type=str, default='LTE4G', help='Our model.')
    parser.add_argument('--model', type=str, default='DAME', help='Our model.')

    args = parser.parse_args()
    return args
