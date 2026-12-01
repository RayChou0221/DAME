from .BalancedSoftmax import BalancedSoftmax
from .DAME import DAME
from .GraphENS import GraphENS
from .GraphSHA import GraphSHA
from .PCSoftmax import PCSoftmax
from .BaseModel import BaseModel
from .ReWeight import ReWeight
from .GraphSMOTE import GraphSMOTE
from .TAMBalancedSoftmax import TAMBalancedSoftmax
from .ReNode import ReNode
from .TAMReNode import TAMReNode
from .TAMGraphENS import TAMGraphENS
from .ReVar import ReVar
from .NodeImport import NodeImport
from .IceBerg import IceBerg
from .LTE4G import LTE4G
from .FocalLoss import FocalLoss

MODEL_REGISTRY = {
    "DAME": DAME,
    "Vanilla": BaseModel,
    "ReWeight": ReWeight,
    "BalancedSoftmax": BalancedSoftmax,
    "PCSoftmax": PCSoftmax,
    "FocalLoss": FocalLoss,
    "GraphSMOTE": GraphSMOTE,
    "GraphENS": GraphENS,
    "TAMBalancedSoftmax": TAMBalancedSoftmax,
    "ReNode": ReNode,
    "TAMReNode": TAMReNode,
    "TAMGraphENS": TAMGraphENS,
    "GraphSHA": GraphSHA,
    "ReVar": ReVar,
    "NodeImport": NodeImport,
    "IceBerg": IceBerg,
    "LTE4G": LTE4G,
}


def get_model(model_name, args, params, dataset, data, device):
    """根据命令行参数动态获取模型"""
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError("Unknown model {}. Choose from: {}".format(model_name, available))

    model_class = MODEL_REGISTRY[model_name]
    return model_class(args, params, dataset, data, device)
