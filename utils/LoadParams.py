import os
import yaml
import glob


def load_config(args):
    config_dir, model, dataset = args.config, args.model, args.dataset
    overall_params = load_overall_config(config_dir)
    model_params = load_model_config(config_dir, model)
    dataset_params = load_dataset_config(config_dir, dataset)
    overall_params.update(model_params)
    overall_params.update(dataset_params)
    return overall_params


def load_overall_config(config_dir):
    overall_configs = glob.glob(os.path.join(config_dir, "overall.yaml"))

    if not overall_configs:
        raise RuntimeError('config_dir={} is not valid!'.format(overall_configs))

    for config in overall_configs:
        with open(config, 'r') as cfg:
            config_dict = yaml.load(cfg, Loader=yaml.FullLoader)

    return config_dict


def load_model_config(config_dir, model):
    model_configs = glob.glob(os.path.join(config_dir, f"model/{model}.yaml"))

    if not model_configs:
        raise RuntimeError('config_dir={} is not valid!'.format(model_configs))

    for config in model_configs:
        with open(config, 'r') as cfg:
            config_dict = yaml.load(cfg, Loader=yaml.FullLoader)

    if config_dict is None:
        config_dict = {}

    config_dict["model"] = model
    return config_dict


def load_dataset_config(config_dir, dataset):
    dataset_configs = glob.glob(os.path.join(config_dir, f"dataset/{dataset}.yaml"))

    if not dataset_configs:
        raise RuntimeError('config_dir={} is not valid!'.format(dataset_configs))

    for config in dataset_configs:
        with open(config, "r") as cfg:
            config_dict = yaml.load(cfg, Loader=yaml.FullLoader)

    if config_dict is None:
        config_dict = {}

    config_dict["dataset"] = dataset
    return config_dict
