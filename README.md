# DAME: Distribution-Adaptive Mixture of Experts for Long-Tailed Node Classification

This repository implements DAME, a framework that couples Multi-Expert Message Passing with Distribution-Adaptive Self-Training to tackle long-tailed node classification on both homophilic and heterophilic graphs.



## 💫 Introduction
In real-world graphs, node labels often follow long-tailed distributions. Traditional GNNs typically rely on a rigid message-passing rule, which struggles to adapt to structurally diverse (e.g., heterophilic) graphs. Furthermore, the sparse discriminative information of tail nodes tends to be submerged by the majority signals during propagation, and naive self-training further amplifies this prior bias. By redefining this challenge as a dual-level problem of architectural rigidity and decision-level bias, DAME aims to simultaneously address representation distortion and skewed supervision. Based on this idea, this work proposes a Distribution-Adaptive Mixture of Experts (DAME) framework, which features two distinct characteristics:
- **Architectural Flexibility**: A Multi-Expert Message Passing (MEMP) module decouples propagation and transformation into gated expert branches. Without relying on a single fixed rule, it enriches inductive biases and adapts smoothly to both homophilic and heterophilic graphs.
- **Bias-aware Calibration**: A Distribution-Adaptive Self-Training (DAST) mechanism leverages prior reweighting and adaptive thresholds to extract reliable tail pseudo-labels. It effectively prevents the self-reinforcement of class bias while maintaining high-quality supervision.

<img src="framework.png" width="797" height="448">



## 📂 Repository Structure

- **`config/`**: Configuration files for experiments.
  - **`dataset/`**: Hyper-parameter configurations for each dataset.
  - **`model/`**: Hyper-parameter configurations for baselines and DAME.
  - `overall.yaml`: Global configurations (e.g., learning rate, epochs, early stopping).
- **`dataset/`**: Directory containing the raw and processed graph datasets.
- **`model/`**: Implementations of the DAME framework and all baseline models.
- **`network/`**: Implementations of the GNN backbones (GCN, GAT, SAGE, etc.).
- **`utils/`**: Common utility functions (e.g., data loaders, loss functions, evaluation metrics).
- `environment.yml`: The Conda environment file for reproducing the experimental setup.
- `main.py`: The main script for the complete experimental pipeline, which repeats the training and testing process 10 times to report averaged results with standard deviations.
- `test.py`: A quick-start example script for running a single training and testing instance, useful for debugging or demonstrating the workflow.


## 🚀 Getting Started

### 1. Prerequisites
This code requires the following environment:
```
python>=3.9
torch==2.1.0
```


### 2. Environment Setup
If your system's CUDA version is 11.8 or higher, you can directly reuse our Conda environment with the following command:
```
$ conda env create -f environment.yml
```

### 3. Running DAME

To run our DAME model, we provide two scripts for different purposes:

**Quick Start (Single Run)**

Use ```test.py``` to run a single training and testing instance. This is useful for debugging or demonstrating the workflow.
```
$ python test.py --dataset Cora --network GCN --model DAME --n_layers 2 --gpu_id 0 --imb_ratio 20
```
**Full Experimental Pipeline (10 Runs)**

Use ```main.py``` to run the complete experimental pipeline. It repeats the training and testing process 10 times to report averaged results with standard deviations, which reproduces the results in our paper.
```
$ python main.py --dataset Cora --network GCN --model DAME --n_layers 2 --gpu_id 0 --imb_ratio 20
```

### 4. Running Baselines & Diverse Configurations
This repository integrates **16 representative baselines** spanning traditional rebalancing (e.g., ReWeight, FocalLoss), data augmentation (e.g., GraphSHA, GraphENS), and MoE-based methods (e.g., LTE4G), along with **10 datasets** (5 homophilic and 5 heterophilic) and **3 GNN backbones** (GCN, GAT, and SAGE).

To run a different configuration, simply replace the arguments with your desired dataset, backbone, and model name:

**Quick Start (Single Run)**

Use ```test.py``` to run a single training and testing instance. This is useful for debugging or demonstrating the workflow.
```
$ python test.py --dataset [DATASET] --network [BACKBONE] --model [MODEL] --n_layers 2 --gpu_id 0 --imb_ratio 20
```
**Full Experimental Pipeline (10 Runs)**
```
$ python main.py --dataset [DATASET] --network [BACKBONE] --model [MODEL] --n_layers 2 --gpu_id 0 --imb_ratio 20
```
(e.g., replace [DATASET] with Wisconsin, [BACKBONE] with SAGE, and [MODEL] with ReVar)

**Available Baselines:**

You can replace [MODEL] with any of the following implemented baselines:
```Vanilla```, ```ReWeight```, ```BalancedSoftmax```, ```TAMBalancedSoftmax```, ```FocalLoss```, ```PCSoftmax```, ```GraphSMOTE```, ```GraphENS```, ```TAMGraphENS```, ```ReNode```, ```TAMReNode```, ```GraphSHA```, ```ReVar```, ```NodeImport```, ```IceBerg```, ```LTE4G```.

## ✍ Acknowledgements

We acknowledge these excellent works for providing open-source code: [MoEGNN](https://github.com/GISec-Team/GNNMoE), [IceBerg](https://github.com/ZhixunLEE/IceBerg).

