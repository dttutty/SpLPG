# Demystifying Distributed Training of Graph Neural Networks for Link Prediction

## Overview

This repository contains the implementation of SpLPG, a distributed graph neural network (GNN) training framework for link prediction.


## Requirements

<!--PyTorch v2.0.1-->
<!--DGL=1.1.0-->
<!--CUDA=11.8-->

[![](https://img.shields.io/badge/PyTorch-2.0.1-blueviolet)](https://pytorch.org/get-started/)
[![](https://img.shields.io/badge/DGL-1.1.0-blue)](https://www.dgl.ai/pages/start.html)
[![](https://img.shields.io/badge/CUDA-11.8-green)](https://developer.nvidia.com/cuda-11-8-0-download-archive)

GPU version of [DGL](https://www.dgl.ai/pages/start.html) are required to run SpLPG. Please check its official website for installation.

## Installation

We recommend using `uv` to manage the experiment environment.

```bash
$ uv python install 3.11
$ uv sync
```

The legacy `environment.yml` is kept as a reference for the original conda setup.

## Framework
![Image text](https://github.com/xhuang2016/SpLPG/blob/main/SpLPG.png)


## Dataset
We use 9 real-world graph datasets that are downloaded from [DGL](https://www.dgl.ai/) and [OGB](https://ogb.stanford.edu/).


## Running the code

Follow the commands below from the repository root.

1. Download and preprocess dataset
```bash
$ uv run python src/preprocessing.py --arguments [xxx]
```

2. Partition the graph
```bash
$ uv run python src/partitioning.py --arguments [xxx]
```

3. Training the GNN model
```bash
$ uv run python src/file_name.py --arguments [xxx]
```

For example, run the following commands to train a GraphSAGE model via SpLPG with 4 workers on Cora dataset:
```bash
$ uv run python src/preprocessing.py --dataset cora
$ uv run python src/partitioning.py --dataset cora --number_partition 4 --method SpLPG
$ uv run python src/SpLPG.py --dataset cora --number_partition 4 --model_name GraphSAGE
```

Note:
> - Please check each **.py file for more detailed arguments.
> - Please refer to our paper for more details.  
> - The default `uv` environment installs a CPU build of DGL, so distributed runs automatically fall back to CPU. If you install a CUDA-enabled DGL build later, the scripts will pick GPU execution automatically.
