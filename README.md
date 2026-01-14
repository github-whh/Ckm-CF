# Overview

This is the PyTorch implementation of paper “Channel Knowledge Map-aided CSI Feedback with PnP Module for Massive MIMO Systems”.

# requirements

To use this project, you need to ensure the following requirements are installed.

- Python >= 3.7
- [PyTorch >= 2.0](https://pytorch.org/get-started/locally/)
- [thop](https://github.com/Lyken17/pytorch-OpCounter)

# Project Preparation

### A. Data Preparation

The CSI dataset is generated from [Sionna Toolbox](https://nvlabs.github.io/sionna/). The environmental contour is obtained from the [openstreetmap](https://www.openstreetmap.org/) website. This paper provides a trainable dataset in [Google Drive](https://drive.google.com/drive/folders/158Fbe3J61yZ9XRSrsMdUuoUiJYD9X65N).

You can generate your own dataset according to the [open source library of Sionna](https://nvlabs.github.io/sionna/) as well. The details of data pre-processing can be found in the website.

### B. Project Tree Arrangement

We recommend you to arrange the project tree as follows.

```
📁 CLNet
    │   ├── 📁 models
    │   │   ├── 📄 __init__.py
    │   │   └── 📄 clnet.py
    │   ├── 📁 utils
    │   │   ├── 📄 __init__.py
    │   │   ├── 📄 init.py
    │   │   ├── 📄 logger.py
    │   │   ├── 📄 parser.py
    │   │   ├── 📄 scheduler.py
    │   │   ├── 📄 solver.py
    │   │   └── 📄 statics.py
    │   ├── 📄 __init__.py
    │   ├── 📄 CsiDataset.py
    │   ├── 📄 main.py
    │   └── 📁 dataset
📁 CRNet
    │   ├── 📁 models
    │   │   ├── 📄 __init__.py
    │   │   └── 📄 crnet.py
    │   ├── 📁 utils
    │   │   ├── 📄 __init__.py
    │   │   ├── 📄 init.py
    │   │   ├── 📄 logger.py
    │   │   ├── 📄 parser.py
    │   │   ├── 📄 scheduler.py
    │   │   ├── 📄 solver.py
    │   │   └── 📄 statics.py
    │   ├── 📄 __init__.py
    │   ├── 📄 CsiDataset.py
    │   ├── 📄 main.py
    │   └── 📁 dataset
📁 CsiNet
    │   ├── 📁 models
    │   │   ├── 📄 __init__.py
    │   │   └── 📄 csinet.py
    │   ├── 📁 utils
    │   │   ├── 📄 __init__.py
    │   │   ├── 📄 init.py
    │   │   ├── 📄 logger.py
    │   │   ├── 📄 parser.py
    │   │   ├── 📄 scheduler.py
    │   │   ├── 📄 solver.py
    │   │   └── 📄 statics.py
    │   ├── 📄 __init__.py
    │   ├── 📄 CsiDataset.py
    │   ├── 📄 main.py
    │   └── 📁 dataset
📁 PnP_CLNet
    │   ├── 📁 models
    │   │   ├── 📄 __init__.py
    │   │   └── 📄 clnet.py
    │   ├── 📁 utils
    │   │   ├── 📄 __init__.py
    │   │   ├── 📄 init.py
    │   │   ├── 📄 logger.py
    │   │   ├── 📄 parser.py
    │   │   ├── 📄 scheduler.py
    │   │   ├── 📄 solver.py
    │   │   └── 📄 statics.py
    │   ├── 📄 __init__.py
    │   ├── 📄 CsiDataset.py
    │   ├── 📄 main.py
    │   └── 📁 dataset
📁 PnP_CRNet
    │   ├── 📁 models
    │   │   ├── 📄 __init__.py
    │   │   └── 📄 crnet.py
    │   ├── 📁 utils
    │   │   ├── 📄 __init__.py
    │   │   ├── 📄 init.py
    │   │   ├── 📄 logger.py
    │   │   ├── 📄 parser.py
    │   │   ├── 📄 scheduler.py
    │   │   ├── 📄 solver.py
    │   │   └── 📄 statics.py
    │   ├── 📄 __init__.py
    │   ├── 📄 CsiDataset.py
    │   ├── 📄 main.py
    │   └── 📁 dataset
📁 PnP_CsiNet
    │   ├── 📁 models
    │   │   ├── 📄 __init__.py
    │   │   └── 📄 csinet.py
    │   ├── 📁 utils
    │   │   ├── 📄 __init__.py
    │   │   ├── 📄 init.py
    │   │   ├── 📄 logger.py
    │   │   ├── 📄 parser.py
    │   │   ├── 📄 scheduler.py
    │   │   ├── 📄 solver.py
    │   │   └── 📄 statics.py
    │   ├── 📄 __init__.py
    │   ├── 📄 CsiDataset.py
    │   ├── 📄 main.py
    │   └── 📁 dataset
📄 .gitignore
📄 .py
📄 README.md
📁 datacenter (angle information)
📁 datadelay1 (delay information)
📁 datanpy

```

# Train the project

An example of run.sh is listed below. Simply use it with `sh run.sh`. It will start advanced scheme aided training.

```cmd
python3 CRNet/main.py --cr 256
python3 PnP_CRNet/main.py --cr 256
```

To reproduce all these results, simple add `--evaluate` to `run.sh` and pick the corresponding pre-trained model with `--pretrained`.

```
python3 CRNet/main.py --cr 256 --pretrained 'xx.pth' --evaluate
python3 PnP_CRNet/main.py --cr 256 --pretrained 'xx.pth' --evaluate
```

# Acknowledgement

This repository is modified from the [CRNet open source code](https://github.com/Kylin9511/CRNet). Thank zhilin for his work named [CRNet](https://ieeexplore.ieee.org/document/9149229) and you can refer to it if you are interested in the details. 