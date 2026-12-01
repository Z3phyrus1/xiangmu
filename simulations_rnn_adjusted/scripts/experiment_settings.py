#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验参数配置（仅监督学习，无 RL）
集中管理所有超参数，便于对比实验
"""

import os
import random
import torch
import numpy as np

# ---------- 设备 ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- 数据参数 ----------
BATCH_SIZE = 64
NUM_WORKERS = 6
TRAIN_VAL_SPLIT = 0.8          # 训练集占 80%，验证集占 20%
# 选择任意两位 MNIST 数字，例如 (3, 8), (1, 7), (4, 9)
DIGITS = (3, 8)   # 3 映射为类别 0，8 映射为类别 1

# ---------- 模型结构 ----------
INPUT_SIZE = 784               # 28x28 展平
HIDDEN_SIZE = 1               # 极简 RNN（符合“少神经元”）
NUM_CLASSES = 2                # 3 和 8

# ---------- 刺激混合参数（信号强度控制） ----------
# alpha = 1 表示纯信号模板，alpha = 0 表示纯噪声
ALPHA_MIN = 0.0
ALPHA_MAX = 1.0
ALPHA_STEP = 0.1               # 测试时步长，产生 0.0, 0.1, ..., 1.0

# ---------- 信息瓶颈参数 ----------
# beta = 0  → 无瓶颈（对照组）
# beta > 0  → 带 β-VAE 瓶颈（实验组），beta 越大压缩越强
BETA = 1.0                     # 可根据需要修改，如 0, 0.5, 1.0, 2.0

# ---------- 训练与早停 ----------
EPOCHS = 1000
LEARNING_RATE = 1e-3
PATIENCE = 5                   # 验证损失连续 5 个 epoch 不改善则停止
TOLERANCE = 1e-4               # 改善阈值（小于此视为不变）

# ---------- 随机种子（可复现性） ----------
# 本地直接运行时默认 seed=1；服务器可用 RANDOM_SEED 环境变量覆盖。
# 例如：RANDOM_SEED=7 python 0.0.0.pretrain.py
SEED = int(os.environ.get("RANDOM_SEED", "1"))
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ---------- 路径 ----------
DATA_ROOT = '../data/MNIST/MNIST_dataset'   # 你的文件夹路径

FIGURES_DIR = f'../figures/{SEED}'
os.makedirs(FIGURES_DIR, exist_ok=True)

RESULTS_DIR = f'../results/{SEED}'
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_SAVE_DIR = f'../models/{SEED}'
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
NO_BOTTLENECK_WEIGHT = os.path.join(MODEL_SAVE_DIR, 'no_bottleneck_best.pth')
BOTTLENECK_WEIGHT = os.path.join(MODEL_SAVE_DIR, 'bottleneck_best.pth')


