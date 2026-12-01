#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
1.1.0.RNN_simulation.py
========================
主实验脚本（仅无瓶颈 SimpleRNN）。

【实验逻辑】
1. 加载数据集并初始化 TemplateManager。
2. 读取预训练得到的 Sigma，计算主实验范围 [-2*Sigma, 2*Sigma]。
3. 显式将范围作为参数传给 train_model 和 evaluate_and_plot。
"""
import os
import torch
import numpy as np
from experiment_settings import (
    DEVICE, EPOCHS, LEARNING_RATE, PATIENCE, TOLERANCE,
    NO_BOTTLENECK_WEIGHT, BATCH_SIZE, NUM_WORKERS, TRAIN_VAL_SPLIT, DIGITS,
    MODEL_SAVE_DIR, RESULTS_DIR
)
from dataloader import load_mnist_digits_split
from models import SimpleRNN
from utils import train_model, evaluate_and_plot


def load_pretrained_encoder(model: SimpleRNN, pretrained_path: str) -> SimpleRNN:
    """加载预训练的 encoder 和 gru 权重。"""
    if not os.path.exists(pretrained_path):
        print(f"[警告] 未找到预训练权重: {pretrained_path}，将使用随机初始化模型！")
        return model
    pretrained_dict = torch.load(pretrained_path, map_location=DEVICE)
    model_dict = model.state_dict()
    pretrained_filtered = {k: v for k, v in pretrained_dict.items() if 'encoder' in k or 'gru' in k}
    model_dict.update(pretrained_filtered)
    model.load_state_dict(model_dict)
    print(f"[加载成功] 已加载预训练感知权重。")
    return model


if __name__ == "__main__":
    print("=" * 70)
    print("步骤 1/4：加载数据并计算实验范围")
    print("=" * 70)

    train_loader, val_loader, test_loader, train_sampler, val_sampler, test_sampler = load_mnist_digits_split(
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, train_val_split=TRAIN_VAL_SPLIT, digits=DIGITS
    )

    sigma_path = os.path.join(RESULTS_DIR, 'sigma_alpha.npy')
    if os.path.exists(sigma_path):
        sigma = np.load(sigma_path)
        print(f"读取预训练 Sigma: {sigma:.4f}")
    else:
        sigma = 0.3
        print(f"[警告] 未找到 sigma，使用默认值: {sigma}")

    s_min = -2 * sigma
    s_max = 2 * sigma
    print(f"主实验证据强度范围: [{s_min:.3f}, {s_max:.3f}]")

    print("\n步骤 2/4：初始化模型并加载感知权重")
    model_no_bn = SimpleRNN().to(DEVICE)
    pretrained_path = os.path.join(MODEL_SAVE_DIR, 'pretrained_encoder.pth')
    model_no_bn = load_pretrained_encoder(model_no_bn, pretrained_path)

    print("\n步骤 3/4：开始主实验训练 (No Bottleneck)")
    model_no_bn, _, _, _, _ = train_model(
        model_no_bn, train_loader, val_loader, train_sampler, val_sampler,
        epochs=EPOCHS, lr=LEARNING_RATE, beta=0.0,
        patience=PATIENCE, tolerance=TOLERANCE, warmup_epochs=5,
        weight_dir=NO_BOTTLENECK_WEIGHT,
        alpha_min=s_min, alpha_max=s_max   # 显式传入范围
    )

    print("\n步骤 4/4：测试集行为评估（对齐 dual-decision 原实验）")
    evaluate_and_plot(
        model_no_bn, test_loader, test_sampler, beta=0.0,
        title_suffix="(No Bottleneck) on Test Set",
        save_name="no_bottleneck_test.png",
        alpha_min=s_min, alpha_max=s_max,
        sigma=sigma  # 用预训练内部噪声把行为换算成 discriminability [sigma]
    )

    print("\n实验完成！")