# -*- coding: utf-8 -*-
"""
0.0.0.pretrain.py
=================
预训练脚本：模拟 Lisi et al. (2021) 范式中的“感知系统预训练”阶段。

【核心目标】
    1. 训练一个极简的 RNN（SimpleRNN），使其能够在纯随机配对插值刺激下进行二分类（数字 3 vs 8）。
    2. 使用验证集（Validation Set）监控训练过程，并通过早停（Early Stopping）防止过拟合。
    3. 训练完成后，冻结模型权重，测量并拟合其“心理物理函数”（Psychometric Function）。
    4. 提取拟合参数 Sigma（内部噪声），为主实验（1.0.0.RNN_simulation.py）提供难度范围设定依据。

【关键逻辑：纯随机配对插值（Random-Pair Interpolation）】
    Stimulus = w0 * real_image_0 + w1 * real_image_1
    其中 real_image_0 和 real_image_1 是通过 LabeledSampler.sample_random_pair() 随机抽取的真实图片。
    证据强度 s ∈ [-1, 1] 控制混合比例：
        w = (s + 1) / 2
    具体来说：
        s = 1.0  => 纯数字 8 (类别 1)
        s = -1.0 => 纯数字 3 (类别 0)
        s = 0.0  => 50% 数字 3 + 50% 数字 8 (最难分类，最模糊)

【本脚本的输出】
    1. 心理物理函数曲线图 (figures/psychometric_curve.png)
    2. 预训练模型权重 (models/pretrained_encoder.pth)  <-- 供主实验加载
    3. 内部噪声阈值 Sigma (results/sigma_alpha.npy)    <-- 供主实验动态设置难度范围

用法:
    python 0.0.0.pretrain.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import erf
from tqdm import tqdm
from typing import Tuple, Optional
import os

# 导入项目的配置和工具
from experiment_settings import (
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    BATCH_SIZE,
    FIGURES_DIR,
    RESULTS_DIR,
    MODEL_SAVE_DIR,
    PATIENCE,
    TOLERANCE,
    SEED
)
from dataloader import (
    load_mnist_digits_split,
    get_template_manager,
    LabeledSampler,
    TemplateManager
)
from models import SimpleRNN
from utils import early_stop_with_saving  # 复用早停与模型保存逻辑
from training_history import save_training_history


# ============================================================
# 1. 单任务验证函数（用于预训练期间的早停）
# ============================================================
def validate_single_task(
    model: SimpleRNN,
    val_loader: torch.utils.data.DataLoader,
    val_sampler: LabeledSampler,
    criterion: nn.Module,
    return_metrics: bool = False
):
    """
    验证单任务（任务一）的交叉熵损失。

    与双任务的 validate 不同，这里仅计算任务一的分类损失（无任务二逻辑）。
    在验证过程中，证据强度 s 会随机采样（范围 [-1, 1]），以确保模型在不同难度下都能表现良好。

    Args:
        model: 预训练模型。
        val_loader: 验证集 DataLoader。
        val_sampler: 验证集的 LabeledSampler。
        criterion: 损失函数（通常为 CrossEntropyLoss）。

    Returns:
        平均样本损失；return_metrics=True 时返回 (loss, accuracy)。
    """
    model.eval()
    tm: TemplateManager = get_template_manager()
    total_loss: float = 0.0
    total_samples = 0
    correct = 0

    with torch.no_grad():
        for imgs, _ in val_loader:
            batch_size = imgs.size(0)
            # 随机采样证据强度 s，覆盖所有难度
            s = torch.empty(batch_size, 1).uniform_(-1.0, 1.0).to(DEVICE)
            # 根据 s 的正负生成标签
            labels = (s > 0).long().squeeze(1).to(DEVICE)

            # 随机抽取一对图像并生成刺激
            img0, img1 = val_sampler.sample_random_pair(batch_size)
            img0 = img0.to(DEVICE)
            img1 = img1.to(DEVICE)
            stim = tm.generate_stimulus(img0, img1, s)

            # 前向传播
            logits, _ = model(stim)
            loss = criterion(logits, labels)

            total_loss += loss.item() * batch_size
            total_samples += batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()

    avg_loss = total_loss / total_samples if total_samples > 0 else float('inf')
    if return_metrics:
        return avg_loss, correct / total_samples if total_samples else 0.0
    return avg_loss


# ============================================================
# 2. 预训练函数（包含验证与早停）
# ============================================================
def pretrain_model(
    model: SimpleRNN,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    train_sampler: LabeledSampler,
    val_sampler: LabeledSampler,
    epochs: int = 100,
    patience: int = PATIENCE,
    tolerance: float = TOLERANCE,
    warmup_epochs: int = 5,
    weight_dir: str = os.path.join(MODEL_SAVE_DIR, 'pretrained_encoder.pth'),
    results_dir: str = RESULTS_DIR,
    figures_dir: str = FIGURES_DIR
) -> SimpleRNN:
    """
    预训练感知编码器，集成验证与早停。

    Args:
        model: 待训练的 SimpleRNN 实例。
        train_loader: 训练集 DataLoader。
        val_loader: 验证集 DataLoader。
        train_sampler: 训练集的 LabeledSampler（用于生成刺激）。
        val_sampler: 验证集的 LabeledSampler（用于生成验证刺激）。
        epochs: 最大训练轮数。
        patience: 早停耐心（验证损失连续多少个 epoch 无改善则停止）。
        tolerance: 改善阈值（损失下降小于该值视为无改善）。
        warmup_epochs: 预热期，此期间不触发早停，但仍保存最佳模型。
        weight_dir: 最佳模型权重的保存路径。

    Returns:
        训练好的 SimpleRNN 模型（已加载最佳权重）。
    """
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    model.to(DEVICE)

    tm: TemplateManager = get_template_manager()
    if not tm.is_initialized():
        raise RuntimeError("TemplateManager 未初始化，请确保 load_mnist_digits_split 中 init_manager=True。")

    print("=" * 50)
    print("开始预训练感知编码器（含验证与早停）...")
    print("=" * 50)

    best_val_loss = float('inf')
    counter = 0
    stop = False
    history = []
    history_title = f'Perceptual pretraining | seed {SEED}'
    os.makedirs(os.path.dirname(os.path.abspath(weight_dir)), exist_ok=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0
        correct = 0

        # 使用 tqdm 展示训练进度
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch", leave=False)

        for imgs, _ in pbar:
            batch_size = imgs.size(0)

            # 随机生成证据强度 s
            s = torch.empty(batch_size, 1).uniform_(-1.0, 1.0).to(DEVICE)
            labels = (s > 0).long().squeeze(1).to(DEVICE)

            # 随机抽取图像对
            img0, img1 = train_sampler.sample_random_pair(batch_size)
            img0 = img0.to(DEVICE)
            img1 = img1.to(DEVICE)

            # 生成刺激并前向传播
            stim = tm.generate_stimulus(img0, img1, s)
            logits, _ = model(stim)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_size
            total_samples += batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # 计算平均训练损失
        train_loss = total_loss / total_samples if total_samples else float('inf')
        train_acc = correct / total_samples if total_samples else 0.0

        # 计算验证损失
        val_loss, val_acc = validate_single_task(
            model, val_loader, val_sampler, criterion, return_metrics=True)

        # 打印进度
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")

        # 早停判断与模型保存
        previous_best = best_val_loss
        best_val_loss, counter, stop = early_stop_with_saving(
            model=model,
            epoch=epoch,
            warmup_epochs=warmup_epochs,
            current_val_loss=val_loss,
            best_val_loss=best_val_loss,
            patience=patience,
            tol=tolerance,
            weight_dir=weight_dir,
            counter=counter
        )

        history.append({
            'seed': SEED, 'epoch': epoch + 1,
            'train_loss': train_loss, 'val_loss': val_loss,
            'train_acc1': train_acc, 'val_acc1': val_acc,
            'best_val_loss': best_val_loss, 'patience_counter': counter,
            'is_best_checkpoint': best_val_loss < previous_best,
        })
        save_training_history(history, results_dir, figures_dir, 'pretrain',
                              history_title, plot=False)

        if stop:
            print(f"早停触发，在第 {epoch+1} 个 epoch 后停止训练。")
            break

    if history:
        csv_path, figure_path = save_training_history(
            history, results_dir, figures_dir, 'pretrain', history_title)
        print(f'Training history: {csv_path}\nLearning curves: {figure_path}')

    # 加载最佳模型
    if os.path.exists(weight_dir):
        model.load_state_dict(torch.load(weight_dir, map_location=DEVICE))
        print(f"已加载最佳模型权重，验证损失为 {best_val_loss:.4f}")
    else:
        print("警告：未找到保存的模型权重，使用最终模型。")

    return model


# ============================================================
# 3. 心理物理函数测量函数
# ============================================================
def measure_psychometric_curve(
    model: SimpleRNN,
    test_loader: torch.utils.data.DataLoader,
    test_sampler: LabeledSampler
) -> Tuple[np.ndarray, np.ndarray]:
    """
    冻结模型权重，测量其心理物理函数。

    返回:
        s_values: (21,) 数组，测试用的证据强度 [-1.0, -0.9, ..., 1.0]
        p_choose_8: (21,) 数组，每个 s 值下模型“选择类别1（即数字8）”的概率
    """
    model.eval()
    tm: TemplateManager = get_template_manager()

    s_values = np.linspace(-1.0, 1.0, 21)
    p_choose_8_list: list[float] = []

    print("\n开始测量心理物理函数...")
    with torch.no_grad():
        for s_val in tqdm(s_values, desc="测量心理物理曲线"):
            choose_8_count = 0
            total = 0

            for imgs, _ in test_loader:
                batch_size = imgs.size(0)
                s_tensor = torch.full((batch_size, 1), s_val, device=DEVICE)

                # 随机抽取配对图像
                img0, img1 = test_sampler.sample_random_pair(batch_size)
                img0, img1 = img0.to(DEVICE), img1.to(DEVICE)

                # 生成刺激
                stim = tm.generate_stimulus(img0, img1, s_tensor)

                # 模型前向传播
                logits, _ = model(stim)
                preds = logits.argmax(dim=1)

                # 统计选择类别1（8）的次数
                choose_8_count += (preds == 1).sum().item()
                total += batch_size

            if total > 0:
                p_choose_8_list.append(choose_8_count / total)

    return s_values, np.array(p_choose_8_list)



# ============================================================
# 4. 拟合累积高斯函数提取 Sigma
# ============================================================
def fit_cumulative_gaussian(
    s_values: np.ndarray,
    p_correct: np.ndarray
) -> Tuple[float, float, float]:
    """
    使用累积高斯函数拟合心理物理曲线。

    P(correct) = lambda + (1 - 2 * lambda) * 0.5 * (1 + erf((s - mu) / (sigma * sqrt(2))))

    Args:
        s_values: 证据强度采样点。
        p_correct: 对应的分类正确率。

    Returns:
        (mu, sigma, lambda) 拟合参数。
    """
    def gaussian_cdf(x: float, mu: float, sigma: float, lambd: float) -> float:
        return lambd + (1 - 2 * lambd) * 0.5 * (1 + erf((x - mu) / (sigma * np.sqrt(2))))

    popt, _ = curve_fit(
        gaussian_cdf,
        s_values,
        p_correct,
        p0=[0, 0.3, 0.02],
        bounds=([-1, 0.01, 0], [1, 2, 0.2])
    )
    return popt  # mu, sigma, lambda


# ============================================================
# 5. 主程序入口
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("步骤 1/3：加载数据并初始化模板管理器")
    print("=" * 70)

    train_loader, val_loader, test_loader, train_sampler, val_sampler, test_sampler = load_mnist_digits_split(
        batch_size=BATCH_SIZE,
        init_manager=True
    )

    pretrained_model = SimpleRNN().to(DEVICE)

    print("\n" + "=" * 70)
    print("步骤 2/3：开始预训练感知编码器（含验证与早停）")
    print("=" * 70)

    # 使用早停进行预训练
    pretrained_model = pretrain_model(
        pretrained_model,
        train_loader,
        val_loader,
        train_sampler,
        val_sampler,
        epochs=100,  # 设一个较大的上限，早停会决定实际轮数
        patience=PATIENCE,
        tolerance=TOLERANCE,
        warmup_epochs=5,
        weight_dir=os.path.join(MODEL_SAVE_DIR, 'pretrained_encoder.pth')
    )

    print("\n" + "=" * 70)
    print("步骤 3/3：测量心理物理函数并提取 Sigma")
    print("=" * 70)

    s_vals, p_choose_8 = measure_psychometric_curve(pretrained_model, test_loader, test_sampler)
    mu, sigma, lambd = fit_cumulative_gaussian(s_vals, p_choose_8)

    print(f"\n===== 心理物理函数参数 =====")
    print(f"偏差 (mu): {mu:.3f}")
    print(f"内部噪声 (sigma): {sigma:.3f}  <-- 主实验难度范围的核心参数")
    print(f"漏报率 (lambda): {lambd:.3f}")
    
    print("\n===== Sigma 对应选择概率 =====")
    for sigma_mult in [0, 0.5, 1.0, 1.5, 2.0]:
        s_val = sigma_mult * sigma
        prob = lambd + (1 - 2*lambd) * 0.5 * (1 + erf((s_val - mu) / (sigma * np.sqrt(2))))
        print(f"证据强度 s = {s_val:.3f} (对应 {sigma_mult:.1f}σ) 时，P(选择 8) = {prob:.3f}")

    # 绘制并保存心理物理函数曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(s_vals, p_choose_8, label='Measured Data', color='blue')
    x_fine = np.linspace(-1, 1, 100)
    y_fit = lambd + (1 - 2 * lambd) * 0.5 * (1 + erf((x_fine - mu) / (sigma * np.sqrt(2))))
    ax.plot(x_fine, y_fit, 'r-', label=f'Fitted Curve (σ={sigma:.3f})')
    ax.axhline(0.25, color='gray', linestyle='--', label='25% Threshold')
    ax.axhline(0.50, color='gray', linestyle='--', label='50% Threshold')
    ax.axhline(0.75, color='gray', linestyle='--', label='75% Threshold')
    s_max_main = 2 * sigma
    # 计算主实验的范围（2 * sigma）
    s_max_main = 2 * sigma
    # 把主实验的采样范围标红
    ax.axvspan(-s_max_main, s_max_main, color='red', alpha=0.2, label=f'Main Exp. Range (±2σ={s_max_main:.3f})')
    ax.set_xlabel('Evidence Strength (s)')
    ax.set_ylabel('Prob(response 1)')
    ax.set_title('RNN Psychometric Function (Random-Pair Interpolation)')
    ax.legend()
    ax.grid(False)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.savefig(f'{FIGURES_DIR}/psychometric_curve.png', dpi=150)
    plt.show()
    
    print("\n===== 计算正确率 (P Correct) 并绘制绝对强度曲线 =====")
    # 计算正确率：如果 s > 0 选 8 正确，如果 s < 0 选 3 正确
    p_correct = np.where(s_vals > 0, p_choose_8, 1 - p_choose_8)
    abs_s_vals = np.abs(s_vals)
    
    # 排序以方便画图
    sorted_indices = np.argsort(abs_s_vals)
    abs_s_sorted = abs_s_vals[sorted_indices]
    p_correct_sorted = p_correct[sorted_indices]

    # 定义正确率的拟合函数
    def gaussian_cdf_abs(x, mu, sigma, lambd):
        return lambd + (1 - 2*lambd) * 0.5 * (1 + erf((x - mu) / (sigma * np.sqrt(2))))

    # 拟合正确率曲线
    popt_acc, _ = curve_fit(gaussian_cdf_abs, abs_s_sorted, p_correct_sorted, p0=[0, 0.3, 0.02], bounds=([0, 0.01, 0], [1, 2, 0.2]))
    mu_acc, sigma_acc, lambd_acc = popt_acc

    print(f"绝对强度拟合结果：Sigma_correct = {sigma_acc:.3f}, Lambda = {lambd_acc:.3f}")

    # 绘制正确率 vs |s| 图
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.scatter(abs_s_sorted, p_correct_sorted, color='blue', label='Measured Data')
    
    x_fine2 = np.linspace(0, 1, 100)
    y_fit2 = lambd_acc + (1 - 2*lambd_acc) * 0.5 * (1 + erf((x_fine2 - mu_acc) / (sigma_acc * np.sqrt(2))))
    ax2.plot(x_fine2, y_fit2, 'r-', label=f'Fitted Curve (σ={sigma_acc:.3f})')
    
    ax2.axhline(0.75, color='gray', linestyle='--', label='75% Threshold')
    s_max_acc = 2 * sigma_acc
    ax2.axvspan(0, s_max_acc, color='red', alpha=0.2, label=f'Main Exp. Range (2σ={s_max_acc:.3f})')
    
    ax2.set_xlabel('Absolute Evidence Strength (|s|)')
    ax2.set_ylabel('Proportion Correct')
    ax2.set_title('RNN Psychometric Function (Accuracy)')
    ax2.legend()
    ax2.grid(False)
    plt.savefig(f'{FIGURES_DIR}/psychometric_accuracy.png', dpi=150)
    plt.show()

    # 保存 Sigma
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.save(f'{RESULTS_DIR}/sigma_alpha.npy', sigma)

    print("\n预训练完成！")
    print(f"模型权重已保存至: {MODEL_SAVE_DIR}/pretrained_encoder.pth")
    print(f"Sigma 已保存至: {RESULTS_DIR}/sigma_alpha.npy，供主实验动态设定刺激范围。")
