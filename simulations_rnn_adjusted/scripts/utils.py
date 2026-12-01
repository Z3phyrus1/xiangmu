#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
utils.py
========
工具函数库：用于 Lisi et al. (2021) 双决策范式的 RNN 模型模拟。

包含功能：
1. train_one_epoch: 顺序执行任务一 -> 任务二的单 Epoch 训练。
2. validate: 验证集评估，包含早停所需的损失及详细指标（AUC, MCC 等）。
3. early_stop_with_saving: 早停逻辑与最佳模型权重保存。
4. evaluate_and_plot: 在测试集上绘制不同证据强度下的性能曲线。
5. train_model: 整合训练、验证、早停与模型保存的完整流程。

【参数传递约定】
    所有需要刺激强度范围的函数（train_one_epoch, validate, evaluate_and_plot）都通过
    `alpha_min` 和 `alpha_max` 参数显式传入，默认值取自 experiment_settings。
    这避免了依赖全局变量的动态修改，使实验控制更加清晰。
"""

import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Optional, Tuple, List, Dict, Any

from sklearn.metrics import (
    roc_auc_score, matthews_corrcoef, f1_score, precision_score, recall_score
)

# 导入配置（仅用于默认值，不在运行时动态修改）
from experiment_settings import (
    DEVICE, EPOCHS, LEARNING_RATE, PATIENCE, TOLERANCE,
    FIGURES_DIR, RESULTS_DIR, ALPHA_MIN, ALPHA_MAX, SEED
)
from dataloader import get_template_manager, LabeledSampler
from models import BottleneckRNN
from evaluation_tables import build_binned_dataframe, build_trial_dataframe
from training_history import save_training_history


# ------------------------------------------------------------
# 核心生成函数：根据标签生成带随机强度的刺激
# ------------------------------------------------------------
def _generate_stimulus_by_label(
    labels: torch.Tensor,
    tm,
    sampler: LabeledSampler,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    根据标签生成刺激，并返回刺激和对应的有符号证据强度 s。

    Args:
        labels: (batch,) 决定方向的标签。
        tm: TemplateManager 实例。
        sampler: LabeledSampler 实例。
        alpha_min: 绝对强度下限。
        alpha_max: 绝对强度上限。

    Returns:
        stim: (batch, 784) 生成的刺激。
        s: (batch, 1) 对应的有符号证据强度。
    """
    batch_size = labels.size(0)
    
    # 计算绝对强度范围
    min_abs = max(0.0, alpha_min)
    max_abs = abs(alpha_max)
    
    # 1. 随机采样绝对强度
    abs_s = torch.rand(batch_size, 1, device=DEVICE) * (max_abs - min_abs) + min_abs
    
    # 2. 根据标签决定符号 (0->-1, 1->1)
    sign = (labels.to(device=abs_s.device, dtype=torch.float32) * 2 - 1).unsqueeze(1)
    
    # 3. 组合成有符号的 s
    s = sign * abs_s
    
    # 4. 生成刺激
    img0, img1 = sampler.sample_random_pair(batch_size)
    img0, img1 = img0.to(DEVICE), img1.to(DEVICE)
    stim = tm.generate_stimulus(img0, img1, s)
    
    return stim, s


# ------------------------------------------------------------
# 双决策实验规则：第一次回答是否正确决定第二刺激的方向
# ------------------------------------------------------------
def _second_decision_labels(
    pred1: torch.Tensor,
    labels1: torch.Tensor
) -> torch.Tensor:
    """Return Task-2 class labels using the original dual-decision rule.

    Class 1 corresponds to positive evidence and must follow a correct first
    response. Class 0 corresponds to negative evidence and follows an
    incorrect first response.
    """
    if pred1.shape != labels1.shape:
        raise ValueError("pred1 and labels1 must have the same shape")
    return (pred1 == labels1).long()


# ------------------------------------------------------------
# 1. 单 Epoch 训练 (任务一 -> 任务二)
# ------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    sampler: LabeledSampler,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    beta: float = 0.0,
    epoch: Optional[int] = None,
    alpha_min: float = ALPHA_MIN,
    alpha_max: float = ALPHA_MAX,
    return_metrics: bool = False
):
    """
    顺序训练一个 Epoch，所有刺激的绝对强度均随机采样。
    
    Args:
        model: 待训练的 RNN 模型（SimpleRNN 或 BottleneckRNN）。
        dataloader: 训练集 DataLoader。
        sampler: 训练集 LabeledSampler。
        optimizer: 优化器实例。
        criterion: 损失函数 (CrossEntropyLoss)。
        beta: 信息瓶颈权重。
        epoch: 当前 Epoch 序号 (用于 TQDM 显示)。
        alpha_min: 证据强度下限（用于范围控制）。
        alpha_max: 证据强度上限（用于范围控制）。

    Returns:
        平均样本损失；return_metrics=True 时还返回 T1/T2 训练正确率。
    """
    model.train()
    total_loss: float = 0.0
    total_samples = 0
    desc = f"Training Epoch {epoch+1}" if epoch is not None else "Training"
    
    tm = get_template_manager()
    
    cache_labels1, cache_preds1, cache_probs1 = [], [], []
    cache_labels2, cache_preds2, cache_probs2 = [], [], []
    
    with tqdm(dataloader, desc=desc, unit="batch", leave=False) as pbar:
        for batch_count, (imgs, labels) in enumerate(pbar):
            batch_size = imgs.size(0)
            labels = labels.to(DEVICE)

            # ---------- 任务一 (强度随机，符号由真实标签决定) ----------
            x1, _ = _generate_stimulus_by_label(labels, tm, sampler, alpha_min, alpha_max)
            
            logits1, h1 = model(x1)
            loss1 = criterion(logits1, labels)

            # 预测与目标计算
            pred1 = logits1.argmax(dim=1)
            target2 = _second_decision_labels(pred1, labels)

            # ---------- 任务二 (强度随机，符号由 target2 决定) ----------
            x2, _ = _generate_stimulus_by_label(target2, tm, sampler, alpha_min, alpha_max)

            if beta > 0 and isinstance(model, BottleneckRNN):
                h1_sq = h1.squeeze(0)
                z, mu, logvar = model.bottleneck(h1_sq)
                z_unsq = z.unsqueeze(0)
                logits2, _ = model(x2, z_unsq)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)
                loss2 = criterion(logits2, target2)
                loss = loss1 + loss2 + beta * kl_loss
            else:
                logits2, _ = model(x2, h1)
                loss2 = criterion(logits2, target2)
                loss = loss1 + loss2

            pred2 = logits2.argmax(dim=1)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            
            # 收集当前 batch 的预测
            probs1 = torch.softmax(logits1, dim=1)[:, 1].detach().cpu().numpy()
            probs2 = torch.softmax(logits2, dim=1)[:, 1].detach().cpu().numpy()
            cache_labels1.extend(labels.detach().cpu().numpy())
            cache_preds1.extend(pred1.detach().cpu().numpy())
            cache_probs1.extend(probs1)
            cache_labels2.extend(target2.detach().cpu().numpy())
            cache_preds2.extend(pred2.detach().cpu().numpy())
            cache_probs2.extend(probs2)
            
            # 计算当前累积指标
            acc1 = (np.array(cache_preds1) == np.array(cache_labels1)).mean()
            acc2 = (np.array(cache_preds2) == np.array(cache_labels2)).mean()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc1": f"{acc1:.4f}",
                "acc2": f"{acc2:.4f}"
            })

            # 每 50 个 Batch 分行打印详细指标
            if (batch_count + 1) % 50 == 0:
                auc1 = roc_auc_score(cache_labels1, cache_probs1)
                mcc1 = matthews_corrcoef(cache_labels1, cache_preds1)
                f1_1 = f1_score(cache_labels1, cache_preds1, zero_division=0)
                
                auc2 = roc_auc_score(cache_labels2, cache_probs2)
                mcc2 = matthews_corrcoef(cache_labels2, cache_preds2)
                f1_2 = f1_score(cache_labels2, cache_preds2, zero_division=0)
                
                tqdm.write(
                    f"\n[Epoch {epoch+1} Batch {batch_count+1}] "
                    f"T1: AUC={auc1:.3f}, MCC={mcc1:.3f}, F1={f1_1:.3f} | "
                    f"T2: AUC={auc2:.3f}, MCC={mcc2:.3f}, F1={f1_2:.3f}"
                )

    avg_loss = total_loss / total_samples if total_samples else float('inf')
    if return_metrics:
        acc1 = float((np.array(cache_preds1) == np.array(cache_labels1)).mean()) if total_samples else 0.0
        acc2 = float((np.array(cache_preds2) == np.array(cache_labels2)).mean()) if total_samples else 0.0
        return avg_loss, acc1, acc2
    return avg_loss


# ------------------------------------------------------------
# 2. 验证函数
# ------------------------------------------------------------
@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    sampler: LabeledSampler,
    criterion: nn.Module,
    beta: float = 0.0,
    epoch: Optional[int] = None,
    compute_metrics: bool = False,
    alpha_min: float = ALPHA_MIN,
    alpha_max: float = ALPHA_MAX
) -> Tuple[float, float, float, Optional[Dict[str, Any]]]:
    """
    验证集评估。T1 和 T2 的强度均在 [alpha_min, alpha_max] 内随机，不固定难度。
    """
    model.eval()
    tm = get_template_manager()
    total_loss: float = 0.0
    correct1, correct2, total = 0, 0, 0

    if compute_metrics:
        all_labels1, all_preds1, all_probs1 = [], [], []
        all_labels2, all_preds2, all_probs2 = [], [], []
    else:
        all_labels1 = all_preds1 = all_probs1 = all_labels2 = all_preds2 = all_probs2 = None

    desc = f"Validation Epoch {epoch+1}" if epoch is not None else "Validation"
    with tqdm(dataloader, desc=desc, unit="batch", leave=False) as pbar:
        for imgs, labels in pbar:
            batch_size = imgs.size(0)
            labels = labels.to(DEVICE)

            # 任务一：绝对值强度随机，符号由真实标签决定
            x1, _ = _generate_stimulus_by_label(labels, tm, sampler, alpha_min, alpha_max)
            
            logits1, h1 = model(x1)
            loss1 = criterion(logits1, labels)
            pred1 = logits1.argmax(dim=1)
            target2 = _second_decision_labels(pred1, labels)

            # 任务二：绝对值强度随机，符号由 target2 决定
            x2, _ = _generate_stimulus_by_label(target2, tm, sampler, alpha_min, alpha_max)

            if beta > 0 and isinstance(model, BottleneckRNN):
                h1_sq = h1.squeeze(0)
                z, mu, logvar = model.bottleneck(h1_sq)
                z_unsq = z.unsqueeze(0)
                logits2, _ = model(x2, z_unsq)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)
                loss2 = criterion(logits2, target2)
                loss = loss1 + loss2 + beta * kl_loss
            else:
                logits2, _ = model(x2, h1)
                loss2 = criterion(logits2, target2)
                loss = loss1 + loss2

            total_loss += loss.item() * batch_size
            pred2 = logits2.argmax(dim=1)
            correct1 += (pred1 == labels).sum().item()
            correct2 += (pred2 == target2).sum().item()
            total += labels.size(0)

            if compute_metrics:
                probs1 = torch.softmax(logits1, dim=1)[:, 1].detach().cpu().numpy()
                probs2 = torch.softmax(logits2, dim=1)[:, 1].detach().cpu().numpy()
                all_labels1.extend(labels.detach().cpu().numpy())
                all_preds1.extend(pred1.detach().cpu().numpy())
                all_probs1.extend(probs1)
                all_labels2.extend(target2.detach().cpu().numpy())
                all_preds2.extend(pred2.detach().cpu().numpy())
                all_probs2.extend(probs2)

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc1": f"{(pred1 == labels).float().mean().item():.3f}",
                "acc2": f"{(pred2 == target2).float().mean().item():.3f}"
            })

    acc1 = correct1 / total if total > 0 else 0.0
    acc2 = correct2 / total if total > 0 else 0.0
    avg_loss = total_loss / total if total > 0 else float('inf')

    metrics_dict: Optional[Dict[str, Any]] = None
    if compute_metrics and all_labels1:
        auc1 = roc_auc_score(all_labels1, all_probs1)
        mcc1 = matthews_corrcoef(all_labels1, all_preds1)
        f1_1 = f1_score(all_labels1, all_preds1, zero_division=0)
        prec1 = precision_score(all_labels1, all_preds1, zero_division=0)
        recall1 = recall_score(all_labels1, all_preds1, zero_division=0)

        auc2 = roc_auc_score(all_labels2, all_probs2)
        mcc2 = matthews_corrcoef(all_labels2, all_preds2)
        f1_2 = f1_score(all_labels2, all_preds2, zero_division=0)
        prec2 = precision_score(all_labels2, all_preds2, zero_division=0)
        recall2 = recall_score(all_labels2, all_preds2, zero_division=0)

        metrics_dict = {
            'task1': {'auc': auc1, 'mcc': mcc1, 'f1': f1_1, 'precision': prec1, 'recall': recall1},
            'task2': {'auc': auc2, 'mcc': mcc2, 'f1': f1_2, 'precision': prec2, 'recall': recall2}
        }

    return avg_loss, acc1, acc2, metrics_dict


# ------------------------------------------------------------
# 3. 早停与模型保存
# ------------------------------------------------------------
def early_stop_with_saving(
    model: nn.Module,
    epoch: int,
    warmup_epochs: int,
    current_val_loss: float,
    best_val_loss: float,
    patience: int,
    tol: float,
    weight_dir: str,
    counter: int = 0
) -> Tuple[float, int, bool]:
    if epoch < warmup_epochs:
        if current_val_loss < best_val_loss - tol:
            best_val_loss = current_val_loss
            torch.save(model.state_dict(), weight_dir)
            counter = 0
        return best_val_loss, counter, False

    if current_val_loss < best_val_loss - tol:
        best_val_loss = current_val_loss
        torch.save(model.state_dict(), weight_dir)
        counter = 0
    else:
        counter += 1

    stop_training = (counter >= patience)
    return best_val_loss, counter, stop_training


# ------------------------------------------------------------
# 行为分析辅助函数
# ------------------------------------------------------------
def _discriminability(s: np.ndarray, sigma: float) -> np.ndarray:
    """Convert signed evidence to absolute discriminability in sigma units."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return np.abs(np.asarray(s, dtype=float)) / float(sigma)


def _binned_mean(x: np.ndarray, y: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Mean y in consecutive x bins; the final bin includes its right edge."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    bins = np.asarray(bins, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have matching shapes")
    if bins.ndim != 1 or len(bins) < 2:
        raise ValueError("bins must be a one-dimensional array with at least two edges")

    means = np.full(len(bins) - 1, np.nan, dtype=float)
    for i in range(len(bins) - 1):
        if i == len(bins) - 2:
            mask = (x >= bins[i]) & (x <= bins[i + 1])
        else:
            mask = (x >= bins[i]) & (x < bins[i + 1])
        if np.any(mask):
            means[i] = np.mean(y[mask])
    return means


def collect_dual_decision_trials(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    test_sampler: LabeledSampler,
    beta: float = 0.0,
    alpha_min: float = ALPHA_MIN,
    alpha_max: float = ALPHA_MAX,
    sigma: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Run matched dual-decision trials and return trial-level behavioural records.

    Task-2 stimuli follow the original experiment contingency: a correct first
    response makes the second stimulus positive, while an incorrect first
    response makes it negative. The magnitude of Task-2 evidence is sampled
    independently. For each generated Task-2 stimulus, predictions are computed
    both with the real first-decision hidden state and with a zero hidden state,
    so the memory ablation uses exactly the same trials.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    model.eval()
    tm = get_template_manager()
    records: Dict[str, List[Any]] = {
        "s1": [], "label1": [], "response1": [], "acc1": [],
        "confidence1": [], "h1": [],
        "s2": [], "label2": [], "response2": [], "acc2": [], "p2_positive": [],
        "response2_no_memory": [], "acc2_no_memory": [], "p2_positive_no_memory": [],
    }

    with torch.no_grad():
        for imgs, labels1 in test_loader:
            batch_size = imgs.size(0)
            labels1 = labels1.to(DEVICE)

            x1, s1 = _generate_stimulus_by_label(
                labels1, tm, test_sampler, alpha_min, alpha_max
            )
            logits1, h1 = model(x1)
            response1 = logits1.argmax(dim=1)
            acc1 = response1.eq(labels1)
            labels2 = _second_decision_labels(response1, labels1)

            x2, s2 = _generate_stimulus_by_label(
                labels2, tm, test_sampler, alpha_min, alpha_max
            )

            if beta > 0 and isinstance(model, BottleneckRNN):
                h1_sq = h1.squeeze(0)
                z, _, _ = model.bottleneck(h1_sq)
                memory_state = z.unsqueeze(0)
            else:
                memory_state = h1

            logits2, _ = model(x2, memory_state)
            response2 = logits2.argmax(dim=1)
            acc2 = response2.eq(labels2)
            p2_positive = torch.softmax(logits2, dim=1)[:, 1]

            zero_state = torch.zeros_like(memory_state)
            logits2_zero, _ = model(x2, zero_state)
            response2_zero = logits2_zero.argmax(dim=1)
            acc2_zero = response2_zero.eq(labels2)
            p2_positive_zero = torch.softmax(logits2_zero, dim=1)[:, 1]

            confidence1 = torch.softmax(logits1, dim=1).max(dim=1).values
            h1_flat = h1.squeeze(0)
            if h1_flat.ndim == 1:
                h1_summary = h1_flat
            elif h1_flat.size(1) == 1:
                h1_summary = h1_flat[:, 0]
            else:
                h1_summary = torch.linalg.vector_norm(h1_flat, dim=1)

            records["s1"].extend(s1.detach().cpu().numpy().reshape(-1).tolist())
            records["label1"].extend(labels1.detach().cpu().numpy().tolist())
            records["response1"].extend(response1.detach().cpu().numpy().tolist())
            records["acc1"].extend(acc1.float().detach().cpu().numpy().tolist())
            records["confidence1"].extend(confidence1.detach().cpu().numpy().tolist())
            records["h1"].extend(h1_summary.detach().cpu().numpy().tolist())
            records["s2"].extend(s2.detach().cpu().numpy().reshape(-1).tolist())
            records["label2"].extend(labels2.detach().cpu().numpy().tolist())
            records["response2"].extend(response2.detach().cpu().numpy().tolist())
            records["acc2"].extend(acc2.float().detach().cpu().numpy().tolist())
            records["p2_positive"].extend(p2_positive.detach().cpu().numpy().tolist())
            records["response2_no_memory"].extend(response2_zero.detach().cpu().numpy().tolist())
            records["acc2_no_memory"].extend(acc2_zero.float().detach().cpu().numpy().tolist())
            records["p2_positive_no_memory"].extend(p2_positive_zero.detach().cpu().numpy().tolist())

    out = {key: np.asarray(values) for key, values in records.items()}
    out["abs_s1"] = np.abs(out["s1"].astype(float))
    out["abs_s2"] = np.abs(out["s2"].astype(float))
    out["d1"] = _discriminability(out["s1"], sigma)
    out["d2"] = _discriminability(out["s2"], sigma)
    return out


def _behavior_summary(
    records: Dict[str, np.ndarray],
    bins: np.ndarray,
    low_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute paper-oriented summary metrics from trial-level records."""
    d1 = np.asarray(records["d1"], dtype=float)
    d2 = np.asarray(records["d2"], dtype=float)
    acc1 = np.asarray(records["acc1"], dtype=float)
    acc2 = np.asarray(records["acc2"], dtype=float)
    acc2_zero = np.asarray(records["acc2_no_memory"], dtype=float)

    acc1_binned = _binned_mean(d1, acc1, bins)
    acc2_binned = _binned_mean(d2, acc2, bins)
    acc2_zero_binned = _binned_mean(d2, acc2_zero, bins)

    low1 = d1 < low_threshold
    low2 = d2 < low_threshold

    def _safe_mean(values: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        selected = values if mask is None else values[mask]
        return float(np.mean(selected)) if selected.size else float("nan")

    mean_acc1 = _safe_mean(acc1)
    mean_acc2 = _safe_mean(acc2)
    mean_acc2_zero = _safe_mean(acc2_zero)
    low_acc1 = _safe_mean(acc1, low1)
    low_acc2 = _safe_mean(acc2, low2)
    low_acc2_zero = _safe_mean(acc2_zero, low2)

    return {
        "acc1_binned": acc1_binned,
        "acc2_binned": acc2_binned,
        "acc2_no_memory_binned": acc2_zero_binned,
        "t2_minus_t1_binned": acc2_binned - acc1_binned,
        "memory_gain_binned": acc2_binned - acc2_zero_binned,
        "mean_acc1": mean_acc1,
        "mean_acc2": mean_acc2,
        "mean_acc2_no_memory": mean_acc2_zero,
        "t2_minus_t1": mean_acc2 - mean_acc1,
        "memory_gain": mean_acc2 - mean_acc2_zero,
        "low_acc1": low_acc1,
        "low_acc2": low_acc2,
        "low_acc2_no_memory": low_acc2_zero,
        "low_t2_minus_t1": low_acc2 - low_acc1,
        "low_memory_gain": low_acc2 - low_acc2_zero,
    }


def _binned_2d_mean(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    x_bins: np.ndarray,
    y_bins: np.ndarray,
) -> np.ndarray:
    """Mean values in a two-dimensional grid of x/y bins."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full((len(x_bins) - 1, len(y_bins) - 1), np.nan, dtype=float)
    for i in range(len(x_bins) - 1):
        x_mask = (x >= x_bins[i]) & (x <= x_bins[i + 1] if i == len(x_bins) - 2 else x < x_bins[i + 1])
        for j in range(len(y_bins) - 1):
            y_mask = (y >= y_bins[j]) & (y <= y_bins[j + 1] if j == len(y_bins) - 2 else y < y_bins[j + 1])
            mask = x_mask & y_mask
            if np.any(mask):
                out[i, j] = np.mean(values[mask])
    return out


def _write_trial_csv(records: Dict[str, np.ndarray], path: str) -> None:
    """Write the collected dual-decision trials to a plain CSV file."""
    columns = [
        "s1", "abs_s1", "d1", "label1", "response1", "acc1", "confidence1", "h1",
        "s2", "abs_s2", "d2", "label2", "response2", "acc2", "p2_positive",
        "response2_no_memory", "acc2_no_memory", "p2_positive_no_memory",
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n_rows = len(records["s1"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for i in range(n_rows):
            writer.writerow([records[col][i] for col in columns])


# ------------------------------------------------------------
# 4. 测试集评估与绘图
# ------------------------------------------------------------
def evaluate_and_plot(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    test_sampler: LabeledSampler,
    beta: float = 0.0,
    title_suffix: str = "",
    save_name: str = "eval.png",
    alpha_min: float = ALPHA_MIN,
    alpha_max: float = ALPHA_MAX,
    n_bins: int = 6,
    sigma: Optional[float] = None,
) -> Tuple[List[float], List[float], List[float]]:
    """Evaluate the sequential model with diagnostics aligned to the paper.

    The main accuracy plot uses each decision's own discriminability in sigma
    units. Additional outputs test whether carrying the first-decision hidden
    state changes second-decision behaviour on the exact same generated trials.
    """
    if sigma is None:
        max_abs = max(abs(float(alpha_min)), abs(float(alpha_max)))
        sigma = max_abs / 2.0 if max_abs > 0 else 1.0
        print(f"[评估提示] 未显式传入 sigma，按主实验范围推断 sigma={sigma:.4f}")
    sigma = float(np.asarray(sigma).reshape(()))
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    records = collect_dual_decision_trials(
        model=model,
        test_loader=test_loader,
        test_sampler=test_sampler,
        beta=beta,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        sigma=sigma,
    )

    # Lisi et al. Fig. 1B averages performance over six equally-spaced
    # discriminability bins. The main experiment samples up to 2 sigma.
    d_bins = np.linspace(0.0, 2.0, n_bins + 1)
    d_centers = (d_bins[:-1] + d_bins[1:]) / 2.0
    summary = _behavior_summary(records, bins=d_bins, low_threshold=0.5)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.splitext(save_name)[0]

    # --------------------------------------------------------
    # Figure 1-like: accuracy vs matched discriminability
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(d_centers, summary["acc1_binned"], "o-", label="Decision 1")
    ax.plot(d_centers, summary["acc2_binned"], "s-", label="Decision 2 (RNN memory)")
    ax.plot(
        d_centers,
        summary["acc2_no_memory_binned"],
        "^--",
        label="Decision 2 (h1 = 0)",
    )
    ax.axhline(0.5, linestyle=":", linewidth=1)
    ax.set_xlabel("Discriminability |s| / sigma")
    ax.set_ylabel("Proportion correct")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.45, 1.02)
    ax.set_title(f"Dual-decision accuracy {title_suffix}")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    main_plot_path = os.path.join(FIGURES_DIR, save_name)
    fig.savefig(main_plot_path, dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # Figure 2-like: T2 accuracy surface over d1 x d2
    # --------------------------------------------------------
    surface_memory = _binned_2d_mean(
        records["d1"], records["d2"], records["acc2"], d_bins, d_bins
    )
    surface_zero = _binned_2d_mean(
        records["d1"], records["d2"], records["acc2_no_memory"], d_bins, d_bins
    )
    memory_gain_surface = surface_memory - surface_zero

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(
        surface_memory.T,
        origin="lower",
        extent=[0, 2, 0, 2],
        aspect="auto",
        vmin=0.5,
        vmax=1.0,
    )
    ax.set_xlabel("First-decision discriminability d1")
    ax.set_ylabel("Second-decision discriminability d2")
    ax.set_title("Decision-2 accuracy with RNN memory")
    fig.colorbar(im, ax=ax, label="P(correct2)")
    fig.tight_layout()
    surface_path = os.path.join(FIGURES_DIR, f"{stem}_t2_accuracy_surface.png")
    fig.savefig(surface_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    finite_gain = np.abs(memory_gain_surface[np.isfinite(memory_gain_surface)])
    gain_limit = max(0.05, float(np.max(finite_gain)) if finite_gain.size else 0.05)
    im = ax.imshow(
        memory_gain_surface.T,
        origin="lower",
        extent=[0, 2, 0, 2],
        aspect="auto",
        vmin=-gain_limit,
        vmax=gain_limit,
        cmap="coolwarm",
    )
    ax.set_xlabel("First-decision discriminability d1")
    ax.set_ylabel("Second-decision discriminability d2")
    ax.set_title("Memory gain: P(correct2 | h1) - P(correct2 | h1=0)")
    fig.colorbar(im, ax=ax, label="Accuracy gain")
    fig.tight_layout()
    gain_surface_path = os.path.join(FIGURES_DIR, f"{stem}_memory_gain_surface.png")
    fig.savefig(gain_surface_path, dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # Criterion-shift diagnostic: T2 choice curves by d1
    # --------------------------------------------------------
    signed_d2 = records["s2"].astype(float) / sigma
    signed_bins = np.linspace(-2.0, 2.0, 17)
    signed_centers = (signed_bins[:-1] + signed_bins[1:]) / 2.0
    positive2 = (records["response2"].astype(int) == 1).astype(float)
    positive2_zero = (records["response2_no_memory"].astype(int) == 1).astype(float)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    d1_groups = [
        (0.0, 2.0 / 3.0, "low d1"),
        (2.0 / 3.0, 4.0 / 3.0, "mid d1"),
        (4.0 / 3.0, 2.0 + 1e-9, "high d1"),
    ]
    for lower, upper, label in d1_groups:
        mask = (records["d1"] >= lower) & (records["d1"] < upper)
        curve = _binned_mean(signed_d2[mask], positive2[mask], signed_bins)
        ax.plot(signed_centers, curve, "o-", label=label)

    zero_curve = _binned_mean(signed_d2, positive2_zero, signed_bins)
    ax.plot(signed_centers, zero_curve, "k--", linewidth=1.5, label="h1=0 baseline")
    ax.axhline(0.5, linestyle=":", linewidth=1)
    ax.axvline(0.0, linestyle=":", linewidth=1)
    ax.set_xlabel("Signed second evidence s2 / sigma")
    ax.set_ylabel("P(response2 = positive)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Second-choice psychometric curves by first-decision difficulty")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    choice_path = os.path.join(FIGURES_DIR, f"{stem}_second_choice_psychometric.png")
    fig.savefig(choice_path, dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # Trial-level output and concise behavioural summary
    # --------------------------------------------------------
    trial_csv_path = os.path.join(RESULTS_DIR, f"{stem}_trials.csv")
    trial_df = build_trial_dataframe(records, seed=SEED)
    trial_df.to_csv(trial_csv_path, index=False)

    binned_csv_path = os.path.join(RESULTS_DIR, f"{stem}_binned.csv")
    binned_df = build_binned_dataframe(
        records=records, bins=d_bins, summary=summary, seed=SEED
    )
    binned_df.to_csv(binned_csv_path, index=False)

    summary_path = os.path.join(RESULTS_DIR, f"{stem}_summary.txt")
    paper_like_overall = summary["t2_minus_t1"] > 0
    paper_like_low = summary["low_t2_minus_t1"] > 0
    memory_helped_low = summary["low_memory_gain"] > 0
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Dual-decision RNN behavioural summary\n")
        f.write(f"sigma = {sigma:.6f}\n")
        f.write(f"n_trials = {len(records['s1'])}\n")
        f.write(f"Decision 1 accuracy = {summary['mean_acc1']:.4f}\n")
        f.write(f"Decision 2 accuracy (memory) = {summary['mean_acc2']:.4f}\n")
        f.write(f"Decision 2 accuracy (h1=0) = {summary['mean_acc2_no_memory']:.4f}\n")
        f.write(f"Decision 2 - Decision 1 = {summary['t2_minus_t1']:+.4f}\n")
        f.write(f"Memory gain overall = {summary['memory_gain']:+.4f}\n")
        f.write("\nLow-discriminability region (<0.5 sigma):\n")
        f.write(f"Decision 1 accuracy = {summary['low_acc1']:.4f}\n")
        f.write(f"Decision 2 accuracy (memory) = {summary['low_acc2']:.4f}\n")
        f.write(f"Decision 2 accuracy (h1=0) = {summary['low_acc2_no_memory']:.4f}\n")
        f.write(f"Decision 2 - Decision 1 = {summary['low_t2_minus_t1']:+.4f}\n")
        f.write(f"Memory gain low d2 = {summary['low_memory_gain']:+.4f}\n")
        f.write("\nQualitative checks (diagnostic only, not forced):\n")
        f.write(f"T2 > T1 overall: {paper_like_overall}\n")
        f.write(f"T2 > T1 at low discriminability: {paper_like_low}\n")
        f.write(f"h1 improves T2 at low d2: {memory_helped_low}\n")

    print("\n===== Dual-decision behavioural evaluation =====")
    print(f"Decision 1 accuracy:            {summary['mean_acc1']:.4f}")
    print(f"Decision 2 accuracy (memory):   {summary['mean_acc2']:.4f}")
    print(f"Decision 2 accuracy (h1=0):     {summary['mean_acc2_no_memory']:.4f}")
    print(f"T2 - T1 overall:                {summary['t2_minus_t1']:+.4f}")
    print(f"Memory gain overall:            {summary['memory_gain']:+.4f}")
    print(f"T2 - T1 at d<0.5 sigma:         {summary['low_t2_minus_t1']:+.4f}")
    print(f"Memory gain at d2<0.5 sigma:    {summary['low_memory_gain']:+.4f}")
    print(f"主准确率图: {main_plot_path}")
    print(f"T2 二维准确率: {surface_path}")
    print(f"记忆增益二维图: {gain_surface_path}")
    print(f"T2 选择心理物理曲线: {choice_path}")
    print(f"逐试次数据: {trial_csv_path}")
    print(f"绘图分箱数据: {binned_csv_path}")
    print(f"摘要: {summary_path}")

    # Preserve the historical return shape for callers that may use it.
    return (
        d_centers.tolist(),
        summary["acc1_binned"].tolist(),
        summary["acc2_binned"].tolist(),
    )


# ------------------------------------------------------------
# 5. 完整训练流程 (整合)
# ------------------------------------------------------------
def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    train_sampler: LabeledSampler,
    val_sampler: LabeledSampler,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    beta: float = 0.0,
    patience: int = PATIENCE,
    tolerance: float = TOLERANCE,
    warmup_epochs: int = 5,
    weight_dir: str = "best_model.pth",
    alpha_min: float = ALPHA_MIN,
    alpha_max: float = ALPHA_MAX,
    history_prefix: Optional[str] = None,
    results_dir: str = RESULTS_DIR,
    figures_dir: str = FIGURES_DIR
) -> Tuple[nn.Module, List[float], List[float], List[float], List[float]]:
    """
    完整训练函数：包含训练、验证、早停和最佳模型保存。
    
    Args:
        alpha_min: 证据强度下限，传递给训练和验证。
        alpha_max: 证据强度上限，传递给训练和验证。
        history_prefix: 曲线/CSV 文件前缀；默认使用权重文件名（去掉 _best）。
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.to(DEVICE)

    train_losses: List[float] = []
    val_losses: List[float] = []
    val_acc1_list: List[float] = []
    val_acc2_list: List[float] = []

    best_val_loss = float('inf')
    counter = 0
    stop = False
    history = []
    if history_prefix is None:
        history_prefix = os.path.splitext(os.path.basename(weight_dir))[0]
        if history_prefix.endswith('_best'):
            history_prefix = history_prefix[:-5]
    history_title = f'RNN dual-decision learning | seed {SEED} | beta={beta:g}'
    os.makedirs(os.path.dirname(os.path.abspath(weight_dir)), exist_ok=True)

    for epoch in range(epochs):
        train_loss, train_acc1, train_acc2 = train_one_epoch(
            model, train_loader, train_sampler, optimizer, criterion, beta, epoch=epoch,
            alpha_min=alpha_min, alpha_max=alpha_max, return_metrics=True
        )
        val_loss, acc1, acc2, _ = validate(
            model, val_loader, val_sampler, criterion, beta, epoch=epoch, compute_metrics=True,
            alpha_min=alpha_min, alpha_max=alpha_max
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_acc1_list.append(acc1)
        val_acc2_list.append(acc2)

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
            'train_acc1': train_acc1, 'train_acc2': train_acc2,
            'val_acc1': acc1, 'val_acc2': acc2,
            'best_val_loss': best_val_loss, 'patience_counter': counter,
            'is_best_checkpoint': best_val_loss < previous_best,
        })
        save_training_history(history, results_dir, figures_dir, history_prefix,
                              history_title, plot=False)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | T1 Acc: {acc1:.3f} | T2 Acc: {acc2:.3f} | Best Val: {best_val_loss:.4f} | Patience: {counter}/{patience}")

        if stop:
            print(f"早停触发，训练在第 {epoch+1} 个 Epoch 后停止。")
            break

    if history:
        csv_path, figure_path = save_training_history(
            history, results_dir, figures_dir, history_prefix, history_title)
        print(f'Training history: {csv_path}\nLearning curves: {figure_path}')

    if os.path.exists(weight_dir):
        model.load_state_dict(torch.load(weight_dir, map_location=DEVICE))
        print(f"已加载最佳模型权重: {weight_dir} (Val Loss: {best_val_loss:.4f})")
    else:
        print("警告：未找到模型权重文件，将使用最终模型。")

    return model, train_losses, val_losses, val_acc1_list, val_acc2_list
