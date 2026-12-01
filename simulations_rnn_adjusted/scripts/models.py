#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型定义：
- SimpleRNN: 无瓶颈，直接传递隐藏状态
- BottleneckRNN: 在 h1 后加入 β-VAE 瓶颈，限制信息传递
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from experiment_settings import INPUT_SIZE, HIDDEN_SIZE, NUM_CLASSES

class SimpleRNN(nn.Module):
    """无瓶颈的基准 RNN，顺序处理"""
    def __init__(self, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, num_classes=NUM_CLASSES):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        # 编码层（降维）
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU()
        )
        # 单层 GRU
        self.gru = nn.GRU(input_size=64, hidden_size=hidden_size, batch_first=True)
        # 分类头
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x, hidden=None):
        """
        处理单步输入（顺序决策）
        
        参数:
            x: (batch, input_size) 刺激向量
            hidden: (1, batch, hidden_size) 或 None，初始隐藏状态
        
        返回:
            logits: (batch, num_classes) 类别预测
            new_hidden: (1, batch, hidden_size) 更新后的隐藏状态
        """
        batch_size = x.size(0)
        # 编码
        f = self.encoder(x).unsqueeze(1)  # (batch, 1, 64)
        # 初始隐藏状态
        if hidden is None:
            hidden = torch.zeros(1, batch_size, self.hidden_size, device=x.device)
        # GRU 前向
        out, new_hidden = self.gru(f, hidden)
        # 分类
        logits = self.fc(out.squeeze(1))
        return logits, new_hidden


class BottleneckRNN(SimpleRNN):
    """在任务一之后加入 β-VAE 信息瓶颈"""
    def __init__(self, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, num_classes=NUM_CLASSES):
        super(BottleneckRNN, self).__init__(input_size, hidden_size, num_classes)
        # VAE 编码器：从隐藏状态到 mu, logvar
        self.fc_mu = nn.Linear(hidden_size, hidden_size)
        self.fc_logvar = nn.Linear(hidden_size, hidden_size)

    def reparameterize(self, mu, logvar):
        """重参数化采样"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def bottleneck(self, h):
        """
        对隐藏状态应用 VAE 瓶颈压缩
        
        参数:
            h: (batch, hidden_size) 任务一的隐藏状态
        
        返回:
            z: (batch, hidden_size) 压缩后的潜在向量
            mu: (batch, hidden_size)
            logvar: (batch, hidden_size)
        """
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def forward(self, x, hidden=None):
        """
        与 SimpleRNN 相同，返回原始隐藏状态（未压缩）
        瓶颈在外部通过 bottleneck() 方法调用
        """
        return super().forward(x, hidden)