"""构建一个四层的自编码器，包括两个GATv2Conv层和两个线性层，堆叠多个多头图注意力层构建一个GAT模型"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


class GraphAttentionAutoencoder(nn.Module):
    """
    双输入图注意力自编码器
    编码器：两个GATv2Conv层分别处理两个特征 + 线性层连接
    解码器：两个GATv2Conv层分别重构特征 + 线性层连接得到重构信号
    """

    def __init__(self, num_features, hidden_dim,
                 embedding_dim, num_heads=8, dropout=0.1):
        """
        初始化双输入图注意力自编码器
        参数:
        - num_features: 第一个输入特征维度
        - hidden_dim: 隐藏层维度
        - embedding_dim: 嵌入维度
        - num_heads: 注意力头数
        - dropout: Dropout率
        """
        super(GraphAttentionAutoencoder, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_features = num_features
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim

        # ====================编码器部分====================

        # 第一层：两个GATv2Conv层分别处理同一个特征矩阵，但是用不同的图结构
        self.enc_gat1 = GATv2Conv(num_features, hidden_dim,
                                 heads=num_heads, concat=False, dropout=dropout)
        self.enc_gat2 = GATv2Conv(num_features, hidden_dim,
                                  heads=num_heads, concat=False, dropout=dropout)
        # 第二层：线性层，连接两个GAT层的输出
        combined_hidden_dim = 2 * hidden_dim
        self.enc_linear = nn.Linear(combined_hidden_dim, embedding_dim)


        # =====================解码器部分====================
        # 第一层：两个GATv2Conv层分别重构特征，但使用不同的图结构
        self.dec_gat1 = GATv2Conv(embedding_dim, hidden_dim,
                                 heads=num_heads, concat=False, dropout=dropout)
        self.dec_gat2 = GATv2Conv(embedding_dim, hidden_dim,
                                  heads=num_heads, concat=False, dropout=dropout)
        # 第二层：线性层，连接两个GAT层的输出并重构信号矩阵
        combined_output_dim = 2 * hidden_dim
        self.dec_linear = nn.Linear(combined_output_dim, num_features)

        # 激活函数和Dropout
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(dropout)

        # 批归一化层-减少内部协变量偏移，保持数据在合理范围内，缓解梯度消失-在全连接层之后，激活函数之前
        self.enc_bn1 = nn.BatchNorm1d(hidden_dim)
        self.enc_bn2 = nn.BatchNorm1d(hidden_dim)
        self.dec_bn1 = nn.BatchNorm1d(hidden_dim)
        self.dec_bn2 = nn.BatchNorm1d(hidden_dim)
        self.enc_linear_bn = nn.BatchNorm1d(embedding_dim)


    def encode(self, x, edge_index1, edge_index2):
        """
        编码器：使用两个不同的图结构对同一个特征矩阵进行编码
        :param x: 输入特征矩阵
        :param edge_index1: 第一个图结构的边索引 [2, num_edges1]（每一列代表一条边）
        :param edge_index2: 第一个图结构的边索引 [2, num_edges2]
        :return: 低维嵌入
        """
        # 使用两个不同的图结构处理同一个特征矩阵
        # 第一个图结构处理
        h1 = self.enc_gat1(x, edge_index1)
        h1 = self.enc_bn1(h1)
        h1 = self.activation(h1)
        h1 = self.dropout(h1)

        # 第二个图结构处理
        h2 = self.enc_gat2(x, edge_index2)
        h2 = self.enc_bn2(h2)
        h2 = self.activation(h2)
        h2 = self.dropout(h2)

        # 连接两个图结构的处理结果
        h_combined = torch.cat([h1, h2], dim=1)  # [num_nodes, 2 * hidden_dim]

        # 编码器第二层：线性层，生成低维嵌入
        z = self.enc_linear(h_combined)
        z = self.enc_linear_bn(z)
        z = self.activation(z)

        return z

    def decode(self, z, edge_index1, edge_index2):
        """
        解码器：从低维嵌入重构原始特征矩阵
        :param z: 低维嵌入
        :param egde_index1: 第一个图结构的边索引 [2, num_edges1]
        :param edge_index2: 第二个图结构的边索引 [2, num_edges2]
        :return: x_recon 重构的特征矩阵
        """
        # 使用两个不同的图结构重构特征
        # 第一个图结构重构
        h1_recon = self.dec_gat1(z, edge_index1)
        h1_recon = self.dec_bn1(h1_recon)
        h1_recon = self.activation(h1_recon)
        h1_recon = self.dropout(h1_recon)

        # 第二个图结构重构
        h2_recon = self.dec_gat2(z, edge_index2)
        h2_recon = self.dec_bn2(h2_recon)
        h2_recon = self.activation(h2_recon)
        h2_recon = self.dropout(h2_recon)

        # 连接两个重构的特征
        h_combined_recon = torch.cat([h1_recon, h2_recon], dim=1)

        # 解码器第二层：线性层，生成最终重构信号
        x_recon = self.dec_linear(h_combined_recon)

        return x_recon







