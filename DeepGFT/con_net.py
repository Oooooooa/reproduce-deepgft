'''
数据预处理：过滤低表达基因、标准化、对数处理、挑选SVGs
构建邻域网络：利用空间信息构建邻域网络
构建基因共表达网络：计算皮尔逊相关系数（手动选择阈值）
'''

import pandas as pd
import numpy as np
import scanpy as sc

def data_preprocessing(adata, log_transform=True, find_svg=True):
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    # filter_genes默认返回过滤后的视图，直接赋值会丢失原始数据引用
    # library size归一化/CPM标准化
    sc.pp.normalize_total(adata, target_sum=1e6)
    # 不赋值，normalize_total默认返回None
    if log_transform:
        sc.pp.log1p(adata)
    if find_svg:
        # 保留原始计数
        pp_X = adata.X.copy()


    return adata





