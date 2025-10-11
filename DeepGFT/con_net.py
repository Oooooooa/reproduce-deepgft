'''
数据预处理：过滤低表达基因、标准化、对数处理、挑选SVGs
构建邻域网络：利用空间信息构建邻域网络
构建基因共表达网络：计算皮尔逊相关系数（手动选择阈值）
'''


import pandas as pd
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq
import matplotlib.pyplot as plt
import  json
from PIL import Image
import os

# 导入DLPFC数据集，查看多源异构数据内容
DLPFC_path = 'D:\\SRT\\datasets\\DLPFC\\151676'
sampli_id = ['151507', '151508', '151509', '151510', '151669', '151670', '151671', '151672',
             '151673', '151674', '151675', '151676']
# 读取表达矩阵

# 方法一：sc.read_10x_h5()输入路径和feature_matrix，函数只能读取路径下的feature_matrix，需要手动地将空间坐标和图像信息存入adata中
# 方法二：sc.read_visium()输入路径和feature_matrix，函数会自动读取路径下的spatial中的position和image，构成一个AnnData对象

# adata = sc.read_visium(DLPFC_path, count_file='filtered_feature_bc_matrix.h5')
# 表达矩阵储存在adata.X中
# 空间坐标储存在adata.obsm['spatial']中
# 图像信息储存在adata.uns['spatial']中  adata.uns['spatial'].keys()中通常有images、scalefactor





def data_preprocessing(adata, log_transform=True, svg = 'moranI', num=3000):
    adata = adata.copy()
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    # filter_genes默认返回过滤后的视图，inplace=True
    # library size归一化/CPM标准化
    sc.pp.normalize_total(adata, target_sum=1e6)
    # 不赋值，normalize_total默认返回None
    if log_transform:
        sc.pp.log1p(adata)
    if svg == 'moranI':
        # 保留原始计数到adata对象中
        # adata.raw = adata  # 或者adata.layers['counts'] = adata.X.copy()
        # 最常用的方法moran'I空间自相关  但是要下载库squidpy

        # 构建空间邻域图
        sq.gr.spatial_neighbors(adata, coord_type='generic', n_neighs=6)

        # 这里对全部基因进行检查
        sq.gr.spatial_autocorr(
            adata,
            mode='moran',  # 使用'moran'指数
            n_perms=100,  # 随即置换的次数，每次随机打乱基因表达在空间点上的位置
            n_jobs=4,  # 并行计算
        )
        moran_results = adata.uns['moranI']
        # 选取前3000个SVG，按z-score绝对值排序
        top_genes = moran_results.reindex(moran_results['z_score'].abs().sort_values(ascending=False).index).head(num)
        adata_svg = adata[:, top_genes].copy()

    return adata_svg


# 利用空间信息构建邻域网络
from sklearn.neighbors import kneighbors_graph

def build_spatial_network(adata, n_neighbor=6, metric='euclidean'):
    """基于空间位置构建细胞邻域网络"""
    spatial_cor = adata.obsm['spatial']

    # 使用sklearn的KNN构建邻接矩阵
    knn_adjacency = kneighbors_graph(
        spatial_cor,
        n_neighbors=n_neighbor,
        metric=metric,
        mode='connectivity',
        include_self=False   # 不包括自连接
    )
    knn_adjacency = knn_adjacency.maximum(knn_adjacency.T)
    # 保存到anndata对象中
    # adata.obsp['spatial_connectivities'] = knn_adjacency
    # adata.uns['spatial_neighbors'] = {
    #     'connectivities_key': 'spatial_connectivities',
    #     'params': {'n_neighbors': n_neighbor, 'metric': metric}
    # }
    return knn_adjacency



def build_gene_coexpression_network(adata, threshold=0.5, method='pearson'):
    """设置阈值，基于皮尔逊相关系数构建基因共表达网络"""
    expression_matrix = adata.X
    # 如果是稀疏矩阵，转换为稠密矩阵
    if sp.issparse(expression_matrix):
        expression_matrix = expression_matrix.toarray()
    expression_matrix = expression_matrix.T  # 基因×细胞

    n_genes = expression_matrix.shape[0]
    gene_names = adata.var_names
    # 计算皮尔逊相关系数矩阵
    corr_matrix = np.corrcoef(expression_matrix)
    # 一：应用阈值，创建稀疏的邻接矩阵
    gene_adjacency = (np.abs(corr_matrix) > threshold).astype(int)
    np.fill_diagonal(gene_adjacency, 0)  # 移除自连接

    # 转换为稀疏矩阵节省内存
    gene_adjacency_sparse = sp.csr_matrix(gene_adjacency)

    # 保存到anndata对象中
    # adata.uns['gene_coexpression_network'] = {
    #     'adjacency': gene_adjacency_sparse,
    #     'correlation_matrix': corr_matrix,
    #     'threshold': threshold,
    #     'gene_names': gene_names.tolist()
    # }

    return gene_adjacency_sparse



from sklearn.ensemble import IsolationForest
def louvain_clustering(adata, n_pcs=50, resolution=1.0):
    """PCA降维、louvain算法初始聚类构建预聚类邻居网络、isolation forest删除距离较长的边"""
    # 检查数据是否已经标准化
    if 'log1p' not in adata.uns:
        # 执行标准化处理
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    sc.pp.pca(adata, n_comps=n_pcs)
    # adata.obsm['X_pca']存储了每个细胞在pca空间中的坐标

    # 基于louvain聚类构建邻域图——louvain聚类是一种专门用于图的聚类算法
    sc.pp.neighbors(adata, n_pcs=n_pcs, n_neighbors=20)
    sc.tl.louvain(adata, resolution=resolution, key_added='louvain_clusters')

    return adata



def pre_clustering_neighbor_net(adata):
    """基于Louvain聚类结果构建细胞网络——默认将全部细胞分配到簇"""
    cluster_labels = adata.obs['louvain_clusters'].values
    n_cells = adata.n_obs
    # 初始化全零矩阵
    cluster_adjacency = np.zeros(n_cells, n_cells)
    unique_clusters = np.unique(cluster_labels)
    for cluster in unique_clusters:
        cluster_indices = np.where(cluster_labels == cluster)[0]
        # 同一个簇内的细胞对之间创建连接
        for i in range(len(cluster_indices)):
            for j in range(i+1, len(cluster_indices)):
                cell_i = cluster_indices[i]
                cell_j = cluster_indices[j]
                cluster_adjacency[cell_i, cell_j] = 1
                cluster_adjacency[cell_j, cell_i] = 1

    # 转换为稀疏矩阵
    cluster_adjacency = sp.csr_matrix(cluster_adjacency)
    return cluster_adjacency



def isolation_forest_network(adata, cluster_adjacency, contamination=0.1):
    """使用孤立森林算法对网络进行剪枝"""
    # 获取空间坐标
    spatial_cor = adata.obsm['spatial']

    # 计算每个细胞到簇内所有邻居的距离特征
    # 将邻接矩阵转换成coo格式以便迭代
    adjacency_coo = sp.coo_matrix(cluster_adjacency)
    '''
    矩阵的非零元素通过三个数组表示：
    行索引row
    列索引col
    值data
    '''

    # 为每个细胞收集特征
    cell_features = []
    cell_indices = []

    for cell_idx in range(adata.n_obs):
        neighbor_indices = adjacency_coo.col[adjacency_coo == cell_idx]
        # 定位cell_idx，从.col中提取列索引
        if len(neighbor_indices) > 0:
            distances = []
            for idx in neighbor_indices:
                # 计算欧氏距离/L2范数
                dist = np.linalg.norm(spatial_cor[cell_idx] - spatial_cor[idx])
                distances.append(dist)

            # 计算距离统计量作为特征
            features = [
                np.mean(distances),  # 平均距离
                np.std(distances),  # 距离标准差
                np.max(distances),  # 最大距离
                np.min(distances),  # 最小距离
                len(distances)  # 同簇邻居数量
            ]
            cell_features.append(features)
            cell_indices.append(cell_idx)

    cell_features = np.array(cell_features)


    # 使用孤立森林检测异常数据
    """异常点通常位于树的浅层，正常点需要更多的分割才能被隔离"""

    iso_forest = IsolationForest(
        contamination=contamination,  # 预期异常值比例
        random_state=42,
        n_estimators=100   # 树的数量
    )
    # 预测异常值（-1表示异常，1表示正常）
    outlier_labels = iso_forest.fit_predict(cell_features)

    # 识别异常细胞
    outlier_cell_indices = [cell_indices[i] for i in range(len(cell_indices)) if outlier_labels[i] == -1]

    # 从网络中删除异常细胞的所有连接
    pruned_adjacency = cluster_adjacency.copy()
    for cell_idx in outlier_cell_indices:
        # 找到该细胞的所有边并删除
        neighbors = adjacency_coo.col[adjacency_coo.row == cell_idx]
        for neighbor_idx in neighbors:
            pruned_adjacency[cell_idx, neighbor_idx] = 0
            pruned_adjacency[neighbor_idx, cell_idx] = 0

    # 确保矩阵保持稀疏格式
    pruned_adjacency.eliminate_zeros()

    # 保存异常细胞信息到anndata对象
    adata.obs['is_network_outlier'] = False
    adata.obs.loc[adata.obs.index[outlier_cell_indices], 'is_network_outlier'] = True

    return pruned_adjacency, outlier_cell_indices




