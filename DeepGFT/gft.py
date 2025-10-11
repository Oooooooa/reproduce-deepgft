"""基于邻居网络和基因共表达网络对基因表达矩阵进行图傅里叶变换"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from skimage.restoration.uft import laplacian


# scipy.sparse.linalg是专门用于稀疏矩阵线性代数运算模块



def gft_and_lowpass_filter(adata, adjacency, k=None,alpha=1.0, n_components=None):
    """对基因表达数据进行图傅里叶变换——adjacency是稀疏矩阵"""
    '''
    参数:
    - k: 保留的低频成分数量
    - alpha: 超参数，控制滤波强度
    - n_components: 要计算的特征向量数量
    '''

    n_genes = adjacency.shape[0]
    # 1、构建稀疏归一化图拉普拉斯矩阵
    degrees = np.array(adjacency.sum(axis=1)).flatten()
    # 拉普拉斯矩阵
    sqrt_degree_inv = sp.diags(1.0 / np.sqrt(degrees))
    temp_matrix = sqrt_degree_inv @ adjacency @ sqrt_degree_inv
    normalized_laplacian = sp.eye(n_genes) - temp_matrix

    # 2、稀疏特征分解
    if n_components is None:
        n_components = min(500, n_genes - 1)
    n_components = min(n_components, n_genes - 1)

    # 稀疏特征分解
    eigenvalues, eigenvectors = eigsh(
        normalized_laplacian,
        k=n_components,
        which='SM',
        # 'SM'最小幅度-在图信号处理中，小特征值对应低频分量（包含全局空间模式），高频分量通常包含噪声
        # 对于归一化拉普拉斯矩阵，'SM'给出从0开始的最小特征值
        maxiter=3000,
        tol=1e-6
    )

    # 确保结果是实数并按特征值排序
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)
    sort_indices = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort_indices]
    eigenvectors = eigenvectors[:, sort_indices]

    # 3、构建滤波器矩阵
    if k is None:
        # 如果没有指定k，则保留能量占总能量90%的成分
        cumulative_energy = np.cumsum(eigenvalues) / np.sum(eigenvalues)
        k = np.argmax(cumulative_energy >= 0.9) + 1
        k = min(k, len(eigenvalues))

    # 滤波器元素: 1 / (1 + alpha * eigenvalue)
    filter_diagonal = np.zeros(len(eigenvalues))
    for i in range(len(eigenvalues)):
        if i < k:
            # 保留前k个低频成分
            filter_diagonal[i] = 1.0 / (1.0 + alpha * eigenvalues[i])
        else:
            # 将后几个元素置为0，完全移除高频成分
            filter_diagonal[i] = 0.0

    filter_matrix = np.diag(filter_diagonal)

    # 4、图傅里叶变换
    if sp.issparse(adata.X):  # 原始数据中adata.X是稀疏的
        gene_expression = adata.X.T
        n_cells = gene_expression.shape[1]
        gft_coefficients = np.zeros((len(eigenvalues), n_cells))

        # 分批处理稀疏表达矩阵
        batch_size = 1000
        n_batches = (n_cells + batch_size -1) // batch_size
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, n_cells)
            batch_expression = gene_expression[:, start_idx:end_idx]  # 单批次的细胞数
            if sp.issparse(batch_expression):
                batch_expression = batch_expression.toarray()
                # 图傅里叶变换系数
            gft_coefficients[:, start_idx:end_idx] = eigenvectors.T @ batch_expression

    else:
        gene_expression = adata.X.T
        n_cells = gene_expression.shape[1]
        gft_coefficients = eigenvectors.T @ gene_expression

    # 5、应用滤波器
    filtered_coefficients = filter_matrix @ gft_coefficients
    filtered_coefficients = filtered_coefficients.T

    # 6、图傅里叶逆变换
    """编码解码之后再进行图傅里叶逆变换"""


    return filtered_coefficients, eigenvalues, eigenvectors, filter_matrix





"""选择最优alpha参数"""

def adaptive_diagonal_filter(adata, gene_adjacency, energy_threshold=0.9, alpha_range=None, n_components=None):
    """
    自适应对角滤波器，自动选择参数

    参数:
    - adata: AnnData对象
    - gene_adjacency: 基因共表达邻接矩阵
    - energy_threshold: 能量保留阈值
    - alpha_range: alpha参数范围，用于寻找最优值
    - n_components: 特征向量数量

    返回:
    - optimal_result: 最优滤波结果
    - parameter_sweep: 参数扫描结果
    """

    if alpha_range is None:
        alpha_range = [0.1, 0.5, 1.0, 2.0, 5.0]

    # 首先计算特征值，用于确定k
    n_genes = gene_adjacency.shape[0]

    if not sp.issparse(gene_adjacency):
        gene_adjacency = sp.csr_matrix(gene_adjacency)

    degrees = np.array(gene_adjacency.sum(axis=1)).flatten()
    degrees[degrees == 0] = 1

    sqrt_degree_inv_data = 1.0 / np.sqrt(degrees)
    sqrt_degree_inv = sp.diags(sqrt_degree_inv_data)

    temp_matrix = sqrt_degree_inv @ gene_adjacency @ sqrt_degree_inv
    normalized_laplacian = sp.eye(n_genes) - temp_matrix

    if n_components is None:
        n_components = min(500, n_genes - 1)
    n_components = min(n_components, n_genes - 1)

    eigenvalues, _ = eigsh(
        normalized_laplacian,
        k=n_components,
        which='SM',
        maxiter=3000,
        tol=1e-6
    )

    eigenvalues = np.real(eigenvalues)
    eigenvalues.sort()

    # 确定保留的低频成分数量k
    cumulative_energy = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    k = np.argmax(cumulative_energy >= energy_threshold) + 1
    k = min(k, len(eigenvalues))

    # 扫描alpha参数
    parameter_sweep = []

    for alpha in alpha_range:
        result = gft_and_lowpass_filter(
            adata, gene_adjacency, k=k, alpha=alpha, n_components=n_components
        )

        denoised_expression, filtered_coefficients, eigenvalues, eigenvectors, filter_matrix = result

        # 计算能量保留比例
        if sp.issparse(adata.X):
            original_energy = np.sum(adata.X.power(2).data)
        else:
            original_energy = np.sum(adata.X ** 2)

        filtered_energy = np.sum(denoised_expression ** 2)
        energy_ratio = filtered_energy / original_energy

        # 计算平滑度指标（低频能量占比）
        low_freq_energy = np.sum(filtered_coefficients[:k, :] ** 2)
        total_freq_energy = np.sum(filtered_coefficients ** 2)
        smoothness_ratio = low_freq_energy / total_freq_energy if total_freq_energy > 0 else 0

        parameter_sweep.append({
            'alpha': alpha,
            'k': k,
            'energy_retained': energy_ratio,
            'smoothness': smoothness_ratio,
            'result': result
        })

    # 选择最优参数（平衡能量保留和平滑度）
    # 这里我们选择能量保留和平滑度的乘积最大的参数
    best_idx = np.argmax([ps['energy_retained'] * ps['smoothness'] for ps in parameter_sweep])
    optimal_result = parameter_sweep[best_idx]

    return optimal_result, parameter_sweep




