import time
import numpy as np  


def matmul_pure_python(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """
    任务 1（C++ 思维）：使用纯 Python 三重 for 循环计算矩阵乘法 C = A * B。
    提示：A 和 B 均为 N x N 的二维列表，初始化结果矩阵 C 时注意避开 [[0.0]*N]*N 的浅拷贝陷阱。
    """
    n = len(A)
    # TODO 1: 初始化 n x n 的全 0 二维列表 C，并用三重嵌套循环完成矩阵乘法
    C = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]
    return C


def matmul_numpy(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    任务 2（AI 工程思维）：使用 NumPy 向量化运算符计算矩阵乘法。
    """
    # TODO 2: 一行代码完成矩阵乘法（注意区分逐元素相乘 * 与矩阵乘法 @）
    return A @ B;


def pairwise_euclidean_distance(points: np.ndarray) -> np.ndarray:
    """
    任务 3（进阶挑战 - 零循环）：
    输入 points 形状为 (N, 3)，代表 N 个三维空间点。
    要求：不使用任何 for 循环，仅用广播机制与轴向运算，返回形状为 (N, N) 的两两欧氏距离矩阵。
    """
    # TODO 3:
    # 计算两两点之间的欧氏距离矩阵
    # 欧氏距离公式：d(p1, p2) = sqrt((x1 - x2)^2 + (y1 - y2)^2 + (z1 - z2)^2)
    # 使用广播机制计算差值的平方和，然后开方得到距离矩阵
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dis=np.sqrt(np.sum(np.square(diff), axis=-1))
    return dis

def run_benchmark() -> None:
    np.random.seed(42)

    # ---------- Part 1: 矩阵乘法耗时对比 ----------
    N = 500
    A_np = np.random.rand(N, N)
    B_np = np.random.rand(N, N)

    # 转成纯 Python list，避免在循环中触发 NumPy 标量拆箱开销
    A_list = A_np.tolist()
    B_list = B_np.tolist()

    print(f"正在运行 {N}x{N} 纯 Python 三重循环矩阵乘法（预计耗时 10~20 秒）...")
    t0 = time.perf_counter()
    C_py = matmul_pure_python(A_list, B_list)
    t_py = time.perf_counter() - t0

    t1 = time.perf_counter()
    C_np = matmul_numpy(A_np, B_np)
    t_np = time.perf_counter() - t1

    # 校验结果一致性
    assert np.allclose(C_py, C_np), "错误：纯 Python 与 NumPy 的计算结果不一致！"
    print(f"[通过] 矩阵乘法结果一致！")
    print(f"  - 纯 Python 耗时: {t_py:.4f} s")
    print(f"  - NumPy 耗时:     {t_np:.6f} s")
    print(f"  - 加速比:         {t_py / t_np:.1f}x\n")

    # ---------- Part 2: 广播欧氏距离校验 ----------
    points = np.random.rand(100, 3)
    dist_matrix = pairwise_euclidean_distance(points)

    # TODO 4: 补充至少 2 条 assert 校验（例如：检查形状是否为 (100, 100)、对角线是否全为 0、矩阵是否对称）
    assert dist_matrix.shape == (100, 100), f"形状错误：{dist_matrix.shape}"
    assert np.allclose(np.diagonal(dist_matrix), 0), "对角线不全为 0"
    assert np.allclose(dist_matrix, dist_matrix.T), "距离矩阵不对称"
    assert np.all(dist_matrix >= 0), "距离矩阵中存在负值"
    print("[通过] 广播欧氏距离矩阵校验成功！前 3x3 距离预览：")
    print(np.round(dist_matrix[:3, :3], 4))


if __name__ == "__main__":
    run_benchmark()