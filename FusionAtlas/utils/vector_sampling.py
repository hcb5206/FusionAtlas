import joblib
import numpy as np
from scipy.linalg import cholesky, LinAlgError
import time


def load_semantic_distribution(pkl_path="vector/fusion_task_distribution.pkl"):
    data = joblib.load(pkl_path)
    semantic_dists = data["semantic_dists"]
    scale = data["scale"]
    task_list = data["task_list"]
    return semantic_dists, scale, task_list


class TaskSemanticSampler:
    def __init__(self, scale, pkl_path="vector/fusion_task_distribution.pkl"):
        self.scale = scale
        self.semantic_dists, self.saved_scale, self.task_list = load_semantic_distribution(pkl_path)

        # 预计算每个任务的 Cholesky 下三角矩阵 L，满足 cov = L @ L^T
        self.chol_cache = {}
        for task in self.task_list:
            mu = self.semantic_dists[task]["mu"]
            cov = self.semantic_dists[task]["cov"]
            try:
                L = cholesky(cov, lower=True)
            except LinAlgError:
                cov_reg = cov + 1e-5 * np.eye(cov.shape[0])
                L = cholesky(cov_reg, lower=True)
            self.chol_cache[task] = L

    def sample(self, task_name):
        mu = self.semantic_dists[task_name]["mu"]
        L = self.chol_cache[task_name]

        z = np.random.randn(mu.shape[0])
        s = mu + L @ z
        cond_vector = mu + self.scale * (s - mu)
        mean_vector = mu.copy()
        return cond_vector, mean_vector

# if __name__ == "__main__":
#     np.random.seed(42)
#     fixed_scale = 0.8
#     sampler = TaskSemanticSampler(scale=fixed_scale, pkl_path="vector/fusion_task_distribution_doubao_2048.pkl")
#     task = "Multi-exposure Fusion"
#
#     start_1 = time.time()
#     cond1, mean1 = sampler.sample(task)
#     end_1 = time.time()
#
#     start_2 = time.time()
#     cond2, mean2 = sampler.sample(task)
#     end_2 = time.time()
#
#     print(f"time_1: {(end_1 - start_1):.4f}")
#     print(f"time_2: {(end_2 - start_2):.4f}")
#
#     print(f"测试任务: {task}, scale = {fixed_scale}")
#     print("=" * 60)
#     print("mean vector 是否一致：", np.allclose(mean1, mean2))
#     print("cond vector 是否一致：", np.allclose(cond1, cond2))
#     print("\nmean1 前5维:", mean1[:5])
#     print("mean2 前5维:", mean2[:5])
#     print("\ncond1 前5维:", cond1[:5])
#     print("cond2 前5维:", cond2[:5])

# if __name__ == "__main__":
#     # 1. 初始化采样器
#     sampler = TaskSemanticSampler(pkl_path="vector/fusion_task_distribution.pkl")
#
#     # 2. 配置
#     tasks = sampler.task_list
#     n_samples_per_task = 1000
#     color_map = {
#         "Multi-focus Fusion": "#ff4d4d",
#         "Multi-exposure Fusion": "#4d4dff",
#         "Visible-Infrared Fusion": "#4daf4a",
#         "Multimodal Medical Fusion": "#984ea3"
#     }
#
#     print(f"📌 开始采样，每个任务采样 {n_samples_per_task} 个向量...")
#     all_vectors = []
#     all_labels = []
#     center_vectors = []
#     center_labels = []
#
#     # 3. 取出每个任务的聚类中心 + 采样10个点
#     for task in tasks:
#         # 聚类中心（均值向量）
#         mu_low = sampler.semantic_dists[task]["mu"]
#         mu_vec = sampler.global_pca.inverse_transform(mu_low.reshape(1, -1))[0]
#         center_vectors.append(mu_vec)
#         center_labels.append(task)
#
#         # 每个任务采样 10 个
#         for _ in range(n_samples_per_task):
#             vec = sampler.sample(task)
#             all_vectors.append(vec)
#             all_labels.append(task)
#         print(f"✅ {task} 采样完成")
#
#     # 4. 合并所有向量：中心 + 采样点
#     all_vectors = np.array(all_vectors)
#     center_vectors = np.array(center_vectors)
#     all_for_viz = np.concatenate([center_vectors, all_vectors], axis=0)
#
#     # 5. t-SNE 降维到 2D
#     print("🔁 运行 t-SNE 降维...")
#     tsne = TSNE(n_components=2, random_state=42, perplexity=30, init="pca", learning_rate="auto")
#     all_2d = tsne.fit_transform(all_for_viz)
#
#     # 拆分
#     n_centers = len(center_vectors)
#     centers_2d = all_2d[:n_centers]
#     samples_2d = all_2d[n_centers:]
#
#     # 6. 绘图
#     plt.figure(figsize=(12, 8))
#
#     # 画采样点
#     idx = 0
#     for task in tasks:
#         color = color_map.get(task, "#cccccc")
#         idxs = [i for i, t in enumerate(all_labels) if t == task]
#         plt.scatter(
#             samples_2d[idxs, 0], samples_2d[idxs, 1],
#             c=color, s=80, alpha=0.7, label=f"{task} (sample)"
#         )
#
#     # 画聚类中心（大黑点）
#     plt.scatter(
#         centers_2d[:, 0], centers_2d[:, 1],
#         c="black", s=300, marker="*", edgecolors="white", linewidth=2,
#         label="Class center"
#     )
#
#     plt.title(f"Task Semantic Distribution & {n_samples_per_task} Samples per Class", fontsize=14)
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(f"vector_sampling_{n_samples_per_task}_2.png", dpi=300)
#     plt.show()
#     print(f"🎉 可视化完成！图片已保存为：vector_sampling_{n_samples_per_task}.png")
