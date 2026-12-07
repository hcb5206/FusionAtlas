import os
import numpy as np
import joblib
from scipy.stats import multivariate_normal, chi2
from tqdm import tqdm
from volcenginesdkarkruntime import Ark


class SemanticController:
    """
    语义控制向量采样与权重计算器。
    支持离线预生成过渡带缓冲区（generate_transition_buffer），
    也支持实时在线采样过渡带（sample_transition_online）用于测试。
    """

    def __init__(self, pkl_path, scale=0.8, coverage=0.99, tau0=0.5, beta=1.2,
                 random_seed=42, batch_candidates=10000, use_dirichlet=None):
        if use_dirichlet is None:
            raise ValueError("use_dirichlet 必须显式指定 (True 使用狄利克雷权重, False 使用条件权重)")
        self.scale = scale
        self.coverage = coverage
        self.tau0 = tau0
        self.beta = beta
        self.random_seed = random_seed
        self.batch_candidates = batch_candidates
        self.use_dirichlet = use_dirichlet

        data = joblib.load(pkl_path)
        self.semantic_dists = data["semantic_dists"]
        self.task_names = list(self.semantic_dists.keys())
        self.K = len(self.task_names)

        self.mus = np.array([self.semantic_dists[t]["mu"] for t in self.task_names])
        self.covs = np.array([self.semantic_dists[t]["cov"] for t in self.task_names])
        self.vec_dim = self.mus.shape[1]

        chi2_quantile = chi2.ppf(self.coverage, df=self.vec_dim)
        self.R_threshold = np.sqrt(chi2_quantile)
        self.pure_task_boundary = self.scale * self.R_threshold

        self.inv_covs = np.array([np.linalg.inv(cov + 1e-6 * np.eye(self.vec_dim))
                                  for cov in self.covs])

        self.transition_buffer_vecs = None
        self.transition_buffer_ws = None
        self.transition_buffer_active = None  # 新增：存储激活任务掩码

        self._pure_seed_counter = 0

        # 在线缓冲池
        self.online_pool_size = 256
        self.online_low_watermark = 128
        self.online_max_trials = 500000
        self.online_seed_counter = 1000
        self.online_pool_vecs = []
        self.online_pool_ws = []
        self.online_pool_active = []

        self._sampling_rng = np.random.RandomState(random_seed + 200)
        self._index_rng = np.random.RandomState(random_seed + 300)

        self._chols = []
        for k in range(self.K):
            cov_reg = self.covs[k] + 1e-6 * np.eye(self.vec_dim)
            L = np.linalg.cholesky(cov_reg)
            self._chols.append(L)

    # ---------- 内部工具 ----------
    def _mahalanobis_sq(self, x, mu, inv_cov):
        delta = x - mu
        return delta @ inv_cov @ delta

    # ---------- 纯任务采样 ----------
    def sample_pure_task(self, task_idx, n_samples=1, seed_offset=0):
        mu = self.mus[task_idx]
        L = self._chols[task_idx]
        rng = np.random.RandomState(self.random_seed + task_idx + seed_offset)
        z = rng.standard_normal((n_samples, self.vec_dim))
        samples_raw = mu + z @ L.T
        samples_scaled = mu + self.scale * (samples_raw - mu)
        if n_samples == 1:
            return samples_scaled[0]
        return samples_scaled

    # ---------- 逐个过渡带采样 ----------
    def sample_transition_multitask(self, n_samples, max_trials=500000, seed=100,
                                    show_progress=False):
        K, d = self.K, self.vec_dim
        boundary = self.pure_task_boundary
        samples = []
        chosen_list = []
        trials = 0
        rng = np.random.RandomState(self.random_seed + seed)

        pbar = tqdm(total=n_samples, desc="Sampling transition (sequential)", unit="vec") if show_progress else None

        while len(samples) < n_samples and trials < max_trials:
            num_tasks = rng.randint(2, K + 1)
            chosen = rng.choice(K, size=num_tasks, replace=False)
            alpha = rng.dirichlet(np.ones(num_tasks))

            x_instances = []
            for idx in range(num_tasks):
                k = chosen[idx]
                x_raw = rng.multivariate_normal(mean=self.mus[k], cov=self.covs[k])
                x = self.mus[k] + self.scale * (x_raw - self.mus[k])
                x_instances.append(x)

            c = np.sum([alpha[i] * x_instances[i] for i in range(num_tasks)], axis=0)

            outside_all = True
            for k in range(K):
                if np.sqrt(self._mahalanobis_sq(c, self.mus[k], self.inv_covs[k])) <= boundary:
                    outside_all = False
                    break
            if outside_all:
                samples.append(c)
                chosen_list.append(chosen)
                if pbar:
                    pbar.update(1)
            trials += 1

        if pbar:
            pbar.close()
        if len(samples) < n_samples:
            print(f"警告: 仅生成 {len(samples)} 个过渡带点（目标 {n_samples}）")
        return np.array(samples[:n_samples]), chosen_list[:n_samples]

    # ---------- 向量化批量过渡带采样（内部加速） ----------
    def _sample_transition_multitask_vectorized(self, n_samples, batch_candidates=None,
                                                max_trials=500000, seed=100,
                                                show_progress=False, return_alphas=False):
        if batch_candidates is None:
            batch_candidates = self.batch_candidates
        K, d = self.K, self.vec_dim
        boundary = self.pure_task_boundary
        boundary_sq = boundary ** 2
        rng = np.random.RandomState(self.random_seed + seed)
        samples = []
        chosen_collect = []
        alphas_collect = [] if return_alphas else None
        total_trials = 0

        pbar = tqdm(total=n_samples, desc="Sampling transition (vectorized)", unit="vec") if show_progress else None

        while len(samples) < n_samples and total_trials < max_trials:
            current_batch = min(batch_candidates,
                                max_trials - total_trials,
                                int(1.5 * (n_samples - len(samples)) * 10))
            if current_batch <= 0:
                break

            # 1. 随机选择 2~K 个任务
            num_tasks = rng.randint(2, K + 1, size=current_batch)
            # 2. 任务选择及狄利克雷权重
            alphas = np.zeros((current_batch, K))
            chosen_mask = np.zeros((current_batch, K), dtype=bool)
            for i in range(current_batch):
                perm = rng.permutation(K)
                chosen_mask[i, perm[:num_tasks[i]]] = True
                a = rng.dirichlet(np.ones(num_tasks[i]))
                alphas[i, perm[:num_tasks[i]]] = a

            # 3. 候选点数组
            c = np.zeros((current_batch, d))

            # 4. 逐任务采样实例并加权组合
            for k in range(K):
                sel = chosen_mask[:, k]
                n_sel = np.sum(sel)
                if n_sel == 0:
                    continue
                x_raw = rng.multivariate_normal(mean=self.mus[k], cov=self.covs[k], size=n_sel)
                x_scaled = self.mus[k] + self.scale * (x_raw - self.mus[k])
                c[sel] += x_scaled * alphas[sel, k][:, np.newaxis]

            # 5. 硬约束检查（已移除：只用 Dirichlet 时不需要语义过滤，全部接受）
            new_samples = c
            samples.extend(list(new_samples))
            chosen_collect.extend(list(chosen_mask))
            if return_alphas:
                alphas_collect.extend(list(alphas))
            if pbar:
                pbar.update(len(new_samples))
            total_trials += current_batch

        if pbar:
            pbar.close()
        samples = np.array(samples[:n_samples])
        if len(samples) < n_samples:
            print(f"警告: 仅生成 {len(samples)} 个过渡带点（目标 {n_samples}）")
        result = [samples, np.array(chosen_collect[:n_samples])]
        if return_alphas:
            result.append(np.array(alphas_collect[:n_samples]))
        return tuple(result)

    # ---------- 固定任务集采样（用于测试） ----------
    def _sample_transition_from_fixed_tasks(self, n_samples, tasks, target_weights=None,
                                            concentration=20.0, seed=0,
                                            return_full_alphas=False):
        K_active = len(tasks)
        if K_active < 2:
            raise ValueError("固定任务采样至少需要两个任务")
        K, d = self.K, self.vec_dim
        boundary = self.pure_task_boundary
        boundary_sq = boundary ** 2
        rng = np.random.RandomState(self.random_seed + seed)
        samples = []
        full_alphas_collect = [] if return_full_alphas else None
        total_trials = 0
        max_trials = self.online_max_trials
        batch_size = self.batch_candidates

        if target_weights is not None and K_active > 1:
            target_active = np.array([target_weights[k] for k in tasks])
            target_active = np.maximum(target_active, 1e-4)
            alpha_params = target_active * concentration
        else:
            alpha_params = np.ones(K_active)

        while len(samples) < n_samples and total_trials < max_trials:
            current_batch = min(batch_size, max_trials - total_trials,
                                int(1.5 * (n_samples - len(samples)) * 10))
            if current_batch <= 0:
                break

            alphas_active = rng.dirichlet(alpha_params, size=current_batch)

            x_scaled_list = []
            for k in tasks:
                x_raw = rng.multivariate_normal(mean=self.mus[k], cov=self.covs[k], size=current_batch)
                x_scaled = self.mus[k] + self.scale * (x_raw - self.mus[k])
                x_scaled_list.append(x_scaled)

            c = np.zeros((current_batch, d))
            for i, (k, x_scaled) in enumerate(zip(tasks, x_scaled_list)):
                c += alphas_active[:, i:i + 1] * x_scaled

            dist_sq = np.zeros((current_batch, K))
            for k in range(K):
                diff = c - self.mus[k]
                tmp = diff @ self.inv_covs[k]
                dist_sq[:, k] = np.sum(tmp * diff, axis=1)
            valid = np.all(dist_sq > boundary_sq, axis=1)
            new_samples = c[valid]
            samples.extend(list(new_samples))
            if return_full_alphas:
                full = np.zeros((current_batch, K))
                for i, k in enumerate(tasks):
                    full[:, k] = alphas_active[:, i]
                full_alphas_collect.extend(list(full[valid]))
            total_trials += current_batch

        samples = np.array(samples[:n_samples])
        if len(samples) < n_samples:
            print(f"[固定任务采样] 警告: 仅生成 {len(samples)} 个点（目标 {n_samples}）")
        if return_full_alphas:
            return samples, np.array(full_alphas_collect[:n_samples])
        return samples

    # ---------- 权重计算（条件权重） ----------
    def compute_task_weights(self, x):
        # 始终在全部 K 个任务上计算权重
        K = self.K
        boundary_sq = (self.scale * self.R_threshold) ** 2
        energies = np.array([self._mahalanobis_sq(x, self.mus[k], self.inv_covs[k]) for k in range(K)])

        inside = energies < boundary_sq
        if np.any(inside):
            w = np.zeros(K)
            w[np.argmin(energies)] = 1.0
            return w

        d = self.vec_dim
        energies_norm = energies / d
        T = np.min(energies_norm)
        tau = self.tau0 + self.beta * T
        logits = -energies_norm / tau
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= w.sum()
        return w

    def compute_task_weights_batch(self, X):
        N = X.shape[0]
        K = self.K
        d = self.vec_dim
        boundary_sq = (self.scale * self.R_threshold) ** 2

        diff = X[:, np.newaxis, :] - self.mus[np.newaxis, :, :]
        energies = np.zeros((N, K))
        for k in range(K):
            invC = self.inv_covs[k]
            tmp = diff[:, k, :] @ invC
            energies[:, k] = np.sum(tmp * diff[:, k, :], axis=1)

        ws = np.zeros((N, K))
        inside = energies < boundary_sq
        any_inside = np.any(inside, axis=1)

        # 完全在过渡带内的点
        outside_mask = ~any_inside
        if np.any(outside_mask):
            energies_out = energies[outside_mask, :]
            energies_norm = energies_out / d
            T = np.min(energies_norm, axis=1, keepdims=True)
            tau = self.tau0 + self.beta * T
            logits = -energies_norm / tau
            logits -= np.max(logits, axis=1, keepdims=True)
            w_out = np.exp(logits)
            w_out /= w_out.sum(axis=1, keepdims=True)
            ws[outside_mask, :] = w_out

        # 在某个椭球内的点
        if np.any(any_inside):
            inside_indices = np.where(any_inside)[0]
            for i in inside_indices:
                e = energies[i, :]
                best_k = np.argmin(e)
                ws[i, best_k] = 1.0
        return ws

    # ---------- 预生成缓冲区 ----------
    def generate_transition_buffer(self, buffer_size, batch_candidates=None, max_trials=500000, seed=100):
        if batch_candidates is None:
            batch_candidates = self.batch_candidates
        print(f"正在生成 {buffer_size} 个过渡带向量（{'狄利克雷权重' if self.use_dirichlet else '条件权重'}）...")
        if self.use_dirichlet:
            vecs, masks, alphas = self._sample_transition_multitask_vectorized(
                buffer_size, batch_candidates=batch_candidates, max_trials=max_trials, seed=seed,
                show_progress=True, return_alphas=True
            )
            ws = np.round(alphas, 3)
        else:
            vecs, masks = self._sample_transition_multitask_vectorized(
                buffer_size, batch_candidates=batch_candidates, max_trials=max_trials, seed=seed,
                show_progress=True, return_alphas=False
            )
            ws = np.array([self.compute_task_weights(vecs[i]) for i in range(len(vecs))])
            ws = np.round(ws, 3)  # 修改：3 -> 2
        self.transition_buffer_vecs = vecs
        self.transition_buffer_ws = ws
        self.transition_buffer_active = masks  # 保存真实的激活掩码
        print("过渡带缓冲区生成完毕。")

    # ---------- 在线实时采样过渡带 ----------
    def sample_transition_online(self, n_samples=1):
        if n_samples > self.online_pool_size:
            seed = self.online_seed_counter
            self.online_seed_counter += 1
            if self.use_dirichlet:
                vecs, masks, alphas = self._sample_transition_multitask_vectorized(
                    n_samples, batch_candidates=max(self.batch_candidates, n_samples),
                    max_trials=self.online_max_trials, seed=seed, show_progress=False, return_alphas=True
                )
                ws = np.round(alphas, 3)  # 修改：3 -> 2
            else:
                vecs, masks = self._sample_transition_multitask_vectorized(
                    n_samples, batch_candidates=max(self.batch_candidates, n_samples),
                    max_trials=self.online_max_trials, seed=seed, show_progress=False, return_alphas=False
                )
                ws = np.array([self.compute_task_weights(vecs[i]) for i in range(len(vecs))])
                ws = np.round(ws, 3)  # 修改：3 -> 2
            active_tasks = [np.where(mask)[0].tolist() for mask in masks]
            return vecs, ws, active_tasks

        current_pool_size = len(self.online_pool_vecs)
        if current_pool_size < self.online_low_watermark:
            need = self.online_pool_size - current_pool_size
            seed = self.online_seed_counter
            self.online_seed_counter += 1
            if self.use_dirichlet:
                new_vecs, new_masks, new_alphas = self._sample_transition_multitask_vectorized(
                    need, batch_candidates=self.batch_candidates,
                    max_trials=self.online_max_trials, seed=seed, show_progress=False, return_alphas=True
                )
                new_ws = list(np.round(new_alphas, 3))  # 修改：3 -> 2
            else:
                new_vecs, new_masks = self._sample_transition_multitask_vectorized(
                    need, batch_candidates=self.batch_candidates,
                    max_trials=self.online_max_trials, seed=seed, show_progress=False, return_alphas=False
                )
                new_ws = [np.round(self.compute_task_weights(v), 3) for v in new_vecs]  # 修改：3 -> 2
            new_active = [np.where(mask)[0].tolist() for mask in new_masks]
            self.online_pool_vecs.extend(new_vecs)
            self.online_pool_ws.extend(new_ws)
            self.online_pool_active.extend(new_active)

        total_in_pool = len(self.online_pool_vecs)
        indices = self._index_rng.choice(total_in_pool, size=n_samples, replace=False)
        selected_vecs = [self.online_pool_vecs[i] for i in indices]
        selected_ws = [self.online_pool_ws[i] for i in indices]
        selected_active = [self.online_pool_active[i] for i in indices]
        for i in sorted(indices, reverse=True):
            del self.online_pool_vecs[i]
            del self.online_pool_ws[i]
            del self.online_pool_active[i]

        vecs = np.array(selected_vecs)
        ws = np.round(np.array(selected_ws), 3)  # 修改：3 -> 2
        return vecs, ws, selected_active

    # ---------- 训练接口 ----------
    def sample_pure_batch(self, batch_size):
        task_indices = self._index_rng.randint(0, self.K, size=batch_size)
        vecs = []
        for i, t in enumerate(task_indices):
            offset = self._pure_seed_counter + i
            v = self.sample_pure_task(t, n_samples=1, seed_offset=offset)
            vecs.append(v)
        self._pure_seed_counter += batch_size
        vecs = np.array(vecs)
        weights = np.zeros((batch_size, self.K))
        weights[np.arange(batch_size), task_indices] = 1.0
        active_tasks = [[t] for t in task_indices]
        return vecs, weights, active_tasks

    def sample_transition_batch(self, batch_size):
        if self.transition_buffer_vecs is None:
            raise RuntimeError("过渡带缓冲区为空，请先调用 generate_transition_buffer。")
        buf_size = len(self.transition_buffer_vecs)
        indices = self._index_rng.randint(0, buf_size, size=batch_size)
        vecs = self.transition_buffer_vecs[indices]
        ws = self.transition_buffer_ws[indices]
        # 使用存储的激活掩码获取真实激活任务
        active_masks = self.transition_buffer_active[indices]
        active_tasks = [np.where(mask)[0].tolist() for mask in active_masks]
        return vecs, ws, active_tasks

    def get_training_batch(self, batch_size, pure_ratio=0.4):
        pure_vecs_list, pure_ws_list, pure_act_list = [], [], []
        trans_vecs_list, trans_ws_list, trans_act_list = [], [], []

        for _ in range(batch_size):
            if self._sampling_rng.rand() < pure_ratio:
                v, w, act = self.sample_pure_batch(1)
                pure_vecs_list.append(v)
                pure_ws_list.append(w)
                pure_act_list.extend(act)
            else:
                v, w, act = self.sample_transition_batch(1)
                trans_vecs_list.append(v)
                trans_ws_list.append(w)
                trans_act_list.extend(act)

        if pure_vecs_list:
            pure_vecs = np.vstack(pure_vecs_list)
            pure_ws = np.vstack(pure_ws_list)
        else:
            pure_vecs = np.empty((0, self.vec_dim))
            pure_ws = np.empty((0, self.K))
            pure_act_list = []

        if trans_vecs_list:
            trans_vecs = np.vstack(trans_vecs_list)
            trans_ws = np.vstack(trans_ws_list)
        else:
            trans_vecs = np.empty((0, self.vec_dim))
            trans_ws = np.empty((0, self.K))
            trans_act_list = []

        vecs = np.vstack([pure_vecs, trans_vecs]) if pure_vecs.size and trans_vecs.size else \
            (pure_vecs if pure_vecs.size else trans_vecs)
        weights = np.vstack([pure_ws, trans_ws]) if pure_ws.size and trans_ws.size else \
            (pure_ws if pure_ws.size else trans_ws)
        all_active_tasks = pure_act_list + trans_act_list
        return vecs, weights, all_active_tasks

    def load_transition_buffer_from_pkl(self, path):
        """加载预先保存的过渡带缓冲区（条件权重）"""
        data = joblib.load(path)
        self.transition_buffer_vecs = data['vecs']
        self.transition_buffer_ws = data['ws']  # 条件权重，形状 (N, K)
        self.transition_buffer_active = data['masks']  # 布尔掩码，形状 (N, K)
        print(f"已加载 {len(self.transition_buffer_vecs)} 个过渡带向量及其条件权重。")

    # ---------- 测试指定权重采样 ----------
    def sample_by_specified_weights(self, target_weights, per_task_tol=0.02,
                                    max_attempts=50, batch_size=50000, concentration=20.0):
        target = np.asarray(target_weights, dtype=float)
        if target.sum() == 0:
            raise ValueError("target_weights 的总和不能为 0")
        target = target / target.sum()

        # 纯任务退化处理
        if np.max(target) >= 0.999:
            task_idx = int(np.argmax(target))
            offset = np.random.randint(0, 2 ** 10 - 1)
            vec = self.sample_pure_task(task_idx, n_samples=1, seed_offset=offset)
            w = np.zeros(self.K)
            w[task_idx] = 1.0
            act = [task_idx]
            return vec, np.round(w, 3), act  # 统一两位小数

        active_tasks = np.where(target > 0)[0]
        if len(active_tasks) < 2:
            task_idx = active_tasks[0]
            offset = np.random.randint(0, 2 ** 10 - 1)
            vec = self.sample_pure_task(task_idx, n_samples=1, seed_offset=offset)
            w = np.zeros(self.K)
            w[task_idx] = 1.0
            act = [task_idx]
            return vec, np.round(w, 3), act  # 统一两位小数

        # ========== 使用预生成缓冲区（仅条件权重模式） ==========
        if not self.use_dirichlet and self.transition_buffer_vecs is not None:
            # 计算与目标权重的最大绝对偏差
            diffs = np.max(np.abs(self.transition_buffer_ws - target), axis=1)
            best_idx = np.argmin(diffs)
            best_err = diffs[best_idx]

            vec = self.transition_buffer_vecs[best_idx]
            w = self.transition_buffer_ws[best_idx]
            # 激活任务可从权重非零项或掩码获得
            act = np.where(self.transition_buffer_active[best_idx])[0].tolist()
            # 可选：打印提示信息
            # print(f"[缓冲区检索] 找到最近点，最大偏差 {best_err:.4f}")
            return vec, np.round(w, 3), act  # 统一两位小数

        # ========== 原有在线搜索（Dirichlet 或条件权重且无缓冲区） ==========
        best_vec = None
        best_w = None
        best_max_err = float('inf')

        for i in range(max_attempts):
            # 确定性目标权重混合采样
            target_active = np.array([target[k] for k in active_tasks], dtype=float)
            target_active = target_active / np.sum(target_active)

            c_det = np.zeros(self.vec_dim)
            for idx, k in enumerate(active_tasks):
                z = self._sampling_rng.standard_normal(self.vec_dim)
                x_raw = self.mus[k] + self._chols[k] @ z
                x_scaled = self.mus[k] + self.scale * (x_raw - self.mus[k])
                c_det += target_active[idx] * x_scaled

            is_valid = True
            for k in range(self.K):
                if self._mahalanobis_sq(c_det, self.mus[k], self.inv_covs[k]) <= self.pure_task_boundary ** 2:
                    is_valid = False
                    break

            if is_valid:
                if self.use_dirichlet:
                    w_full = np.zeros(self.K)
                    for idx, k in enumerate(active_tasks):
                        w_full[k] = target_active[idx]
                    return c_det, np.round(w_full, 3), active_tasks.tolist()  # 统一两位小数
                else:
                    w_cond = self.compute_task_weights(c_det)
                    max_diff = np.max(np.abs(w_cond - target))
                    if max_diff < per_task_tol:
                        return c_det, np.round(w_cond, 3), active_tasks.tolist()  # 统一两位小数
                    else:
                        if max_diff < best_max_err:
                            best_max_err = max_diff
                            best_vec = c_det
                            best_w = w_cond

            # 原有随机批量采样
            seed = self.online_seed_counter + i
            self.online_seed_counter += 1

            if self.use_dirichlet:
                vecs, full_alphas = self._sample_transition_from_fixed_tasks(
                    n_samples=batch_size,
                    tasks=active_tasks,
                    target_weights=target,
                    concentration=concentration,
                    seed=seed,
                    return_full_alphas=True
                )
                if len(vecs) == 0:
                    continue
                ws = full_alphas
            else:
                vecs = self._sample_transition_from_fixed_tasks(
                    n_samples=batch_size,
                    tasks=active_tasks,
                    target_weights=target,
                    concentration=concentration,
                    seed=seed,
                    return_full_alphas=False
                )
                if len(vecs) == 0:
                    continue
                ws = np.array([self.compute_task_weights(v) for v in vecs])

            max_abs_diffs = np.max(np.abs(ws - target), axis=1)
            min_idx = np.argmin(max_abs_diffs)
            min_val = max_abs_diffs[min_idx]

            if min_val < per_task_tol:
                return vecs[min_idx], np.round(ws[min_idx], 3), active_tasks.tolist()  # 统一两位小数

            if min_val < best_max_err:
                best_max_err = min_val
                best_vec = vecs[min_idx]
                best_w = ws[min_idx]

        print(f"[sample_by_specified_weights] 未能在 {max_attempts} 批内找到偏差 < {per_task_tol} 的点，"
              f"返回最佳最大任务偏差 {best_max_err:.4f} 的样本。")
        if best_w is not None:
            best_w = np.round(best_w, 3)
        return best_vec, best_w, active_tasks.tolist()

    def embed_text_and_weight(self, text: str):
        client = Ark(api_key=os.environ.get("ARK_API_KEY"))
        resp = client.multimodal_embeddings.create(
            model="doubao-embedding-vision-251215",
            input=[{"type": "text", "text": text}]
        )
        emb = np.array(resp.data.embedding)
        w = self.compute_task_weights(emb)
        w = np.round(w, 3)  # 修改：3 -> 2
        return emb, w
