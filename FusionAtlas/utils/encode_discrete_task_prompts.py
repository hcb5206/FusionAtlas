"""Encode 8 x 10 prompts, then uniformly sample saved vectors without distribution fitting.

Each task uses the first 10 prompts from the original 15, in their original order.
The script is self-contained; importing it does not call the API.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

DEFAULT_MODEL = "doubao-embedding-vision-251215"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "vector" / "discrete_task_semantics_10_doubao_2048.pkl"
PROMPTS_PER_TASK = 10

# 原始任务名保持不变；每项按原顺序选取前10句，以下文本可直接查看和复现。
TASK_PROMPTS = {'Multi-focus Fusion': ['Fuse differently focused images into one all-in-focus image.',
                                       'Combine differently focused images to make every region sharp.',
                                       'Merge images at different focus depths into a fully sharp image.',
                                       'Create an all-in-focus image from differently focused images.',
                                       'Fuse images with different focus depths for full sharpness.',
                                       'Combine images with varying focus into a fully focused result.',
                                       'Merge multiple focus images into one all-sharp image.',
                                       'Generate a clear image at all depths from differently focused images.',
                                       'Fuse images at different focal depths into one sharp image.',
                                       'Combine images with different focal points for all-in-focus fusion.'],
                'Multi-exposure Fusion': ['Fuse differently exposed images for balanced brightness.',
                                          'Combine images with different exposures into a balanced image.',
                                          'Merge multiple exposures to achieve balanced brightness.',
                                          'Create a well-exposed image from differently exposed images.',
                                          'Fuse images at different exposure levels for natural brightness.',
                                          'Combine differently exposed images for balanced exposure.',
                                          'Merge images with varying exposures into a well-exposed result.',
                                          'Generate a balanced image from multiple exposures.',
                                          'Fuse multiple exposures into one naturally exposed image.',
                                          'Blend differently exposed images for balanced brightness.'],
                'Visible-Infrared Fusion': [
                    'Fuse visible and infrared images to preserve visual and thermal information.',
                    'Combine visible and infrared images to retain texture and thermal features.',
                    'Merge visible and infrared images with visual and thermal details.',
                    'Create a fused image preserving visible details and thermal information.',
                    'Fuse visible and thermal images to retain texture and heat information.',
                    'Combine visible and infrared images to preserve appearance and thermal features.',
                    'Merge visible and thermal images to retain visual and heat information.',
                    'Generate a fusion combining visual texture and infrared thermal information.',
                    'Fuse infrared and visible images to preserve thermal and visual details.',
                    'Combine infrared and visible images with thermal and visual information.'],
                'Multimodal Medical Fusion': ['Fuse multimodal medical images to combine anatomy and function.',
                                              'Combine multimodal medical images to preserve structural and functional details.',
                                              'Merge different medical modalities into one image showing anatomy and function.',
                                              'Create a fused medical image containing anatomical and functional information.',
                                              'Fuse different medical modalities to retain structural and functional features.',
                                              'Combine multimodal medical images to show both anatomy and function.',
                                              'Merge multimodal medical images to preserve anatomical and functional information.',
                                              'Generate a medical image combining anatomical and functional information.',
                                              'Fuse different medical scans to present both structure and function.',
                                              'Combine different medical modalities into one anatomical and functional image.'],
                'Visible-Near-Infrared Fusion': ['Fuse visible and NIR images to preserve appearance and reflectance.',
                                                 'Combine RGB and NIR images to retain color and reflectance.',
                                                 'Merge visible and NIR images with color and reflectance information.',
                                                 'Create a visible-NIR fusion preserving texture and reflectance.',
                                                 'Fuse color and near-infrared images to retain visual and NIR features.',
                                                 'Combine visible and NIR images for appearance and reflectance preservation.',
                                                 'Merge RGB and NIR images to preserve color and reflectance.',
                                                 'Generate a fusion retaining visible texture and NIR reflectance.',
                                                 'Fuse visible and NIR images to retain appearance and reflectance.',
                                                 'Combine color and NIR reflectance images to preserve both modalities.'],
                'Pansharpening Fusion': ['Fuse PAN and multispectral images for high-resolution multispectral output.',
                                         'Combine panchromatic detail with multispectral spectral information.',
                                         'Merge PAN and multispectral images for spatial and spectral fidelity.',
                                         'Create high-resolution multispectral imagery from PAN and multispectral inputs.',
                                         'Fuse PAN and multispectral images for sharpness and spectral preservation.',
                                         'Combine panchromatic spatial details with multispectral information.',
                                         'Merge PAN detail and multispectral bands into sharper multispectral imagery.',
                                         'Generate sharpened multispectral images using panchromatic detail.',
                                         'Fuse PAN and multispectral images for spatial and spectral fidelity.',
                                         'Integrate PAN detail with multispectral spectra at higher resolution.'],
                'Object Detection': ['Fuse images to improve object detection performance.',
                                     'Combine source images for more accurate object detection.',
                                     'Merge image information to enhance object detection accuracy.',
                                     'Create fused images that support reliable object detection.',
                                     'Generate a fused image suitable for detecting objects.',
                                     'Fuse visual inputs to improve object localization and classification.',
                                     'Combine images to benefit object detection and localization.',
                                     'Produce fused imagery for accurate object detection.',
                                     'Integrate source images to assist object detection.',
                                     'Fuse images to support bounding-box object detection.'],
                'Semantic Segmentation': ['Fuse images to improve semantic segmentation performance.',
                                          'Combine source images for accurate semantic segmentation.',
                                          'Merge image information to enhance semantic segmentation accuracy.',
                                          'Create fused images that support pixel-wise semantic labeling.',
                                          'Generate a fused image suitable for semantic segmentation.',
                                          'Fuse visual inputs to improve pixel-level semantic classification.',
                                          'Combine images to benefit semantic segmentation of pixels.',
                                          'Produce fused imagery for accurate semantic segmentation.',
                                          'Integrate source images to assist semantic segmentation.',
                                          'Fuse images to support pixel-wise semantic class prediction.']}


def validate_vector(value, expected_dim, name):
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (expected_dim,):
        raise ValueError(f"{name}: 需要 ({expected_dim},) 向量，实际为 {vector.shape}；请核对模型和返回维度。")
    if not np.isfinite(vector).all() or not np.any(vector != 0):
        raise ValueError(f"{name}: 向量含 NaN/Inf 或全部为零。")
    return vector.copy()


def get_text_embedding(client, text, model=DEFAULT_MODEL, expected_dim=2048):
    # 与原脚本使用完全相同的文本接口；一条请求只编码一句 prompt。
    # 不添加 instructions，不做 PCA、不手动归一化，也不拼接同一任务的十句文本。
    response = client.multimodal_embeddings.create(model=model, input=[{"type": "text", "text": text}])
    data = response.data
    if isinstance(data, list):
        if len(data) != 1:
            raise ValueError("单条文本请求返回了多个 embedding，拒绝自动选取。")
        data = data[0]
    embedding = data["embedding"] if isinstance(data, dict) else data.embedding
    return validate_vector(embedding, expected_dim, text)


def encode_and_save(client, output_path=DEFAULT_OUTPUT, model=DEFAULT_MODEL, expected_dim=2048, overwrite=False):
    if expected_dim <= 0:
        raise ValueError("expected_dim 必须为正整数。")
    output_path = Path(output_path).expanduser()
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"文件已存在：{output_path}；重新编码请使用 --overwrite。")
    if len(TASK_PROMPTS) != 8 or any(
            len(p) != PROMPTS_PER_TASK or len(set(p)) != PROMPTS_PER_TASK for p in TASK_PROMPTS.values()):
        raise ValueError("必须为8个任务，每个任务10条不重复prompt。")
    vectors = {}
    completed = 0
    for name, prompts in TASK_PROMPTS.items():
        task_vectors = []
        for prompt in prompts:
            completed += 1
            print(f"[{completed}/80] {name}: {prompt}", flush=True)
            task_vectors.append(get_text_embedding(client, prompt, model, expected_dim))
        vectors[name] = np.stack(task_vectors, axis=0)
    payload = {
        "format_version": 1,
        "semantic_mode": "discrete_prompt_pool",
        "model": model,
        "embedding_dim": expected_dim,
        "dtype": "float32",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_list": list(TASK_PROMPTS),
        "prompts_per_task": PROMPTS_PER_TASK,
        "selection": "First 10 prompts of each original 15-prompt task list, in original order",
        "source_prompt_indices_1based": {name: list(range(1, 11)) for name in TASK_PROMPTS},
        "prompts": {name: list(prompts) for name, prompts in TASK_PROMPTS.items()},
        "embeddings": vectors,
        "preprocessing": "API output cast to float32; no extra normalization, projection or distribution fitting",
    }
    # 80条全部成功后保存；不写入随机占位向量或残缺的池。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            joblib.dump(payload, handle, compress=3)
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"保存期间发现同名文件：{output_path}")
        os.replace(temporary_path, output_path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    print(f"已保存8个任务、每任务10个{expected_dim}维向量：{output_path.resolve()}")
    return payload


class DiscreteTaskSemanticSampler:
    """按任务均匀、有放回地抽取池中的一个向量；不添加噪声，不插值。"""

    def __init__(self, pkl_path=DEFAULT_OUTPUT, expected_dim=2048):
        data = joblib.load(pkl_path)
        if data.get("format_version") != 1 or data.get("semantic_mode") != "discrete_prompt_pool":
            raise ValueError("请加载本脚本生成的离散语义池文件，不能直接加载高斯分布或单句固定向量文件。")
        if data.get("embedding_dim") != expected_dim or data.get("prompts_per_task") != PROMPTS_PER_TASK:
            raise ValueError("文件中的向量维度或每任务prompt数量不匹配。")
        names = list(TASK_PROMPTS)
        if data.get("task_list") != names or set(data["embeddings"]) != set(names) or set(data["prompts"]) != set(
                names):
            raise ValueError("文件应包含与训练一致的8个完整任务名。")
        self.task_list = names
        self.embedding_dim = expected_dim
        self.model = data["model"]
        self.prompts = data["prompts"]
        self.embeddings = {}
        for name in names:
            pool = np.asarray(data["embeddings"][name], dtype=np.float32)
            if pool.shape != (PROMPTS_PER_TASK, expected_dim) or len(self.prompts[name]) != PROMPTS_PER_TASK:
                raise ValueError(f"{name}: 需要10句prompt及形状(10,{expected_dim})的向量池。")
            if not np.isfinite(pool).all() or np.any(~np.any(pool != 0, axis=1)):
                raise ValueError(f"{name}: 存在非有限值或全零向量。")
            self.embeddings[name] = pool.copy()

    def sample(self, task_name):
        if task_name not in self.embeddings:
            raise KeyError(f"未知任务 {task_name!r}；请使用原训练中的完整任务名。")
        # 使用全局NumPy RNG，与原TaskSemanticSampler及验证中的np.random.seed兼容。
        index = np.random.randint(PROMPTS_PER_TASK)
        vector = self.embeddings[task_name][index].copy()
        # 保持 cond_vector, _ = sampler.sample(name) 接口；此配置不计算分布均值。
        return vector, None


def main():
    parser = argparse.ArgumentParser(description="编码8种任务各10句prompt，以离散向量池进行语义消融。")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="与原分布建模使用相同的豆包模型或接入点")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="包含全部80个向量的单个pkl文件")
    parser.add_argument("--expected-dim", type=int, default=2048, help="只检查返回维度，不截断或填充")
    parser.add_argument("--base-url", default=None, help="可选，默认使用Ark SDK地址")
    parser.add_argument("--timeout", type=float, default=60.0, help="SDK请求超时秒数")
    parser.add_argument("--max-retries", type=int, default=2, help="SDK重试次数")
    parser.add_argument("--overwrite", action="store_true", help="重新调用API并替换已有文件")
    parser.add_argument("--print-prompts", action="store_true", help="只列出80句prompt，不调用API")
    args = parser.parse_args()
    if args.print_prompts:
        for name, prompts in TASK_PROMPTS.items():
            print(name)
            for index, prompt in enumerate(prompts, start=1):
                print(f"  {index:02d}. {prompt}")
        return
    if args.expected_dim <= 0 or args.timeout <= 0 or not np.isfinite(args.timeout) or args.max_retries < 0:
        parser.error("维度和超时必须为正数，重试次数必须非负。")
    if args.output.expanduser().exists() and not args.overwrite:
        parser.error("输出文件已存在；如需重新编码请添加 --overwrite。")
    api_key = os.environ.get("ARK_API_KEY", "").strip()
    if not api_key:
        parser.error("请在环境变量中设置ARK_API_KEY；PyCharm可在运行配置中设置。")
    try:
        from volcenginesdkarkruntime import Ark
    except ImportError as exc:
        raise RuntimeError("请使用原豆包脚本可运行的环境，或安装volcengine-ark-runtime。") from exc
    options = {"api_key": api_key, "timeout": args.timeout, "max_retries": args.max_retries}
    if args.base_url:
        options["base_url"] = args.base_url
    client = Ark(**options)
    try:
        encode_and_save(client, args.output, args.model, args.expected_dim, args.overwrite)
    finally:
        client.close()


if __name__ == "__main__":
    main()
