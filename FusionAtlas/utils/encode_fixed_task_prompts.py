"""Encode eight fixed task prompts and one shared prompt with Doubao.

Run this script once to create a joblib .pkl. Training reads the file locally.
FixedTaskSemanticSampler.sample() preserves the existing (cond_vector, mean_vector) interface.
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
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "vector" / "fixed_task_semantics_doubao_2048.pkl"
UNIFIED_TASK_NAME = "Unified Fusion"

# 每项均采用用户原始 semantic_groups 中的第一句；保留训练使用的完整任务名。
TASK_PROMPTS = {
    "Multi-focus Fusion": "Fuse differently focused images into one all-in-focus image.",
    "Multi-exposure Fusion": "Fuse differently exposed images for balanced brightness.",
    "Visible-Infrared Fusion": "Fuse visible and infrared images to preserve visual and thermal information.",
    "Multimodal Medical Fusion": "Fuse multimodal medical images to combine anatomy and function.",
    "Visible-Near-Infrared Fusion": "Fuse visible and NIR images to preserve appearance and reflectance.",
    "Pansharpening Fusion": "Fuse PAN and multispectral images for high-resolution multispectral output.",
    "Object Detection": "Fuse images to improve object detection performance.",
    "Semantic Segmentation": "Fuse images to improve semantic segmentation performance.",
}
UNIFIED_PROMPT = "Fuse source images into one image with complementary information."
ALL_PROMPTS = {**TASK_PROMPTS, UNIFIED_TASK_NAME: UNIFIED_PROMPT}


def validate_vector(value, expected_dim, name):
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (expected_dim,):
        raise ValueError(f"{name}: 需要 ({expected_dim},) 向量，实际为 {vector.shape}；请核对模型和返回维度。")
    if not np.isfinite(vector).all() or not np.any(vector != 0):
        raise ValueError(f"{name}: 向量含 NaN/Inf 或全部为零。")
    return vector.copy()


def get_text_embedding(client, text, model=DEFAULT_MODEL, expected_dim=2048):
    # 与原脚本使用完全相同的文本接口；一条请求只编码一句 prompt。
    # 不添加 instructions，不做 PCA、不手动归一化，也不拼接九句文本。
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
        raise FileExistsError(f"文件已存在：{output_path}；需要重新编码时使用 --overwrite。")
    vectors = {}
    for index, (name, prompt) in enumerate(ALL_PROMPTS.items(), start=1):
        print(f"[{index}/9] {name}: {prompt}", flush=True)
        vectors[name] = get_text_embedding(client, prompt, model, expected_dim)
    payload = {
        "format_version": 1,
        "model": model,
        "embedding_dim": expected_dim,
        "dtype": "float32",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_list": list(TASK_PROMPTS),
        "unified_task_name": UNIFIED_TASK_NAME,
        "prompts": dict(ALL_PROMPTS),
        "embeddings": vectors,
        "preprocessing": "API output cast to float32; no extra normalization, projection, or sampling",
    }
    # 九条全部成功后才提交最终文件；失败时不会用随机向量代替或保存残缺结果。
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
    print(f"已保存9个 {expected_dim} 维固定向量：{output_path.resolve()}")
    return payload


class FixedTaskSemanticSampler:
    """mode='task': 每种任务一个固定向量；mode='unified': 八种任务共用统一融合向量。"""

    def __init__(self, pkl_path=DEFAULT_OUTPUT, mode="task", expected_dim=2048):
        if mode not in ("task", "unified"):
            raise ValueError("mode 只能为 'task' 或 'unified'。")
        data = joblib.load(pkl_path)
        if data.get("format_version") != 1 or data.get("embedding_dim") != expected_dim:
            raise ValueError("文件格式或向量维度不匹配；请使用本脚本生成的固定语义文件。")
        required = set(TASK_PROMPTS) | {UNIFIED_TASK_NAME}
        if set(data["embeddings"]) != required or set(data["prompts"]) != required:
            raise ValueError("文件必须包含8个原任务和Unified Fusion，共9条完整记录。")
        if data.get("task_list") != list(TASK_PROMPTS) or data.get("unified_task_name") != UNIFIED_TASK_NAME:
            raise ValueError("文件中的任务名称或任务列表不匹配。")
        self.mode = mode
        self.task_list = list(TASK_PROMPTS)
        self.prompts = data["prompts"]
        self.model = data["model"]
        self.embedding_dim = expected_dim
        self.embeddings = {name: validate_vector(vector, expected_dim, name) for name, vector in
                           data["embeddings"].items()}

    def sample(self, task_name):
        if task_name not in self.embeddings:
            raise KeyError(f"未知任务 {task_name!r}；请使用文件中的完整任务名。")
        key = UNIFIED_TASK_NAME if self.mode == "unified" else task_name
        vector = self.embeddings[key]
        # 第二项仅用于兼容旧接口；它是同一个固定向量，不是15句prompt的均值。
        return vector.copy(), vector.copy()


def main():
    parser = argparse.ArgumentParser(description="为任务语义消融实验编码8个固定任务prompt和1个统一融合prompt。")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="与原语义分布建模使用相同的豆包模型或接入点")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="单个joblib pkl文件的保存路径")
    parser.add_argument("--expected-dim", type=int, default=2048, help="只校验返回维度，不截断或填充向量")
    parser.add_argument("--base-url", default=None, help="可选；默认沿用Ark SDK地址")
    parser.add_argument("--timeout", type=float, default=60.0, help="SDK请求超时秒数")
    parser.add_argument("--max-retries", type=int, default=2, help="SDK重试次数")
    parser.add_argument("--overwrite", action="store_true", help="重新调用API并替换已有输出文件")
    parser.add_argument("--print-prompts", action="store_true", help="仅打印9句prompt，不调用API")
    args = parser.parse_args()
    if args.print_prompts:
        for name, prompt in ALL_PROMPTS.items():
            print(f"{name}: {prompt}")
        return
    if args.expected_dim <= 0 or args.timeout <= 0 or not np.isfinite(args.timeout) or args.max_retries < 0:
        parser.error("维度和超时必须为正数，重试次数必须非负。")
    if args.output.expanduser().exists() and not args.overwrite:
        parser.error("输出文件已存在；如需重新编码请添加 --overwrite。")
    api_key = os.environ.get("ARK_API_KEY", "").strip()
    if not api_key:
        parser.error("请在运行环境中设置 ARK_API_KEY；PyCharm可在运行配置的环境变量中设置。")
    try:
        from volcenginesdkarkruntime import Ark
    except ImportError as exc:
        raise RuntimeError("缺少豆包SDK；请使用原脚本可运行的环境，或安装 volcengine-ark-runtime。") from exc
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
