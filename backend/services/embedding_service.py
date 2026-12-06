from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 本地模型目录
MODEL_PATH = PROJECT_ROOT / "models" / "bge-small-zh-v1.5"

def load_embedding_model() -> SentenceTransformer:
    """从本地加载 Embedding 模型，不访问网络。"""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"没有找到 Embedding 模型目录：{MODEL_PATH}"
        )

    required_files = [
        "config.json",
        "modules.json",
        "model.safetensors",
        "tokenizer.json",
        "vocab.txt",
        "1_Pooling/config.json",
    ]

    for filename in required_files:
        if not (MODEL_PATH / filename).is_file():
            raise FileNotFoundError(
                f"模型缺少必要文件：{filename}"
            )

    return SentenceTransformer(
        str(MODEL_PATH),
        local_files_only=True
    )


# 程序启动时加载一次
model = load_embedding_model()

def get_embedding(text: str) -> np.ndarray:
    """将文本转换为归一化向量。"""

    if not text or not text.strip():
        raise ValueError("输入文本不能为空")

    embedding = model.encode(
        text,
        normalize_embeddings=True
    )

    return np.asarray(embedding, dtype=np.float32)

def calculate_similarity(text1: str, text2: str) -> float:
    """计算两段文本的余弦相似度。"""

    vector1 = get_embedding(text1)
    vector2 = get_embedding(text2)

    similarity = np.dot(vector1, vector2)

    return float(similarity)