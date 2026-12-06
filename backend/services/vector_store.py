from pathlib import Path
import json

import faiss
import numpy as np

from backend.services.embedding_service import get_embedding

class VectorStore:
    """基于 FAISS 的本地向量检索服务。"""

    def __init__(self, dimension: int = 512):
        self.dimension = dimension

        # 使用内积索引，配合归一化向量计算余弦相似度
        self.index = faiss.IndexFlatIP(dimension)

        # 保存每个向量对应的原始文本
        self.texts: list[str] = []

    def add_texts(self, texts: list[str]) -> None:
        """将文本转换为向量并添加到 FAISS。"""

        valid_texts = [
            text.strip()
            for text in texts
            if text and text.strip()
        ]

        if not valid_texts:
            raise ValueError("添加的文本不能为空")

        embeddings = np.vstack([
            get_embedding(text)
            for text in valid_texts
        ]).astype(np.float32)

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"向量维度不匹配：期望 {self.dimension}，"
                f"实际 {embeddings.shape[1]}"
            )

        self.index.add(embeddings)
        self.texts.extend(valid_texts)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """根据查询文本检索最相似的文本片段。"""

        if not query or not query.strip():
            raise ValueError("查询文本不能为空")

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        if self.index.ntotal == 0:
            raise ValueError("FAISS 索引为空，请先添加文本")

        query_vector = get_embedding(query)
        query_vector = np.asarray(
            [query_vector],
            dtype=np.float32
        )

        actual_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_vector,
            actual_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            results.append({
                "text": self.texts[int(idx)],
                "score": float(score),
                "index": int(idx)
            })

        return results

    def save(self, directory: str) -> None:
        """保存 FAISS 索引和文本数据。"""

        save_dir = Path(directory)
        save_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(save_dir / "faiss.index")
        )

        with open(
            save_dir / "texts.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.texts,
                file,
                ensure_ascii=False,
                indent=2
            )

    @classmethod
    def load(cls, directory: str):
        """从本地文件加载 FAISS 索引。"""

        load_dir = Path(directory)

        index_path = load_dir / "faiss.index"
        texts_path = load_dir / "texts.json"

        if not index_path.is_file() or not texts_path.is_file():
            raise FileNotFoundError("FAISS 索引文件或文本文件不存在")

        index = faiss.read_index(str(index_path))

        with open(texts_path, "r", encoding="utf-8") as file:
            texts = json.load(file)

        if not isinstance(texts, list):
            raise ValueError("文本数据格式错误")

        if len(texts) != index.ntotal:
            raise ValueError("索引向量数量与文本数量不一致")

        store = cls(dimension=index.d)
        store.index = index
        store.texts = texts

        return store