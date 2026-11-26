import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from openai import OpenAI

from rag.chunking import Chunk


EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 64


def embed(client: OpenAI, texts: list[str]) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        reply = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in sorted(reply.data, key=lambda item: item.index))
    return np.asarray(vectors, dtype=np.float32)


def save_index(directory: Path, vectors: np.ndarray, chunks: list[Chunk]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        vector_path = Path(temporary) / "index.npy"
        metadata_path = Path(temporary) / "index.json"
        np.save(vector_path, vectors, allow_pickle=False)
        with vector_path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        metadata = {"vectors_sha256": digest, "chunks": chunks}
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        vector_path.replace(directory / vector_path.name)
        metadata_path.replace(directory / metadata_path.name)


def load_index(directory: Path) -> tuple[np.ndarray, list[Chunk]]:
    metadata = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    with (directory / "index.npy").open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != metadata["vectors_sha256"]:
            raise ValueError("Index files do not match. Run ingest.py to rebuild the index.")
        file.seek(0)
        vectors = np.load(file, allow_pickle=False)
    chunks = metadata["chunks"]
    if vectors.ndim != 2 or len(vectors) != len(chunks):
        raise ValueError("Index has inconsistent dimensions. Run ingest.py to rebuild it.")
    return vectors, chunks


def search(
    query: np.ndarray, vectors: np.ndarray, chunks: list[Chunk], limit: int = 5
) -> list[tuple[float, Chunk]]:
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        return []
    row_norms = np.linalg.norm(vectors, axis=1)
    rows = np.flatnonzero(row_norms > 0)
    scores = (vectors[rows] @ query) / (row_norms[rows] * query_norm)
    best = np.argsort(-scores, kind="stable")[:limit]
    return [(float(scores[position]), chunks[rows[position]]) for position in best]
