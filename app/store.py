
"""Per-topic persistence."""

import json
import os
import numpy as np

from . import config as C


def tdir(topic_id: str) -> str:
    """Return the storage directory for a topic."""

    if not topic_id.isalnum():
        raise ValueError("bad topicId")

    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id, chunks, vectors):
    """Save chunks and embeddings."""

    directory = tdir(topic_id)
    os.makedirs(directory, exist_ok=True)

    with open(os.path.join(directory, "chunks.json"), "w") as f:
        json.dump(chunks, f)

    np.save(
        os.path.join(directory, "vectors.npy"),
        vectors
    )


_cache = {}


def load(topic_id):
    """Load previously saved chunks and embeddings."""

    if topic_id in _cache:
        return _cache[topic_id]

    directory = tdir(topic_id)

    chunks_path = os.path.join(directory, "chunks.json")
    vectors_path = os.path.join(directory, "vectors.npy")

    if not os.path.exists(chunks_path):
        return None

    with open(chunks_path) as f:
        chunks = json.load(f)

    vectors = np.load(vectors_path)

    result = (chunks, vectors)
    _cache[topic_id] = result

    return result
