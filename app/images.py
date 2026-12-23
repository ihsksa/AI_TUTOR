
import json
import os
import numpy as np

from . import config as C
from . import llm


def load_images(path="data/images.json"):
    """Load image metadata and verify that image files exist."""

    with open(path) as f:
        items = json.load(f)

    for item in items:
        image_path = os.path.join(
            "static/images",
            item["filename"]
        )

        assert os.path.exists(image_path), (
            f"Missing image: {item['filename']}"
        )

    return items


def image_text(item):
    """Build the text used to create an image embedding."""

    return (
        f"search_document: {item['title']}. "
        f"{', '.join(item['keywords'])}. "
        f"{item['description']}"
    )


def build_image_index(items):
    """Create embeddings for all image descriptions."""

    texts = [image_text(item) for item in items]

    return llm.embed(texts)


def pick_image(query, answer_text, items, img_vecs, grounded=True):
    """
    Return ONE matching image or None.

    Score:
    0.6 * question similarity
    + 0.4 * answer similarity
    + keyword bonus
    """

    if not grounded:
        return None

    query_vectors = llm.embed([
        "search_query: " + query,
        "search_query: " + answer_text[:500]
    ])

    scores = (
        0.6 * (img_vecs @ query_vectors[0])
        + 0.4 * (img_vecs @ query_vectors[1])
    )

    combined_text = (
        query + " " + answer_text
    ).lower()

    for j, item in enumerate(items):
        keyword_matches = sum(
            keyword.lower() in combined_text
            for keyword in item["keywords"]
        )

        scores[j] += 0.03 * keyword_matches

    best_index = int(np.argmax(scores))

    if scores[best_index] < C.IMG_MIN_SIM:
        return None

    return {
        **items[best_index],
        "url": f"/static/images/{items[best_index]['filename']}",
        "score": round(float(scores[best_index]), 3)
    }
