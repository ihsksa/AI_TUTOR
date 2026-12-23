
"""Find MIN_SIM using in-scope and out-of-scope questions."""

import sys
import numpy as np

from app import extract, chunker, llm


pages = extract.extract_pages(sys.argv[1])

chunks = chunker.chunk_pages(pages)

vecs = np.vstack([
    llm.embed([
        "search_document: " + c["text"]
        for c in chunks[i:i + 16]
    ])
    for i in range(0, len(chunks), 16)
])


IN = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are ultrasound uses?"
]


OUT = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a python loop"
]


def top(q):
    query_vector = llm.embed([
        "search_query: " + q
    ])[0]

    return float((vecs @ query_vector).max())


in_scores = [top(q) for q in IN]
out_scores = [top(q) for q in OUT]


print(
    "in-scope:",
    [round(x, 2) for x in in_scores]
)

print(
    "out-scope:",
    [round(x, 2) for x in out_scores]
)


suggested = (min(in_scores) + max(out_scores)) / 2

print(
    "suggested MIN_SIM ~",
    round(suggested, 2),
    "(if min(in) <= max(out), retrieval needs work)"
)
