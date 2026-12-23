
"""Run: python -m scripts.eval Sound.pdf"""

import sys
import json
import numpy as np

from app import extract, chunker, llm, rag, images


pdf = sys.argv[1]

pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages)

vecs = np.vstack([
    llm.embed([
        "search_document: " + c["text"]
        for c in chunks[i:i + 16]
    ])
    for i in range(0, len(chunks), 16)
])

items = images.load_images()
image_vectors = images.build_image_index(items)

ok_answers = 0
ok_images = 0

with open("tests/golden.json") as f:
    golden = json.load(f)

print(f"{'question':55} top grounded image")

for item in golden:

    result = rag.answer(
        item["q"],
        chunks,
        vecs
    )

    image = images.pick_image(
        item["q"],
        result["answer"],
        items,
        image_vectors,
        result["grounded"]
    )

    image_id = image["id"] if image else None

    answer_ok = (
        not result["grounded"]
        if item.get("expect_refusal")
        else result["grounded"]
    )

    image_ok = image_id == item["expect_image"]

    ok_answers += answer_ok
    ok_images += image_ok

    print(
        f"{item['q'][:54]:55} "
        f"{result['top_score']:.2f} "
        f"{str(result['grounded']):8} "
        f"{image_id} "
        f"{'OK' if answer_ok and image_ok else 'CHECK'}"
    )


print(
    f"answer-gating {ok_answers}/{len(golden)}"
    f"   image {ok_images}/{len(golden)}"
)
