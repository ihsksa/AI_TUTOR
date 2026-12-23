
import os
import tempfile
import uuid

import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config as C
from . import extract, chunker, llm, store, rag, images


app = FastAPI(title="AI Tutor")

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

IMAGES = images.load_images()

# Build image embeddings only when first needed.
IMG_VECS = None


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):

    # Check file extension.
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(
            400,
            "Only .pdf files are accepted"
        )

    data = await file.read()

    # Check file size.
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(
            413,
            f"PDF larger than {C.MAX_PDF_MB} MB"
        )

    # Check actual PDF signature.
    if not data.startswith(b"%PDF"):
        raise HTTPException(
            400,
            "File is not a real PDF"
        )

    # Save temporarily for extraction.
    with tempfile.NamedTemporaryFile(
        suffix=".pdf",
        delete=False
    ) as temp_file:

        temp_file.write(data)
        path = temp_file.name

    try:
        pages = extract.extract_pages(path)

    except ValueError as e:
        raise HTTPException(422, str(e))

    finally:
        os.unlink(path)

    # Convert pages into chunks.
    chunks = chunker.chunk_pages(pages)

    if not chunks:
        raise HTTPException(
            422,
            "No usable text found"
        )

    # Generate embeddings in batches.
    vectors = []

    for i in range(0, len(chunks), 16):

        batch = [
            "search_document: " + c["text"]
            for c in chunks[i:i + 16]
        ]

        vectors.append(llm.embed(batch))

    # Generate a unique ID for this upload.
    topic_id = uuid.uuid4().hex[:12]

    # Save chunks and embeddings.
    store.save(
        topic_id,
        chunks,
        np.vstack(vectors)
    )

    return {
        "topicId": topic_id,
        "pages": len(pages),
        "chunks": len(chunks)
    }


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(
        min_length=2,
        max_length=500
    )


@app.post("/chat")
def chat(body: ChatIn):

    global IMG_VECS

    # Load uploaded topic.
    try:
        topic = store.load(body.topicId)

    except ValueError:
        raise HTTPException(
            400,
            "Invalid topicId"
        )

    if topic is None:
        raise HTTPException(
            404,
            "Unknown topicId - upload a PDF first"
        )

    chunks, vectors = topic

    question = body.question.strip()

    if not question:
        raise HTTPException(
            422,
            "Empty question"
        )

    # Generate grounded answer.
    result = rag.answer(
        question,
        chunks,
        vectors
    )

    # Build image index on first request.
    if IMG_VECS is None:
        IMG_VECS = images.build_image_index(IMAGES)

    # Find one matching image, or none.
    selected_image = images.pick_image(
        question,
        result["answer"],
        IMAGES,
        IMG_VECS,
        grounded=result["grounded"]
    )

    return {
        "answer": result["answer"],
        "image": selected_image,
        "sources": result["sources"],
        "debug": {
            "top_score": round(
                result["top_score"],
                3
            )
        }
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):

    try:
        topic = store.load(topic_id)

    except ValueError:
        raise HTTPException(
            400,
            "Invalid topicId"
        )

    if topic is None:
        raise HTTPException(
            404,
            "Unknown topicId"
        )

    return [
        {
            **item,
            "url": f"/static/images/{item['filename']}"
        }
        for item in IMAGES
    ]
