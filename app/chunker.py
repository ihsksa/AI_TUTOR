
"""Sentence-aware chunking with overlap."""

import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")


def _words(text):
    return len(text.split())


def chunk_pages(pages, target_words=140, overlap_words=30):

    chunks = []
    section = "Introduction"

    buf = []
    buf_pages = set()

    def flush():
        nonlocal buf, buf_pages

        if not buf:
            return

        text = " ".join(buf).strip()

        if _words(text) >= 15:
            chunks.append({
                "id": f"c{len(chunks):03d}",
                "text": text,
                "pages": sorted(buf_pages),
                "section": section
            })

        # Carry the last few sentences into the next chunk.
        tail = []
        count = 0

        for sentence in reversed(buf):
            count += _words(sentence)
            tail.insert(0, sentence)

            if count >= overlap_words:
                break

        buf = tail
        buf_pages = set()

    for page in pages:

        lines = page["text"].split("\n")
        para = []
        units = []

        # Join hard-wrapped lines but preserve section headings.
        for line in lines:
            if HEAD.match(line):

                if para:
                    units.append(" ".join(para))
                    para = []

                units.append(("H", line))

            else:
                para.append(line)

        if para:
            units.append(" ".join(para))

        for unit in units:

            if isinstance(unit, tuple):
                flush()
                buf = []
                buf_pages = set()
                section = unit[1]
                continue

            for sentence in SENT.split(unit):
                sentence = sentence.strip()

                if not sentence:
                    continue

                # Split unusually long sentences.
                if _words(sentence) > target_words:
                    words = sentence.split()

                    parts = [
                        " ".join(words[i:i + target_words])
                        for i in range(0, len(words), target_words)
                    ]
                else:
                    parts = [sentence]

                for part in parts:
                    buf.append(part)
                    buf_pages.add(page["page"])

                    if _words(" ".join(buf)) >= target_words:
                        flush()

    flush()

    return chunks
