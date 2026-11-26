from typing import TypedDict


CHUNK_SIZE = 800
OVERLAP = 100


class Chunk(TypedDict):
    source_file: str
    page: int
    chunk_id: str
    text: str


def chunk_page(text: str, source_file: str, page: int) -> list[Chunk]:
    text = " ".join(text.split())
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            last_space = text.rfind(" ", end - OVERLAP, end)
            if last_space != -1:
                end = last_space
        chunks.append(
            Chunk(
                source_file=source_file,
                page=page,
                chunk_id=f"{source_file}:{page}:{len(chunks) + 1}",
                text=text[start:end],
            )
        )
        if end == len(text):
            break
        start = end - OVERLAP
    return chunks
