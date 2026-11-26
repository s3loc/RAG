import argparse
import sys
from pathlib import Path

from openai import OpenAI, OpenAIError
from pypdf import PdfReader

from rag.chunking import Chunk, chunk_page
from rag.store import embed, save_index


def read_chunks(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() != ".pdf" or not path.is_file():
            continue
        name = path.relative_to(directory).as_posix()
        try:
            reader = PdfReader(path)
            page_count = len(reader.pages)
        except Exception as error:
            print(f"Warning: skipping {name}: {error}", file=sys.stderr)
            continue
        for page in range(1, page_count + 1):
            try:
                text = reader.pages[page - 1].extract_text()
            except Exception as error:
                print(f"Warning: skipping {name}, p.{page}: {error}", file=sys.stderr)
                continue
            if not text or not text.strip():
                print(f"Warning: skipping {name}, p.{page}: no text found.", file=sys.stderr)
                continue
            chunks.extend(chunk_page(text, name, page))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a searchable index of local PDFs.")
    parser.add_argument("--docs", type=Path, default=Path("docs"), help="PDF directory")
    parser.add_argument("--index-dir", type=Path, default=Path("."), help="Index output directory")
    args = parser.parse_args()

    try:
        chunks = read_chunks(args.docs)
        if not chunks:
            parser.exit(1, f"No extractable PDF text found in {args.docs}.\n")
        vectors = embed(OpenAI(), [chunk["text"] for chunk in chunks])
        save_index(args.index_dir, vectors, chunks)
    except (OSError, OpenAIError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Indexed {len(chunks)} chunks in {args.index_dir.resolve()}.")


if __name__ == "__main__":
    main()
