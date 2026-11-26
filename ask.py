import argparse
from pathlib import Path

import numpy as np
from openai import OpenAI, OpenAIError

from rag.answer import NO_SOURCE, generate_answer
from rag.chunking import Chunk
from rag.store import embed, load_index, search


def answer_question(
    client: OpenAI,
    question: str,
    vectors: np.ndarray,
    chunks: list[Chunk],
    threshold: float = 0.35,
) -> str:
    query = embed(client, [question])[0]
    matches = search(query, vectors, chunks)
    if not matches or matches[0][0] < threshold:
        return NO_SOURCE
    return generate_answer(client, question, [chunk for _, chunk in matches])


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about indexed PDFs.")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument(
        "--threshold", type=float, default=0.35, help="Minimum cosine score (default: %(default)s)"
    )
    parser.add_argument("--index-dir", type=Path, default=Path("."), help="Index directory")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("the question must contain text")
    if not -1 <= args.threshold <= 1:
        parser.error("--threshold must be between -1 and 1")

    try:
        vectors, chunks = load_index(args.index_dir)
        print(answer_question(OpenAI(), args.question, vectors, chunks, args.threshold))
    except FileNotFoundError:
        parser.exit(1, "Error: Index files not found. Run ingest.py first.\n")
    except (KeyError, OSError, ValueError, OpenAIError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
