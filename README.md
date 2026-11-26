# PDF RAG

Ask questions about local PDFs from the command line. The pipeline indexes extractable text with OpenAI embeddings, retrieves the closest passages with NumPy, and asks an OpenAI chat model to cite its answer inline. Each cited passage is shown with its PDF filename, page number, and a short excerpt.

## Install and run

Use Python 3.11 or newer. From the repository root, run these commands in a shell such as Bash or Zsh.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill in `OPENAI_API_KEY` in `.env` and put your PDFs in `docs/`. Then export the key and run the pipeline.

```bash
set -a
source .env
set +a
python ingest.py
python ask.py "What is the return window?"
python ask.py --threshold 0.45 "What is the return window?"
```

The default index files are `index.npy` and `index.json` in the current directory. Both commands accept `--index-dir`; `ingest.py` also accepts `--docs`. Re-run ingestion after changing the PDFs. PDF text and questions are sent to the OpenAI API. The PDFs in `docs/`, the generated index files, and `.env` are ignored by Git.

## Example output

```text
Answer: The return window is 14 days from delivery [1]. For opened items it drops to 7 days [2].

Sources:
[1] terms.pdf, p.3 - "The customer may return the product within 14 days..."
[2] returns.pdf, p.1 - "For items whose packaging has been opened..."
```

## How it works

1. `pypdf` extracts the existing text on each page. Blank pages, image-only pages, and pages that fail extraction are skipped with a warning. Each chunk is up to 800 characters with about 100 characters of overlap. It records `source_file`, a one-based `page`, `chunk_id`, and `text`.
2. `text-embedding-3-small` embeds the chunks and the question. Cosine similarity ranks up to five passages. If the best score is below the default threshold of `0.35`, the CLI prints `No relevant source found.` without calling the chat model.
3. `gpt-4.1-mini` receives the passages as a numbered list and is asked to cite each factual claim. The CLI maps valid citation numbers back to passages and lists each cited passage once in first-use order. Invalid markers are removed with a warning on stderr. A reply without any valid citation produces `No relevant source found.`

## Tests

```bash
python -m pip install pytest
python -m pytest
```
