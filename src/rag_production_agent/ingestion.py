"""PDF → text → overlapping, sentence-aware chunks."""

from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader


def load_and_chunk_pdf(path: str | Path, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    pages = PDFReader().load_data(file=Path(path))
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    chunks: list[str] = []
    for page in pages:
        if page.text:
            chunks.extend(splitter.split_text(page.text))
    return chunks
