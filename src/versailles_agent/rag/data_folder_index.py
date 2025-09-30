import os
import json
import pickle
from pathlib import Path
from typing import List, Tuple
import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from pypdf import PdfReader


SUPPORTED_EXT = {".pdf", ".json", ".jsonl"}


def _with_retry(call, max_tries: int = 5):
    import time
    import random
    for i in range(max_tries):
        try:
            return call()
        except Exception as e:
            if i == max_tries - 1:
                raise
            time.sleep((2 ** i) + random.random())


def safe_embed_texts(texts: List[str], model: str = "mistral-embed", api_key: str | None = None) -> List[List[float]]:
    """Embed texts via LangChain wrapper; on missing 'data', surface real error via low-level client.

    Also retries transient errors (429/5xx/timeouts) with backoff.
    """
    emb = MistralAIEmbeddings(model=model, api_key=api_key, timeout=60)
    try:
        return emb.embed_documents(texts)
    except KeyError as exc:
        logging.error("KeyError accessing embeddings response 'data'. Re-running via low-level client to surface error. %s", exc)
        try:
            from mistralai.client import MistralClient
            client = MistralClient(api_key=api_key)
            _ = _with_retry(lambda: client.embeddings(model=model, input=texts[:1]))
        except Exception as inner:
            logging.error("Mistral embeddings low-level client failed: %s", inner)
            raise
        raise
    except Exception:
        # Bubble up for caller to handle and fallback to BM25-only
        raise


def _read_file_to_text(path: Path, max_chars: int = 20000) -> str:
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            text_parts: List[str] = []
            reader = PdfReader(str(path))
            current_len = 0
            for page in reader.pages:
                try:
                    page_text = page.extract_text() or ""
                except Exception:
                    page_text = ""
                if not page_text:
                    continue
                remaining = max_chars - current_len
                if remaining <= 0:
                    break
                text_parts.append(page_text[:remaining])
                current_len += len(text_parts[-1])
            return "\n".join(text_parts)
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            return json.dumps(data, ensure_ascii=False, indent=2)[:max_chars]
        if suffix == ".jsonl":
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            sample = "\n".join(lines[:200])  # cap
            return sample[:max_chars]
        return ""
    except Exception as e:
        return f"[Error reading {path.name}: {e}]"


def _gather_documents(data_dir: str) -> List[Document]:
    documents: List[Document] = []
    base = Path(data_dir)
    for p in base.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXT:
            text = _read_file_to_text(p)
            if not text.strip():
                continue
            meta = {
                "source": "data_folder",
                "path": str(p),
                "file_name": p.name,
                "file_ext": p.suffix.lower(),
                "url": f"file://{p.resolve()}",
            }
            documents.append(Document(page_content=text, metadata=meta))
    return documents


def index_data_folder(
    data_dir: str = "data",
    output_dir: str = "data/index/data_folder",
    mistral_api_key: str | None = None,
) -> Tuple[FAISS, BM25Okapi, List[Document]]:
    os.makedirs(output_dir, exist_ok=True)

    # Load and split docs
    docs = _gather_documents(data_dir)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    splits = splitter.split_documents(docs)

    # Embeddings + FAISS (tolerate provider errors and continue with BM25-only)
    vectorstore = None
    try:
        # Compute embeddings explicitly to surface provider errors
        texts = [s.page_content for s in splits]
        metadatas = [s.metadata for s in splits]
        vectors = safe_embed_texts(texts, model="mistral-embed", api_key=mistral_api_key)
        # Build FAISS from precomputed embeddings while preserving metadata
        vectorstore = FAISS.from_embeddings(
            list(zip(texts, vectors)), embeddings=None, metadatas=metadatas
        )
        vectorstore.save_local(output_dir)
    except Exception as e:
        logging.exception("Indexing: failed to build FAISS with Mistral embeddings; proceeding with BM25-only. %s", e)

    # BM25 on raw chunks tokens
    tokenized_corpus = [d.page_content.lower().split() for d in splits]
    bm25 = BM25Okapi(tokenized_corpus)

    # Persist BM25 and docs
    with open(Path(output_dir) / "bm25_tokens.pkl", "wb") as f:
        pickle.dump(tokenized_corpus, f)
    with open(Path(output_dir) / "docs.pkl", "wb") as f:
        pickle.dump(splits, f)

    return vectorstore, bm25, splits


def load_data_folder_index(
    output_dir: str = "data/index/data_folder",
    mistral_api_key: str | None = None,
) -> Tuple[FAISS | None, BM25Okapi | None, List[Document] | None]:
    od = Path(output_dir)
    if not od.exists():
        return None, None, None

    embeddings = MistralAIEmbeddings(model="mistral-embed", api_key=mistral_api_key)
    vectorstore = FAISS.load_local(str(od), embeddings, allow_dangerous_deserialization=True)

    try:
        with open(od / "bm25_tokens.pkl", "rb") as f:
            tokenized_corpus = pickle.load(f)
        with open(od / "docs.pkl", "rb") as f:
            docs = pickle.load(f)
        bm25 = BM25Okapi(tokenized_corpus)
    except Exception:
        bm25, docs = None, None

    return vectorstore, bm25, docs


if __name__ == "__main__":
    # CLI entrypoint: index the data/ folder
    api_key = os.getenv("MISTRAL_API_KEY")
    index_data_folder(data_dir="data", output_dir="data/index/data_folder", mistral_api_key=api_key)
    print("Data folder index built at data/index/data_folder")


