"""
Enterprise Knowledge Intelligence Platform (EKIP) - Core Library
==================================================================

Shared pipeline used by both the Kaggle notebook (enterprise_knowledge_platform.ipynb)
and the Streamlit dashboard (streamlit_app.py):

    File Upload -> File Type Detection -> Text Extraction -> Text Cleaning
    -> Text Chunking -> Metadata (SQLite) -> Embeddings (BGE-M3) -> FAISS Index
    -> Question Embedding -> Similarity Search -> Mistral-7B-Instruct (HF) -> Structured Answer

This file has no dependency on Streamlit or ipywidgets so it can run anywhere
(Kaggle, local machine, a plain script) as long as the packages in
requirements.txt are installed.
"""

from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

DEFAULT_DATA_DIR = Path(os.environ.get("EKIP_DATA_DIR", "./ekip_data")).resolve()
DEFAULT_UPLOAD_DIR = DEFAULT_DATA_DIR / "uploads"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "metadata.sqlite"
DEFAULT_INDEX_PATH = DEFAULT_DATA_DIR / "faiss.index"
DEFAULT_INDEX_META_PATH = DEFAULT_DATA_DIR / "faiss_meta.npy"

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
LLM_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 150
TOP_K_DEFAULT = 5

SUPPORTED_EXTENSIONS = {
    ".pdf": "PDF",
    ".docx": "Word",
    ".xlsx": "Excel",
    ".xls": "Excel",
    ".csv": "CSV",
    ".png": "Image",
    ".jpg": "Image",
    ".jpeg": "Image",
}


def ensure_dirs() -> None:
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_hf_token(explicit_token: Optional[str] = None) -> str:
    """
    Resolve the Hugging Face access token needed to download the gated
    Mistral model, checking (in order):
      1. an explicitly passed token
      2. the HF_TOKEN / HUGGINGFACE_TOKEN environment variables
      3. Kaggle Secrets (kaggle_secrets.UserSecretsClient, secret name "HF_TOKEN")
    """
    if explicit_token:
        return explicit_token

    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if env_token:
        return env_token

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass

    raise RuntimeError(
        "No Hugging Face token found. Set it via:\n"
        "  - Kaggle: Add-ons > Secrets > add secret named 'HF_TOKEN', attach it to the notebook\n"
        "  - Locally: set environment variable HF_TOKEN, or pass token= explicitly\n"
        "You need a token with access to the gated 'mistralai/Mistral-7B-Instruct-v0.3' model."
    )


# ----------------------------------------------------------------------------
# Step 1-2: File type detection + text extraction
# ----------------------------------------------------------------------------


def detect_file_type(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")
    return SUPPORTED_EXTENSIONS[ext]


@dataclass
class ExtractedPage:
    text: str
    page: Optional[int] = None


def extract_pdf(file_path: str) -> List[ExtractedPage]:
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(ExtractedPage(text=text, page=i))
    return pages


def extract_docx(file_path: str) -> List[ExtractedPage]:
    import docx

    doc = docx.Document(file_path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    return [ExtractedPage(text=text, page=None)]


def extract_spreadsheet(file_path: str) -> List[ExtractedPage]:
    ext = Path(file_path).suffix.lower()
    pages: List[ExtractedPage] = []
    if ext == ".csv":
        df = pd.read_csv(file_path)
        pages.append(ExtractedPage(text=_dataframe_to_text(df), page=None))
    else:
        sheets = pd.read_excel(file_path, sheet_name=None)
        for i, (sheet_name, df) in enumerate(sheets.items(), start=1):
            text = f"Sheet: {sheet_name}\n" + _dataframe_to_text(df)
            pages.append(ExtractedPage(text=text, page=i))
    return pages


def _dataframe_to_text(df: pd.DataFrame) -> str:
    lines = [", ".join(str(c) for c in df.columns)]
    for _, row in df.iterrows():
        lines.append(", ".join(str(v) for v in row.tolist()))
    return "\n".join(lines)


_OCR_READERS: Dict[Tuple[str, ...], Any] = {}


def _get_ocr_reader(langs: Tuple[str, ...] = ("en", "ar")):
    if langs in _OCR_READERS:
        return _OCR_READERS[langs]

    import easyocr

    try:
        reader = easyocr.Reader(list(langs), gpu=True)
    except Exception:
        try:
            reader = easyocr.Reader(list(langs), gpu=False)
        except Exception:
            # Some language combinations are not supported by EasyOCR; fall back to English only.
            reader = easyocr.Reader(["en"], gpu=False)
            langs = ("en",)
    _OCR_READERS[langs] = reader
    return reader


def extract_image(file_path: str, langs: Tuple[str, ...] = ("en", "ar")) -> List[ExtractedPage]:
    reader = _get_ocr_reader(langs)
    results = reader.readtext(file_path, detail=0, paragraph=True)
    text = "\n".join(results)
    return [ExtractedPage(text=text, page=None)]


def extract_text(file_path: str, file_type: str) -> List[ExtractedPage]:
    if file_type == "PDF":
        return extract_pdf(file_path)
    if file_type == "Word":
        return extract_docx(file_path)
    if file_type in ("Excel", "CSV"):
        return extract_spreadsheet(file_path)
    if file_type == "Image":
        return extract_image(file_path)
    raise ValueError(f"No extractor for file type: {file_type}")


# ----------------------------------------------------------------------------
# Step 3: Text cleaning
# ----------------------------------------------------------------------------


def clean_text(text: str, repeated_lines: Optional[List[str]] = None) -> str:
    if not text:
        return ""

    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if repeated_lines and stripped in repeated_lines:
            continue
        # Drop OCR noise: lines that are almost entirely punctuation/symbols.
        alnum_ratio = sum(ch.isalnum() for ch in stripped) / max(len(stripped), 1)
        if alnum_ratio < 0.2 and len(stripped) < 6:
            continue
        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def find_repeated_lines(pages: List[ExtractedPage], min_ratio: float = 0.5) -> List[str]:
    """Detect lines (e.g. headers/footers) that repeat across a large share of pages."""
    if len(pages) < 3:
        return []

    counts: Dict[str, int] = {}
    for p in pages:
        seen_this_page = set()
        for line in p.text.splitlines():
            stripped = line.strip()
            if stripped and stripped not in seen_this_page:
                counts[stripped] = counts.get(stripped, 0) + 1
                seen_this_page.add(stripped)

    threshold = max(2, int(len(pages) * min_ratio))
    return [line for line, count in counts.items() if count >= threshold]


# ----------------------------------------------------------------------------
# Language detection
# ----------------------------------------------------------------------------


def detect_language(text: str) -> str:
    sample = text[:500].strip()
    if not sample:
        return "Unknown"
    arabic_chars = sum(1 for ch in sample if "\u0600" <= ch <= "\u06FF")
    if arabic_chars / max(len(sample), 1) > 0.3:
        return "Arabic"
    try:
        from langdetect import detect

        code = detect(sample)
        return "Arabic" if code == "ar" else "English" if code == "en" else code
    except Exception:
        return "English"


# ----------------------------------------------------------------------------
# Step 4-5: Chunking + metadata
# ----------------------------------------------------------------------------


@dataclass
class Chunk:
    text: str
    file_name: str
    file_type: str
    page: Optional[int]
    language: str
    upload_date: str
    chunk_id: Optional[int] = None


def chunk_pages(
    pages: List[ExtractedPage],
    file_name: str,
    file_type: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Chunk]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "؟", "،", " ", ""],
    )

    repeated = find_repeated_lines(pages)
    upload_date = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    chunks: List[Chunk] = []
    for p in pages:
        cleaned = clean_text(p.text, repeated_lines=repeated)
        if not cleaned:
            continue
        lang = detect_language(cleaned)
        for piece in splitter.split_text(cleaned):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    file_name=file_name,
                    file_type=file_type,
                    page=p.page,
                    language=lang,
                    upload_date=upload_date,
                )
            )
    return chunks


# ----------------------------------------------------------------------------
# SQLite metadata store
# ----------------------------------------------------------------------------


class MetadataStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    page INTEGER,
                    language TEXT,
                    upload_date TEXT,
                    text TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    file_name TEXT PRIMARY KEY,
                    file_type TEXT NOT NULL,
                    upload_date TEXT,
                    num_chunks INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()

    def insert_chunks(self, chunks: List[Chunk]) -> List[int]:
        if not chunks:
            return []
        with self._connect() as conn:
            cursor = conn.cursor()
            ids = []
            for c in chunks:
                cursor.execute(
                    "INSERT INTO chunks (file_name, file_type, page, language, upload_date, text) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (c.file_name, c.file_type, c.page, c.language, c.upload_date, c.text),
                )
                ids.append(cursor.lastrowid)

            file_name = chunks[0].file_name
            file_type = chunks[0].file_type
            upload_date = chunks[0].upload_date
            cursor.execute(
                "INSERT INTO files (file_name, file_type, upload_date, num_chunks) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(file_name) DO UPDATE SET num_chunks = num_chunks + excluded.num_chunks",
                (file_name, file_type, upload_date, len(chunks)),
            )
            conn.commit()
            return ids

    def get_chunks_by_ids(self, chunk_ids: List[int]) -> List[Dict[str, Any]]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
            ).fetchall()
        by_id = {row["chunk_id"]: dict(row) for row in rows}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def search_by_filename(self, query: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM chunks WHERE file_name LIKE ? ORDER BY chunk_id", conn, params=(f"%{query}%",)
            )

    def search_by_keyword(self, query: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM chunks WHERE text LIKE ? ORDER BY chunk_id", conn, params=(f"%{query}%",)
            )

    def list_files(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM files ORDER BY upload_date DESC", conn)

    def knowledge_base_stats(self) -> Dict[str, Any]:
        files = self.list_files()
        stats = {"total_files": int(len(files))}
        by_type = files.groupby("file_type")["file_name"].count().to_dict() if not files.empty else {}
        stats["by_type"] = {k: int(v) for k, v in by_type.items()}
        return stats

    def file_exists(self, file_name: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM files WHERE file_name = ?", (file_name,)).fetchone()
        return row is not None

    def delete_file(self, file_name: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE file_name = ?", (file_name,))
            conn.execute("DELETE FROM files WHERE file_name = ?", (file_name,))
            conn.commit()


# ----------------------------------------------------------------------------
# Step 6: Embeddings (BAAI/bge-m3)
# ----------------------------------------------------------------------------


class EmbeddingModel:
    _instance = None

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME, device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()

    @classmethod
    def get(cls, model_name: str = EMBEDDING_MODEL_NAME, device: Optional[str] = None) -> "EmbeddingModel":
        if cls._instance is None:
            cls._instance = cls(model_name=model_name, device=device)
        return cls._instance

    def encode(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")


# ----------------------------------------------------------------------------
# Step 7: FAISS vector index
# ----------------------------------------------------------------------------


class VectorStore:
    def __init__(self, dim: int, index_path: Path = DEFAULT_INDEX_PATH, meta_path: Path = DEFAULT_INDEX_META_PATH):
        import faiss

        self.dim = dim
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self._faiss = faiss

        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.chunk_ids: List[int] = np.load(self.meta_path).tolist()
        else:
            self.index = faiss.IndexFlatIP(dim)
            self.chunk_ids = []

    def add(self, vectors: np.ndarray, chunk_ids: List[int]) -> None:
        self.index.add(vectors)
        self.chunk_ids.extend(chunk_ids)
        self.save()

    def search(self, query_vector: np.ndarray, top_k: int = TOP_K_DEFAULT) -> List[Tuple[int, float]]:
        if self.index.ntotal == 0:
            return []
        top_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector.reshape(1, -1), top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunk_ids[idx], float(score)))
        return results

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self.index, str(self.index_path))
        np.save(self.meta_path, np.array(self.chunk_ids, dtype="int64"))

    def remove_file_vectors(self, chunk_ids_to_remove: List[int]) -> None:
        """Rebuild the index without the given chunk ids (FAISS flat index has no direct delete)."""
        if not chunk_ids_to_remove:
            return
        keep_mask = [cid not in set(chunk_ids_to_remove) for cid in self.chunk_ids]
        if all(keep_mask):
            return
        kept_ids = [cid for cid, keep in zip(self.chunk_ids, keep_mask) if keep]
        if kept_ids:
            kept_vectors = np.vstack(
                [self.index.reconstruct(i) for i, keep in enumerate(keep_mask) if keep]
            )
        else:
            kept_vectors = np.zeros((0, self.dim), dtype="float32")
        new_index = self._faiss.IndexFlatIP(self.dim)
        if len(kept_ids):
            new_index.add(kept_vectors)
        self.index = new_index
        self.chunk_ids = kept_ids
        self.save()


# ----------------------------------------------------------------------------
# Step 9-11: Mistral LLM (Hugging Face, gated model via access token)
# ----------------------------------------------------------------------------


class MistralLLM:
    _instance = None

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        hf_token: Optional[str] = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 512,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        token = get_hf_token(hf_token)
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        quant_config = None
        if load_in_4bit and torch.cuda.is_available():
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            token=token,
            quantization_config=quant_config,
            device_map="auto" if torch.cuda.is_available() else None,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        if not torch.cuda.is_available():
            self.model.to("cpu")
        self.model.eval()
        self._torch = torch

    @classmethod
    def get(cls, **kwargs) -> "MistralLLM":
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"},
        ]
        # Newer transformers return BatchEncoding from apply_chat_template(return_tensors="pt"),
        # which breaks model.generate(...).shape. Build a plain text prompt, then tokenize.
        prompt_text = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        encoded = self.tokenizer(prompt_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        input_len = encoded["input_ids"].shape[-1]

        with self._torch.no_grad():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0][input_len:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


# ----------------------------------------------------------------------------
# Step 12: Structured RAG answer
# ----------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an enterprise knowledge assistant. Answer the user's question using ONLY the
information contained in the provided document excerpts (context). If the answer is not present in the
context, say so explicitly instead of guessing. Reply in the same language as the question (Arabic or
English). Respond with a single valid JSON object and nothing else, using exactly this schema:

{
  "answer": "<your answer>",
  "confidence": <float between 0 and 1>,
  "sources": ["<file_name (Page X)>", ...]
}
"""


def _build_context(chunks_with_scores: List[Tuple[Dict[str, Any], float]]) -> str:
    blocks = []
    for meta, score in chunks_with_scores:
        page_info = f", Page {meta['page']}" if meta.get("page") else ""
        blocks.append(f"[{meta['file_name']}{page_info}] {meta['text']}")
    return "\n\n".join(blocks)


def _parse_llm_json(raw: str, fallback_sources: List[str]) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            data.setdefault("answer", raw)
            data.setdefault("confidence", 0.5)
            data.setdefault("sources", fallback_sources)
            return data
        except json.JSONDecodeError:
            pass
    return {"answer": raw, "confidence": 0.5, "sources": fallback_sources}


@dataclass
class RAGAnswer:
    answer: str
    confidence: float
    sources: List[str]
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"answer": self.answer, "confidence": self.confidence, "sources": self.sources}


# ----------------------------------------------------------------------------
# Orchestration: the full pipeline
# ----------------------------------------------------------------------------


class RAGPipeline:
    def __init__(
        self,
        hf_token: Optional[str] = None,
        db_path: Path = DEFAULT_DB_PATH,
        index_path: Path = DEFAULT_INDEX_PATH,
        meta_path: Path = DEFAULT_INDEX_META_PATH,
        load_llm: bool = True,
    ):
        ensure_dirs()
        self.store = MetadataStore(db_path=db_path)
        self.embedder = EmbeddingModel.get()
        self.vectors = VectorStore(dim=self.embedder.dim, index_path=index_path, meta_path=meta_path)
        self.llm = MistralLLM.get(hf_token=hf_token) if load_llm else None

    # -- Ingestion --------------------------------------------------------

    def ingest_file(self, file_path: str, original_name: Optional[str] = None) -> Dict[str, Any]:
        file_name = original_name or Path(file_path).name
        file_type = detect_file_type(file_name)

        if self.store.file_exists(file_name):
            self.delete_file(file_name)

        pages = extract_text(file_path, file_type)
        chunks = chunk_pages(pages, file_name=file_name, file_type=file_type)
        if not chunks:
            return {"file_name": file_name, "file_type": file_type, "num_chunks": 0, "status": "empty"}

        chunk_ids = self.store.insert_chunks(chunks)
        vectors = self.embedder.encode([c.text for c in chunks])
        self.vectors.add(vectors, chunk_ids)

        return {
            "file_name": file_name,
            "file_type": file_type,
            "num_chunks": len(chunks),
            "status": "ok",
        }

    def delete_file(self, file_name: str) -> None:
        rows = self.store.search_by_filename(file_name)
        ids = rows[rows["file_name"] == file_name]["chunk_id"].tolist()
        self.vectors.remove_file_vectors(ids)
        self.store.delete_file(file_name)

    # -- Question answering ------------------------------------------------

    def ask(self, question: str, top_k: int = TOP_K_DEFAULT) -> RAGAnswer:
        q_vector = self.embedder.encode([question])[0]
        hits = self.vectors.search(q_vector, top_k=top_k)
        if not hits:
            return RAGAnswer(
                answer="The knowledge base is empty. Please upload documents first.",
                confidence=0.0,
                sources=[],
            )

        chunk_ids = [cid for cid, _ in hits]
        scores = [score for _, score in hits]
        metas = self.store.get_chunks_by_ids(chunk_ids)
        by_id = {m["chunk_id"]: m for m in metas}
        ordered = [(by_id[cid], score) for cid, score in zip(chunk_ids, scores) if cid in by_id]

        context = _build_context(ordered)
        fallback_sources = sorted(
            {f"{m['file_name']}" + (f" (Page {m['page']})" if m.get("page") else "") for m, _ in ordered}
        )

        if self.llm is None:
            avg_score = float(np.mean(scores)) if scores else 0.0
            return RAGAnswer(
                answer=context[:1000],
                confidence=max(0.0, min(1.0, avg_score)),
                sources=fallback_sources,
                retrieved_chunks=[m for m, _ in ordered],
            )

        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
        raw = self.llm.generate(SYSTEM_PROMPT, user_prompt)
        parsed = _parse_llm_json(raw, fallback_sources)

        avg_score = float(np.mean(scores)) if scores else 0.0
        llm_confidence = parsed.get("confidence", avg_score)
        try:
            confidence = max(0.0, min(1.0, float(llm_confidence)))
        except (TypeError, ValueError):
            confidence = max(0.0, min(1.0, avg_score))

        return RAGAnswer(
            answer=str(parsed.get("answer", raw)),
            confidence=confidence,
            sources=parsed.get("sources") or fallback_sources,
            retrieved_chunks=[m for m, _ in ordered],
        )

    # -- Search tab ---------------------------------------------------------

    def search_by_filename(self, query: str) -> pd.DataFrame:
        return self.store.search_by_filename(query)

    def search_by_keyword(self, query: str) -> pd.DataFrame:
        return self.store.search_by_keyword(query)

    def search_semantic(self, query: str, top_k: int = TOP_K_DEFAULT) -> pd.DataFrame:
        q_vector = self.embedder.encode([query])[0]
        hits = self.vectors.search(q_vector, top_k=top_k)
        if not hits:
            return pd.DataFrame(columns=["chunk_id", "file_name", "file_type", "page", "language", "text", "score"])
        chunk_ids = [cid for cid, _ in hits]
        scores = {cid: score for cid, score in hits}
        metas = self.store.get_chunks_by_ids(chunk_ids)
        for m in metas:
            m["score"] = scores.get(m["chunk_id"], 0.0)
        return pd.DataFrame(metas).sort_values("score", ascending=False)

    # -- Knowledge base tab --------------------------------------------------

    def list_files(self) -> pd.DataFrame:
        return self.store.list_files()

    def knowledge_base_stats(self) -> Dict[str, Any]:
        return self.store.knowledge_base_stats()
