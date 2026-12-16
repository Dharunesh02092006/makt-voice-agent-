"""Reusable ingestion, deduplication, and indexing pipeline for MAKT Multilingual RAG."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable

import faiss
import numpy as np

log = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = PACKAGE_DIR / "knowledge" / "raw"
DEFAULT_PROCESSED_DIR = PACKAGE_DIR / "knowledge" / "processed"
DEFAULT_MODEL_NAME = os.getenv("MAKT_NEW_RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
DEFAULT_DEVICE = os.getenv("MAKT_NEW_RAG_DEVICE", "cpu")

SUPPORTED_EXTENSIONS = {".json", ".jsonl", ".pdf", ".txt", ".md"}

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class IngestionReport:
    """Summary statistics produced by a pipeline rebuild."""

    status: str
    timestamp_utc: str
    raw_dir: str
    processed_dir: str
    model_name: str
    embedding_dim: int
    source_files: list[str]
    raw_records_count: int
    raw_chunks_count: int
    exact_hash_deduped_count: int
    semantic_deduped_count: int
    canonical_chunks_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_for_hash(text: str) -> str:
    """Normalize text for deterministic content-hash deduplication."""
    lowered = text.lower().strip()
    lowered = re.sub(r"\brs\.?\s*", "rs ", lowered)
    lowered = re.sub(r"(?<=\d),(?=\d)", "", lowered)
    cleaned = _PUNCT_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def content_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized text."""
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def _detect_language(text: str, explicit: str | None = None) -> dict[str, Any]:
    if explicit and explicit != "unknown":
        lang = explicit
    elif re.search(r"[\u0B80-\u0BFF]", text):
        lang = "ta"
    elif re.search(r"[\u0900-\u097F]", text):
        lang = "hi"
    else:
        lang = "en"
    return {"detected_language": lang, "source_language": lang}


def _estimate_tokens(text: str) -> int:
    return max(1, len(_TOKEN_RE.findall(text)))


def _split_long_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            split_at = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if split_at > start + max_chars // 2:
                end = split_at + 1
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _extract_pdf_text(path: Path) -> str:
    """Extract text from PDF using pypdf or pymupdf (fitz) if installed."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    except ImportError:
        pass

    try:
        import fitz  # type: ignore

        doc = fitz.open(str(path))
        pages = [page.get_text("text") or "" for page in doc]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    except ImportError:
        log.warning(
            "Skipping PDF %s: neither pypdf nor pymupdf (fitz) is installed.",
            path.name,
        )
        return ""


def _record_from_dict(
    item: dict[str, Any],
    *,
    source_file: str,
    source_format: str,
    default_authority: str = "verified_evidence",
    default_language: str | None = None,
    idx: int = 0,
) -> dict[str, Any] | None:
    if "question" in item and "answer" in item:
        text = f"Q: {str(item['question']).strip()}\nA: {str(item['answer']).strip()}"
    elif "text" in item and str(item["text"]).strip():
        text = str(item["text"]).strip()
    elif "content" in item and str(item["content"]).strip():
        text = str(item["content"]).strip()
    elif "answer" in item and str(item["answer"]).strip():
        text = str(item["answer"]).strip()
    else:
        return None

    keywords = item.get("keywords")
    if isinstance(keywords, list) and keywords:
        kw_str = ", ".join(str(k) for k in keywords if str(k).strip())
        if kw_str:
            text = f"{text}\nKeywords: {kw_str}"

    record_id = str(item.get("id") or f"{source_file}:{idx}")
    return {
        "text": text,
        "source_file": source_file,
        "source_format": source_format,
        "source_record_id": record_id,
        "section": item.get("section"),
        "category": item.get("category"),
        "plan_name": item.get("plan_name"),
        "authority": str(item.get("authority") or default_authority),
        "language": item.get("language") or default_language,
    }


def _load_json_file(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    source_file = path.name
    records: list[dict[str, Any]] = []

    if isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                rec = _record_from_dict(
                    item, source_file=source_file, source_format="json", idx=idx
                )
                if rec:
                    records.append(rec)
        return records

    if isinstance(data, dict):
        authority = str(data.get("authority") or "verified_evidence")
        language = data.get("language")
        for key in ("records", "sections", "items", "chunks", "data"):
            val = data.get(key)
            if isinstance(val, list):
                for idx, item in enumerate(val):
                    if isinstance(item, dict):
                        rec = _record_from_dict(
                            item,
                            source_file=source_file,
                            source_format="json",
                            default_authority=authority,
                            default_language=language,
                            idx=idx,
                        )
                        if rec:
                            records.append(rec)
        if "company" in data and isinstance(data["company"], dict):
            comp = data["company"]
            contact = comp.get("contact") or {}
            lines = [
                f"Company Legal Name: {comp.get('legal_name', '')}",
                f"CIN: {comp.get('cin', '')}",
                f"GSTIN: {comp.get('gstin', '')}",
                f"Incorporation Date: {comp.get('incorporation_date', '')}",
                f"Registered Address: {comp.get('registered_address', '')}",
                f"Directors: {', '.join(comp.get('directors') or [])}",
                f"Services: {', '.join(comp.get('services') or [])}",
                f"Email: {contact.get('email', '')} | Phone: {contact.get('phone', '')} | "
                f"WhatsApp: {contact.get('whatsapp_site_review', '')} | Website: {contact.get('website', '')}",
            ]
            records.append(
                {
                    "text": "\n".join(line for line in lines if line.strip()),
                    "source_file": source_file,
                    "source_format": "json",
                    "source_record_id": "COMPANY-PROFILE",
                    "section": "Company Profile & Legal Identity",
                    "category": "company_info",
                    "plan_name": None,
                    "authority": authority,
                    "language": language,
                }
            )
        elif not records:
            rec = _record_from_dict(
                data,
                source_file=source_file,
                source_format="json",
                default_authority=authority,
                default_language=language,
            )
            if rec:
                records.append(rec)
    return records


def _load_jsonl_file(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        if isinstance(item, dict):
            rec = _record_from_dict(
                item, source_file=path.name, source_format="jsonl", idx=idx
            )
            if rec:
                records.append(rec)
    return records


def _load_text_or_markdown(path: Path, fmt: str) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    sections = re.split(r"(?m)^(?=#{1,3}\s+)", raw_text)
    records: list[dict[str, Any]] = []
    for idx, sec in enumerate(sections):
        sec = sec.strip()
        if not sec:
            continue
        first_line = sec.splitlines()[0].lstrip("#").strip()
        records.append(
            {
                "text": sec,
                "source_file": path.name,
                "source_format": fmt,
                "source_record_id": f"{path.stem}:{idx}",
                "section": first_line[:120] if first_line else path.stem,
                "category": "sales_flow" if "flow" in path.stem.lower() else "documentation",
                "plan_name": None,
                "authority": "verified_evidence",
                "language": None,
            }
        )
    return records


def load_raw_documents(raw_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load all supported files from raw_dir in deterministic order."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw knowledge directory not found: {raw_dir}")

    all_records: list[dict[str, Any]] = []
    source_files: list[str] = []

    for path in sorted(raw_dir.iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue
        source_files.append(path.name)
        if ext == ".json":
            all_records.extend(_load_json_file(path))
        elif ext == ".jsonl":
            all_records.extend(_load_jsonl_file(path))
        elif ext in {".md", ".txt"}:
            all_records.extend(_load_text_or_markdown(path, ext.lstrip(".")))
        elif ext == ".pdf":
            pdf_text = _extract_pdf_text(path)
            if pdf_text:
                all_records.append(
                    {
                        "text": pdf_text,
                        "source_file": path.name,
                        "source_format": "pdf",
                        "source_record_id": f"{path.stem}:0",
                        "section": path.stem,
                        "category": "pdf_document",
                        "plan_name": None,
                        "authority": "verified_evidence",
                        "language": None,
                    }
                )
    return all_records, source_files


def _merge_provenance(existing: dict[str, Any], incoming: dict[str, Any]) -> None:
    prov_list: list[dict[str, Any]] = existing.setdefault("provenance_entries", [])
    entry = {
        "source_file": incoming["source_file"],
        "source_format": incoming["source_format"],
        "source_record_id": incoming["source_record_id"],
    }
    if entry not in prov_list:
        prov_list.append(entry)
    if len(incoming["text"]) > len(existing["text"]):
        existing["text"] = incoming["text"]
    if not existing.get("section") and incoming.get("section"):
        existing["section"] = incoming["section"]
    if not existing.get("plan_name") and incoming.get("plan_name"):
        existing["plan_name"] = incoming["plan_name"]
    if not existing.get("category") and incoming.get("category"):
        existing["category"] = incoming["category"]


def deduplicate_chunks(
    raw_chunks: list[dict[str, Any]],
    *,
    encoder: Callable[[list[str]], np.ndarray] | None = None,
    semantic_threshold: float = 0.90,
) -> tuple[list[dict[str, Any]], int, int]:
    """Run strict content-hash deduplication followed by semantic/normalized deduplication."""
    by_hash: dict[str, dict[str, Any]] = {}
    ordered_unique: list[dict[str, Any]] = []
    exact_deduped = 0

    for chunk in raw_chunks:
        c_hash = content_hash(chunk["text"])
        chunk["content_hash"] = c_hash
        if c_hash in by_hash:
            _merge_provenance(by_hash[c_hash], chunk)
            exact_deduped += 1
        else:
            copied = dict(chunk)
            copied["provenance_entries"] = [
                {
                    "source_file": chunk["source_file"],
                    "source_format": chunk["source_format"],
                    "source_record_id": chunk["source_record_id"],
                }
            ]
            by_hash[c_hash] = copied
            ordered_unique.append(copied)

    semantic_deduped = 0
    if len(ordered_unique) <= 1:
        return ordered_unique, exact_deduped, semantic_deduped

    # Compute token sets for lexical overlap guard and embeddings for semantic similarity
    token_sets = [set(_TOKEN_RE.findall(normalize_for_hash(c["text"]))) for c in ordered_unique]
    embeddings: np.ndarray | None = None
    if encoder is not None:
        embeddings = encoder([c["text"] for c in ordered_unique])

    kept: list[dict[str, Any]] = []
    kept_indices: list[int] = []

    for i, candidate in enumerate(ordered_unique):
        merged = False
        for k_pos, j in enumerate(kept_indices):
            # Token Jaccard similarity check
            union = token_sets[i] | token_sets[j]
            jaccard = len(token_sets[i] & token_sets[j]) / len(union) if union else 0.0
            sem_sim = 0.0
            if embeddings is not None:
                sem_sim = float(np.dot(embeddings[i], embeddings[j]))

            if jaccard >= 0.80 or (sem_sim >= semantic_threshold and jaccard >= 0.45):
                _merge_provenance(kept[k_pos], candidate)
                semantic_deduped += 1
                merged = True
                break
        if not merged:
            kept.append(candidate)
            kept_indices.append(i)

    return kept, exact_deduped, semantic_deduped


def load_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
) -> Any:
    """Load SentenceTransformer BGE-M3 preferring local cache."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device=device)


def make_batch_encoder(model: Any) -> Callable[[list[str]], np.ndarray]:
    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        arr = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(arr, dtype=np.float32)

    return _encode


def rebuild_index(
    *,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
    model: Any | None = None,
    semantic_threshold: float = 0.90,
) -> IngestionReport:
    """Ingest raw_dir, deduplicate, embed with BGE-M3, and write FAISS + BM25 artifacts."""
    from makt_multilingual_rag.retriever import tokenize_multilingual

    resolved_raw = (raw_dir or DEFAULT_RAW_DIR).expanduser().resolve()
    resolved_processed = (processed_dir or DEFAULT_PROCESSED_DIR).expanduser().resolve()
    resolved_processed.mkdir(parents=True, exist_ok=True)

    raw_records, source_files = load_raw_documents(resolved_raw)
    raw_chunks: list[dict[str, Any]] = []
    for rec in raw_records:
        for part_idx, part in enumerate(_split_long_text(rec["text"])):
            c = dict(rec)
            c["text"] = part
            if part_idx > 0:
                c["source_record_id"] = f"{rec['source_record_id']}#p{part_idx}"
            raw_chunks.append(c)

    if not raw_chunks:
        raise RuntimeError(f"No ingestible chunks found in {resolved_raw}")

    loaded_model = model if model is not None else load_embedding_model(model_name, device)
    encoder = make_batch_encoder(loaded_model)

    canonical_list, exact_deduped, semantic_deduped = deduplicate_chunks(
        raw_chunks,
        encoder=encoder,
        semantic_threshold=semantic_threshold,
    )

    canonical_texts = [c["text"] for c in canonical_list]
    embeddings = encoder(canonical_texts)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(canonical_list):
        raise RuntimeError("Embedding output shape mismatch during rebuild.")

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    tokenized_corpus: list[list[str]] = []
    stored_chunks: list[dict[str, Any]] = []
    for idx, c in enumerate(canonical_list):
        chunk_id = f"makt-chunk-{idx + 1:04d}"
        prov_entries = c.get("provenance_entries") or []
        prov_summary = "; ".join(
            f"{p['source_file']}:{p['source_record_id']}" for p in prov_entries
        )
        lang_meta = _detect_language(c["text"], c.get("language"))
        stored_chunks.append(
            {
                "chunk_id": chunk_id,
                "chunk_text": c["text"],
                "content_hash": c["content_hash"],
                "source_file": c["source_file"],
                "source_format": c["source_format"],
                "source_record_id": c["source_record_id"],
                "section": c.get("section"),
                "category": c.get("category"),
                "plan_name": c.get("plan_name"),
                "authority": c.get("authority") or "verified_evidence",
                "provenance": prov_summary,
                "provenance_entries": prov_entries,
                "language_metadata": lang_meta,
                "estimated_token_count": _estimate_tokens(c["text"]),
            }
        )
        tokenized_corpus.append(tokenize_multilingual(c["text"]))

    faiss.write_index(index, str(resolved_processed / "faiss_dense.index"))
    np.save(resolved_processed / "embeddings_dense.npy", embeddings)
    (resolved_processed / "chunks.json").write_text(
        json.dumps(stored_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (resolved_processed / "bm25_corpus.json").write_text(
        json.dumps(
            {
                "chunk_ids": [c["chunk_id"] for c in stored_chunks],
                "tokenized_corpus": tokenized_corpus,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report = IngestionReport(
        status="ok",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        raw_dir=str(resolved_raw),
        processed_dir=str(resolved_processed),
        model_name=model_name,
        embedding_dim=dim,
        source_files=source_files,
        raw_records_count=len(raw_records),
        raw_chunks_count=len(raw_chunks),
        exact_hash_deduped_count=exact_deduped,
        semantic_deduped_count=semantic_deduped,
        canonical_chunks_count=len(stored_chunks),
    )
    (resolved_processed / "ingestion_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MAKT Multilingual RAG ingestion pipeline")
    parser.add_argument(
        "command",
        choices=["rebuild", "ingest"],
        help="Rebuild or ingest knowledge/raw into knowledge/processed",
    )
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    args = parser.parse_args(argv)

    report = rebuild_index(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        model_name=args.model,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
