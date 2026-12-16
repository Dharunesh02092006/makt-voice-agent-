"""Fail-closed allowlist for the matched founder-provided Sales Flow source."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from makt_eps_franchise import (
    EPS_FRANCHISE_DATASET_SHA256,
    EPS_FRANCHISE_SOURCE_FILE,
    build_eps_franchise_records,
    load_eps_franchise_dataset,
)


SALES_FLOW_SOURCE_FILE = "EPS_ATM_Voice_Agent_Sales_Flow(1).docx"
SALES_FLOW_SOURCE_FORMAT = "docx"
SALES_FLOW_SOURCE_SHA256 = (
    "51dcfbe3d3e042ee0d0e41a12c03fb129af13a05f674ca07b07ec34297833ffc"
)
FOUNDER_PROVIDED_INDICATIVE = "founder_provided_indicative"
_SUPERSEDED_SALES_FLOW_RECORD_NUMBERS = frozenset(
    {5, 16, 19, 22, 24, 25, 28, 38, 39, 40, 41, 42, 45, 46, 49, 54}
)
SALES_FLOW_CHUNK_IDS = tuple(
    f"EPS_ATM_Voice_Agent_Sales_Flow(1)__r{index:04d}__chunk_0001"
    for index in range(1, 75)
    if index not in _SUPERSEDED_SALES_FLOW_RECORD_NUMBERS
)
_ALLOWED_REVIEW_FLAGS = frozenset(
    {
        "language_provenance_conflict",
        "possible_code_mixing",
        "text_changed_during_cleaning",
    }
)
_ALLOWED_EPS_REVIEW_FLAGS = _ALLOWED_REVIEW_FLAGS | frozenset(
    {"uncertain_language", "unicode_nfc_normalized", "outer_whitespace_trimmed"}
)
_RAW_RECORDS_SHA256 = "17ead4ff6fe1cd4c847f33d10fc7d80d948492640f1dabca448b73da432be9dc"
_CHUNKS_SHA256 = "0537e60ebbcbe7f530b49659aaae0f1c2eb0bbe201afb3d11fa99f114c0c5905"
_RAW_FIELDS = (
    "record_id",
    "source_block_id",
    "source_file",
    "source_format",
    "authority",
    "content_type",
    "text",
)
_CHUNK_FIELDS = (
    "chunk_id",
    "parent_record_id",
    "source_file",
    "source_format",
    "authority",
    "source_block_id",
    "source_record_id",
    "content_type",
    "review_flags",
    "chunk_text",
)


def normalize_source_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _projection_sha256(
    rows: list[dict[str, Any]], fields: tuple[str, ...], key: str
) -> str:
    projection = sorted(
        ({field: row.get(field) for field in fields} for row in rows),
        key=lambda row: row[key],
    )
    serialized = json.dumps(
        projection,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def source_manifest_entry_is_allowed(entry: Mapping[str, Any]) -> bool:
    return (
        entry.get("source_file") == SALES_FLOW_SOURCE_FILE
        and entry.get("source_format") == SALES_FLOW_SOURCE_FORMAT
        and entry.get("sha256") == SALES_FLOW_SOURCE_SHA256
    )


def eps_franchise_manifest_entry_is_allowed(entry: Mapping[str, Any]) -> bool:
    return (
        entry.get("source_file") == EPS_FRANCHISE_SOURCE_FILE
        and entry.get("source_format") == "json"
        and entry.get("sha256") == EPS_FRANCHISE_DATASET_SHA256
    )


@lru_cache(maxsize=4)
def _load_sales_flow_records(
    project_dir: str, processed_dir: str
) -> dict[str, dict[str, Any]] | None:
    project_path = Path(project_dir)
    processed_path = Path(processed_dir)
    expected_processed = project_path / "knowledge" / "processed"
    if processed_path.resolve() != expected_processed.resolve():
        return None

    raw_path = (
        project_path
        / "knowledge"
        / "raw"
        / "MAKT_EPS_ATM_Unified_Structured_Dataset_All_Sources_v1.json"
    )
    chunks_path = expected_processed / "chunked_knowledge_v1.json"
    try:
        raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
        chunk_data = json.loads(chunks_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    if not isinstance(raw_data, dict) or not isinstance(chunk_data, dict):
        return None
    documents = raw_data.get("documents")
    if not isinstance(documents, list):
        return None
    source_entries = [
        entry
        for entry in documents
        if isinstance(entry, dict)
        and entry.get("source_file") == SALES_FLOW_SOURCE_FILE
    ]
    if len(source_entries) != 1:
        return None
    source_entry = source_entries[0]
    if not source_manifest_entry_is_allowed(source_entry):
        return None
    source_blocks = source_entry.get("blocks")
    if not isinstance(source_blocks, list) or len(source_blocks) != 74:
        return None

    raw_records = source_entry.get("knowledge_records")
    if not isinstance(raw_records, list) or len(raw_records) != len(
        SALES_FLOW_CHUNK_IDS
    ):
        return None
    if any(not isinstance(record, dict) for record in raw_records):
        return None
    if any(not isinstance(record.get("record_id"), str) for record in raw_records):
        return None
    if _projection_sha256(raw_records, _RAW_FIELDS, "record_id") != _RAW_RECORDS_SHA256:
        return None
    expected_parent_ids = {
        chunk_id.removesuffix("__chunk_0001") for chunk_id in SALES_FLOW_CHUNK_IDS
    }
    if {record.get("record_id") for record in raw_records} != expected_parent_ids:
        return None
    if any(
        record.get("authority") != "source_provided_unverified"
        or record.get("source_file") != SALES_FLOW_SOURCE_FILE
        or record.get("source_format") != SALES_FLOW_SOURCE_FORMAT
        for record in raw_records
    ):
        return None

    chunks = chunk_data.get("chunks")
    if not isinstance(chunks, list):
        return None
    if any(not isinstance(chunk, dict) for chunk in chunks):
        return None
    source_chunks = [
        chunk
        for chunk in chunks
        if chunk.get("source_file") == SALES_FLOW_SOURCE_FILE
    ]
    if len(source_chunks) != len(SALES_FLOW_CHUNK_IDS):
        return None
    if any(not isinstance(chunk.get("chunk_id"), str) for chunk in source_chunks):
        return None
    if {chunk.get("chunk_id") for chunk in source_chunks} != set(
        SALES_FLOW_CHUNK_IDS
    ):
        return None
    if _projection_sha256(source_chunks, _CHUNK_FIELDS, "chunk_id") != _CHUNKS_SHA256:
        return None

    records_by_id = {record["record_id"]: record for record in raw_records}
    allowed: dict[str, dict[str, Any]] = {}
    for chunk in source_chunks:
        parent_id = chunk.get("parent_record_id")
        raw_record = records_by_id.get(parent_id)
        if raw_record is None:
            return None
        if (
            chunk.get("authority") != "source_provided_unverified"
            or chunk.get("source_format") != SALES_FLOW_SOURCE_FORMAT
            or chunk.get("source_block_id") != raw_record.get("source_block_id")
            or chunk.get("content_type") != raw_record.get("content_type")
            or not isinstance(chunk.get("chunk_text"), str)
            or not isinstance(raw_record.get("text"), str)
            or normalize_source_text(chunk.get("chunk_text") or "")
            != normalize_source_text(raw_record.get("text") or "")
        ):
            return None
        allowed[chunk["chunk_id"]] = {
            "parent_record_id": parent_id,
            "source_block_id": chunk.get("source_block_id"),
            "source_record_id": chunk.get("source_record_id"),
            "content_type": chunk.get("content_type"),
            "normalized_text": normalize_source_text(chunk.get("chunk_text") or ""),
        }
    return allowed


@lru_cache(maxsize=4)
def _load_eps_franchise_records(
    project_dir: str, processed_dir: str
) -> dict[str, dict[str, Any]] | None:
    project_path = Path(project_dir)
    processed_path = Path(processed_dir)
    expected_processed = project_path / "knowledge" / "processed"
    if processed_path.resolve() != expected_processed.resolve():
        return None

    raw_path = project_path / "knowledge" / "raw" / (
        "MAKT_EPS_ATM_Unified_Structured_Dataset_All_Sources_v1.json"
    )
    dataset_path = project_path / "knowledge" / "raw" / EPS_FRANCHISE_SOURCE_FILE
    chunks_path = expected_processed / "chunked_knowledge_v1.json"
    try:
        raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
        chunk_data = json.loads(chunks_path.read_text(encoding="utf-8"))
        dataset = load_eps_franchise_dataset(dataset_path)
    except (OSError, ValueError):
        return None
    if not isinstance(raw_data, dict) or not isinstance(chunk_data, dict):
        return None
    documents = raw_data.get("documents")
    all_records = raw_data.get("knowledge_records")
    if not isinstance(documents, list) or not isinstance(all_records, list):
        return None
    source_entries = [
        entry
        for entry in documents
        if isinstance(entry, dict)
        and entry.get("source_file") == EPS_FRANCHISE_SOURCE_FILE
    ]
    if len(source_entries) != 1:
        return None
    source_entry = source_entries[0]
    if (
        not eps_franchise_manifest_entry_is_allowed(source_entry)
        or source_entry.get("document_id") != dataset.get("dataset_id")
    ):
        return None

    expected_records = build_eps_franchise_records(dataset)
    source_records = source_entry.get("knowledge_records")
    top_level_records = [
        record
        for record in all_records
        if isinstance(record, dict)
        and record.get("source_file") == EPS_FRANCHISE_SOURCE_FILE
    ]
    if source_records != expected_records or top_level_records != expected_records:
        return None
    counts = source_entry.get("counts")
    if not isinstance(counts, dict) or counts.get("records") != len(expected_records):
        return None
    records_by_id = {record["record_id"]: record for record in expected_records}
    chunks = chunk_data.get("chunks")
    if not isinstance(chunks, list):
        return None
    source_chunks = [
        chunk
        for chunk in chunks
        if isinstance(chunk, dict)
        and chunk.get("source_file") == EPS_FRANCHISE_SOURCE_FILE
    ]
    if not source_chunks:
        return None
    if len({chunk.get("chunk_id") for chunk in source_chunks}) != len(source_chunks):
        return None

    allowed: dict[str, dict[str, Any]] = {}
    seen_indices: dict[str, set[int]] = {}
    for chunk in source_chunks:
        parent_id = chunk.get("parent_record_id")
        raw_record = records_by_id.get(parent_id)
        chunk_id = chunk.get("chunk_id")
        text = chunk.get("chunk_text")
        match = re.fullmatch(r"(.+)__chunk_(\d{4})", str(chunk_id))
        if (
            raw_record is None
            or not isinstance(text, str)
            or not text
            or not match
            or match.group(1) != parent_id
            or normalize_source_text(text)
            not in normalize_source_text(str(raw_record.get("text") or ""))
        ):
            return None
        for field in (
            "source_format",
            "authority",
            "document_id",
            "plan_name",
            "category",
            "source",
            "provenance",
            "information_type",
        ):
            if chunk.get(field) != raw_record.get(field):
                return None
        index = int(match.group(2))
        seen_indices.setdefault(parent_id, set()).add(index)
        flags = chunk.get("review_flags") or []
        if (
            not isinstance(flags, list)
            or any(not isinstance(flag, str) for flag in flags)
            or not set(flags).issubset(_ALLOWED_EPS_REVIEW_FLAGS)
        ):
            return None
        allowed[chunk_id] = {
            "parent_record_id": parent_id,
            "source_record_id": raw_record["source_record_id"],
            "source_block_id": raw_record["source_block_id"],
            "document_id": raw_record["document_id"],
            "plan_name": raw_record["plan_name"],
            "category": raw_record["category"],
            "source": raw_record["source"],
            "provenance": raw_record["provenance"],
            "information_type": raw_record["information_type"],
            "normalized_text": normalize_source_text(text),
        }
    if set(seen_indices) != set(records_by_id):
        return None
    if any(
        indices != set(range(1, max(indices) + 1))
        for indices in seen_indices.values()
    ):
        return None
    return allowed


def load_sales_flow_allowlist(
    project_dir: str | Path, processed_dir: str | Path
) -> dict[str, dict[str, Any]] | None:
    return _load_sales_flow_records(
        str(Path(project_dir).resolve()), str(Path(processed_dir).resolve())
    )


def is_allowlisted_sales_flow_item(
    item: Mapping[str, Any], allowlist: Mapping[str, Mapping[str, Any]]
) -> bool:
    chunk_id = item.get("chunk_id")
    expected = allowlist.get(chunk_id) if isinstance(chunk_id, str) else None
    if expected is None:
        return False
    flags = item.get("review_flags") or ()
    if not isinstance(flags, (list, tuple, set, frozenset)):
        return False
    if any(not isinstance(flag, str) for flag in flags):
        return False
    text = item.get("chunk_text")
    if not isinstance(text, str):
        return False
    return (
        item.get("source_file") == SALES_FLOW_SOURCE_FILE
        and item.get("source_format") == SALES_FLOW_SOURCE_FORMAT
        and item.get("authority") == "source_provided_unverified"
        and item.get("parent_record_id") == expected["parent_record_id"]
        and item.get("source_block_id") == expected["source_block_id"]
        and item.get("source_record_id") == expected["source_record_id"]
        and item.get("content_type") == expected["content_type"]
        and set(flags).issubset(_ALLOWED_REVIEW_FLAGS)
        and normalize_source_text(text) == expected["normalized_text"]
    )


def load_eps_franchise_allowlist(
    project_dir: str | Path, processed_dir: str | Path
) -> dict[str, dict[str, Any]] | None:
    return _load_eps_franchise_records(
        str(Path(project_dir).resolve()), str(Path(processed_dir).resolve())
    )


def is_allowlisted_eps_franchise_item(
    item: Mapping[str, Any], allowlist: Mapping[str, Mapping[str, Any]]
) -> bool:
    chunk_id = item.get("chunk_id")
    expected = allowlist.get(chunk_id) if isinstance(chunk_id, str) else None
    if expected is None:
        return False
    flags = item.get("review_flags") or ()
    text = item.get("chunk_text")
    return (
        item.get("source_file") == EPS_FRANCHISE_SOURCE_FILE
        and item.get("source_format") == "json"
        and item.get("authority") == "source_provided_unverified"
        and item.get("parent_record_id") == expected["parent_record_id"]
        and item.get("source_record_id") == expected["source_record_id"]
        and item.get("source_block_id") == expected["source_block_id"]
        and item.get("document_id") == expected["document_id"]
        and item.get("plan_name") == expected["plan_name"]
        and item.get("category") == expected["category"]
        and item.get("source") == expected["source"]
        and item.get("provenance") == expected["provenance"]
        and item.get("information_type") == expected["information_type"]
        and isinstance(flags, (list, tuple, set, frozenset))
        and all(isinstance(flag, str) for flag in flags)
        and set(flags).issubset(_ALLOWED_EPS_REVIEW_FLAGS)
        and isinstance(text, str)
        and normalize_source_text(text) == expected["normalized_text"]
    )
