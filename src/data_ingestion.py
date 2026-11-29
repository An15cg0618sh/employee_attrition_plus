"""Data ingestion utilities for original and custom CSV datasets."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ORIGINAL_DATASET_PATH


@dataclass
class IngestionResult:
    """Result container for dataset loading."""

    df: pd.DataFrame | None
    source_name: str
    row_count: int = 0
    col_count: int = 0
    file_hash: str = ""
    dataset_fingerprint: str = ""
    duplicate_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.df is not None and len(self.errors) == 0


def compute_bytes_sha256(raw_bytes: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint for a DataFrame."""
    hasher = hashlib.sha256()
    schema_str = "|".join(f"{col}:{dtype}" for col, dtype in zip(df.columns, df.dtypes))
    hasher.update(f"shape={df.shape};schema={schema_str}".encode("utf-8"))
    if not df.empty:
        row_hashes = pd.util.hash_pandas_object(df, index=False).values
        hasher.update(row_hashes.tobytes())
    return hasher.hexdigest()


def _detect_raw_header_duplicates(text_sample: str) -> list[str]:
    """Detect duplicate column names in the CSV header before pandas mangles them."""
    first_line = text_sample.splitlines()[0] if text_sample.splitlines() else ""
    if not first_line:
        return []
    raw_cols = [c.strip().strip('"').strip("'") for c in first_line.split(",")]
    seen: set[str] = set()
    dups: list[str] = []
    for col in raw_cols:
        if col in seen and col not in dups:
            dups.append(col)
        seen.add(col)
    return dups


def load_csv_bytes(raw_bytes: bytes, source_name: str = "uploaded.csv") -> IngestionResult:
    """Safely parse raw CSV bytes into a DataFrame with validation."""
    if not raw_bytes or len(raw_bytes.strip()) == 0:
        return IngestionResult(
            df=None,
            source_name=source_name,
            errors=["The uploaded CSV file is empty (0 bytes)."],
        )

    file_hash = compute_bytes_sha256(raw_bytes)
    warnings: list[str] = []

    decoded_text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            decoded_text = raw_bytes.decode(encoding)
            if encoding == "latin-1":
                warnings.append("File was decoded using latin-1 fallback encoding.")
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        return IngestionResult(
            df=None,
            source_name=source_name,
            file_hash=file_hash,
            errors=["Unable to decode CSV file. Please save it as UTF-8."],
        )

    raw_dup_cols = _detect_raw_header_duplicates(decoded_text)
    if raw_dup_cols:
        warnings.append(
            f"Duplicate column names detected in header: {', '.join(raw_dup_cols)}. "
            "Pandas renamed duplicates; please deduplicate your CSV header."
        )

    try:
        df = pd.read_csv(io.StringIO(decoded_text))
    except pd.errors.EmptyDataError:
        return IngestionResult(
            df=None,
            source_name=source_name,
            file_hash=file_hash,
            errors=["The CSV file contains no parseable data or columns."],
        )
    except pd.errors.ParserError as exc:
        return IngestionResult(
            df=None,
            source_name=source_name,
            file_hash=file_hash,
            errors=[f"CSV parsing failed: {exc}"],
        )
    except Exception as exc:  # noqa: BLE001
        return IngestionResult(
            df=None,
            source_name=source_name,
            file_hash=file_hash,
            errors=[f"Unexpected error reading CSV: {exc}"],
        )

    if df.empty or df.shape[1] == 0:
        return IngestionResult(
            df=None,
            source_name=source_name,
            file_hash=file_hash,
            errors=["The CSV file has headers but contains 0 data rows."],
        )

    # Strip leading/trailing whitespace from column names
    cleaned_cols = [str(c).strip() for c in df.columns]
    if len(set(cleaned_cols)) != len(cleaned_cols):
        seen_clean: set[str] = set()
        for col in cleaned_cols:
            if col in seen_clean and col not in raw_dup_cols:
                raw_dup_cols.append(col)
            seen_clean.add(col)
    df.columns = cleaned_cols

    fingerprint = compute_dataframe_fingerprint(df)
    return IngestionResult(
        df=df,
        source_name=source_name,
        row_count=int(df.shape[0]),
        col_count=int(df.shape[1]),
        file_hash=file_hash,
        dataset_fingerprint=fingerprint,
        duplicate_columns=raw_dup_cols,
        warnings=warnings,
    )


def load_csv_file(file_or_buffer: Any, source_name: str | None = None) -> IngestionResult:
    """Load a CSV from a file path, Path object, or Streamlit UploadedFile / file-like object."""
    if isinstance(file_or_buffer, (str, Path)):
        path = Path(file_or_buffer)
        name = source_name or path.name
        if not path.exists():
            return IngestionResult(
                df=None,
                source_name=name,
                errors=[f"Dataset file not found: {path}"],
            )
        raw_bytes = path.read_bytes()
        return load_csv_bytes(raw_bytes, source_name=name)

    # File-like object (e.g. Streamlit UploadedFile or BytesIO)
    name = source_name or getattr(file_or_buffer, "name", "uploaded.csv")
    try:
        if hasattr(file_or_buffer, "seek"):
            file_or_buffer.seek(0)
        raw = file_or_buffer.read()
        if isinstance(raw, str):
            raw_bytes = raw.encode("utf-8")
        else:
            raw_bytes = bytes(raw)
    except Exception as exc:  # noqa: BLE001
        return IngestionResult(
            df=None,
            source_name=name,
            errors=[f"Failed to read uploaded file buffer: {exc}"],
        )
    return load_csv_bytes(raw_bytes, source_name=name)


def load_original_dataset(path: str | Path | None = None) -> IngestionResult:
    """Load the preserved original employee attrition dataset."""
    target_path = Path(path) if path is not None else ORIGINAL_DATASET_PATH
    return load_csv_file(target_path, source_name=target_path.name)
