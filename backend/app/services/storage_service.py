"""Safe UUID-isolated file storage for uploaded papers and analysis artifacts."""

import json
from pathlib import Path
import re
import shutil
from typing import Any, Tuple

from app.core.config import get_settings
from app.core.exceptions import InvalidUploadError

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


def sanitize_filename(filename: str) -> str:
    name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned[:180] or "document"


def validate_upload_bytes(filename: str, content: bytes) -> Tuple[str, str]:
    """Validate extension, size, and magic bytes. Returns (safe_name, source_type)."""
    settings = get_settings()
    if not content:
        raise InvalidUploadError("Uploaded file is empty.")
    if len(content) > settings.max_upload_bytes:
        raise InvalidUploadError(
            f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidUploadError(
            f"Unsupported file extension '{ext}'. Only PDF (.pdf) and plain text (.txt) files are accepted."
        )

    if ext == ".pdf":
        # PDF files must start with %PDF- within first 1024 bytes
        if b"%PDF-" not in content[:1024]:
            raise InvalidUploadError(
                "File does not appear to be a valid PDF (missing %PDF- header)."
            )
        return safe_name, "pdf"

    # TXT validation: ensure decodable text
    try:
        decoded = content.decode("utf-8")
    except UnicodeDecodeError:
        try:
            decoded = content.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise InvalidUploadError("Text file could not be decoded as UTF-8 or Latin-1.") from exc

    if len(decoded.strip()) < 50:
        raise InvalidUploadError("Uploaded text file contains fewer than 50 characters.")
    return safe_name, "txt"


class StorageService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.root = self.settings.storage_path

    def paper_dir(self, paper_id: str) -> Path:
        p = self.root / "papers" / paper_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_original_file(self, paper_id: str, safe_filename: str, content: bytes) -> Path:
        target = self.paper_dir(paper_id) / f"original_{safe_filename}"
        target.write_bytes(content)
        return target

    def save_raw_text(self, paper_id: str, text: str) -> Path:
        target = self.paper_dir(paper_id) / "input_text.txt"
        target.write_text(text, encoding="utf-8")
        return target

    def save_extracted_json(self, paper_id: str, payload: dict) -> Path:
        target = self.paper_dir(paper_id) / "extracted_document.json"
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def save_artifact_json(self, paper_id: str, name: str, payload: Any) -> Path:
        target = self.paper_dir(paper_id) / f"{name}.json"
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def delete_paper_dir(self, paper_id: str) -> None:
        p = self.root / "papers" / paper_id
        if p.exists() and p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
