"""Safe, bounded file loading shared by the lexical and vector providers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

DEFAULT_INCLUDE_PATHS = (".",)

SUPPORTED_SUFFIXES = {".md", ".rst", ".txt", ".py", ".yaml", ".yml", ".toml", ".json"}
IGNORED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".deer-flow",
    "sandbox",
    "outputs",
    "logs",
    "dist",
    "build",
    "coverage",
    "user-data",
}
IGNORED_FILES = {"config.yaml", "extensions_config.json", "secrets", "credentials", "secrets.yaml", "credentials.json"}
MAX_FILES = 5000
MAX_FILE_BYTES = 1_000_000
MAX_CORPUS_BYTES = 100_000_000


@dataclass(frozen=True)
class CorpusDocument:
    relative_path: str
    content: str


def validate_int(name: str, value: Any, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _normalize_include_paths(include_paths: object | None) -> tuple[str, ...]:
    if include_paths is None:
        return DEFAULT_INCLUDE_PATHS
    if not isinstance(include_paths, (list, tuple)) or not include_paths:
        raise ValueError("include_paths must be a non-empty list of corpus-relative paths")

    normalized: list[str] = []
    for raw_path in include_paths:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("include_paths must contain non-empty relative paths")
        value = raw_path.strip()
        posix_path = PurePosixPath(value)
        windows_path = PureWindowsPath(value)
        if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive or "\\" in value or ".." in posix_path.parts:
            raise ValueError("include_paths must stay inside corpus_path and use forward slashes")
        normalized.append(posix_path.as_posix())
    return tuple(dict.fromkeys(normalized))


def _sensitive_file(path: Path) -> bool:
    name = path.name.casefold()
    return name in IGNORED_FILES or name.startswith((".env", "secret.", "secrets.", "credential.", "credentials."))


def _eligible_file(path: Path) -> bool:
    return path.suffix.casefold() in SUPPORTED_SUFFIXES and not _sensitive_file(path) and not path.is_symlink()


def load_corpus_documents(corpus_path: str | Path, *, include_paths: object | None = None) -> list[CorpusDocument]:
    """Load only explicitly selected, bounded, UTF-8 text files under a corpus root."""
    root = Path(corpus_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError("Configured developer knowledge corpus does not exist")
    if not root.is_dir():
        raise NotADirectoryError("Configured developer knowledge corpus must be a directory")

    selected = _normalize_include_paths(include_paths)
    documents: list[CorpusDocument] = []
    seen: set[Path] = set()
    files_seen = 0
    corpus_bytes = 0

    def add_file(path: Path) -> None:
        nonlocal files_seen, corpus_bytes
        if not _eligible_file(path):
            return
        resolved = path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError("Configured include path resolves outside corpus_path") from exc
        if resolved in seen:
            return
        seen.add(resolved)
        try:
            size = resolved.stat().st_size
        except OSError:
            return
        if size <= 0 or size > MAX_FILE_BYTES:
            return
        files_seen += 1
        corpus_bytes += size
        if files_seen > MAX_FILES or corpus_bytes > MAX_CORPUS_BYTES:
            raise ValueError("Configured corpus exceeds the local index safety limit")
        try:
            content = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return
        relative_path = resolved.relative_to(root).as_posix()
        documents.append(CorpusDocument(relative_path=relative_path, content=content))

    for relative_path in selected:
        candidate = root / Path(*PurePosixPath(relative_path).parts)
        if not candidate.exists():
            raise FileNotFoundError(f"Configured developer knowledge path does not exist: {relative_path}")
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError("Configured include path resolves outside corpus_path") from exc
        if candidate.is_symlink():
            raise ValueError("Configured include paths must not be symlinks")
        if resolved.is_file():
            add_file(resolved)
            continue
        if not resolved.is_dir():
            raise ValueError(f"Configured developer knowledge path is not a file or directory: {relative_path}")

        for directory, subdirectories, filenames in os.walk(resolved, topdown=True, followlinks=False):
            current = Path(directory)
            subdirectories[:] = sorted(name for name in subdirectories if name.casefold() not in IGNORED_DIRECTORIES and not (current / name).is_symlink())
            for filename in sorted(filenames):
                add_file(current / filename)

    return documents
