"""File-based memory store backed by the unified Storage interface.

Stores knowledge as markdown files under a ``memory/`` storage namespace. Provides
keyword-based search via ``search_memory`` (registered by MemoryManager).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import TYPE_CHECKING

from typing_extensions import Unpack

from ...memory.extraction.model_extractor import ModelExtractor
from ...memory.extraction.types import ExtractionConfig, ExtractionResult, Extractor, ExtractorContext
from ...memory.types import MemoryEntry, Metadata, SearchOptions
from ...storage.local_file_storage import LocalFileStorage
from ...storage.search.keyword import token_overlap_score, tokenize
from ...storage.storage import StorageSearchResult, _normalize_key, resolve_namespace
from .types import FileMemoryStoreConfig

if TYPE_CHECKING:
    from ...storage.storage import Storage
    from ...types.content import Message

logger = logging.getLogger(__name__)

_DEFAULT_EXTRACTION_PROMPT = (
    "You extract durable facts worth remembering across future conversations"
    " from a transcript.\n\n"
    'Return ONLY a JSON array of objects: {"content": string}.\n\n'
    "Group related facts into a single entry. The first line is a markdown heading"
    ' (e.g. "# User preferences", "# Project setup", "# Team conventions").'
    " Put each fact on its own line below the heading.\n\n"
    "If there is nothing worth remembering, return []."
)

_DEFAULT_MAX_SEARCH_RESULTS = 10
_STORAGE_NAMESPACE = "memory"
_BATCH_SIZE = 8
_MAX_SLUG_LENGTH = 50


def _basename(key: str) -> str:
    """Extract the filename stem (without .md extension) from a storage key."""
    filename = key.rsplit("/", maxsplit=1)[-1]
    return filename.removesuffix(".md")


def _slugify(text: str) -> str:
    """Convert text to a URL-safe kebab-case slug, truncated to 50 characters."""
    slug = text.lower()
    slug = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug = slug.strip()
    slug = re.sub(r"\s+", "-", slug)
    slug = slug[:_MAX_SLUG_LENGTH]
    return slug.rstrip("-")


def _create_key_aware_extractor(storage: Storage) -> Extractor:
    """Create an extractor that injects existing topic headings so the model reuses them."""

    class _KeyAwareExtractor:
        async def extract(
            self, messages: list[Message], context: ExtractorContext | None = None
        ) -> list[ExtractionResult]:
            existing_keys = await storage.list("")
            headings = [_basename(key).replace("-", " ") for key in existing_keys]

            system_prompt = _DEFAULT_EXTRACTION_PROMPT
            if headings:
                system_prompt += (
                    f"\n\nExisting topics: {', '.join(headings)}. "
                    "Reuse an existing topic heading when new facts belong to it."
                )

            return await ModelExtractor(system_prompt=system_prompt).extract(messages, context)

    return _KeyAwareExtractor()


class FileMemoryStore:
    """A file-based memory store backed by the unified Storage interface.

    Knowledge is stored as plain markdown files under a ``memory/`` storage namespace.
    Retrieval uses keyword-based token-overlap scoring against filename and body content.

    The storage backend defaults to :class:`~strands.storage.LocalFileStorage`. Keys are
    auto-scoped under ``memory/<name>/`` (so a store named ``agent-memory`` with the
    default backend writes to ``./.strands/memory/agent-memory/``).

    Example:
        ```python
        from strands import Agent
        from strands.memory import MemoryManager
        from strands.vended_memory_stores.file_memory_store import FileMemoryStore

        memory_store = FileMemoryStore(name="agent-memory")

        agent = Agent(
            model=model,
            memory_manager=MemoryManager(stores=[memory_store], injection=False),
        )
        ```
    """

    def __init__(self, **config: Unpack[FileMemoryStoreConfig]) -> None:
        """Initialize the FileMemoryStore.

        Args:
            **config: Store configuration. See :class:`FileMemoryStoreConfig`.
        """
        self.name: str = config["name"]
        self.writable: bool = config.get("writable", True)
        self.description: str | None = config.get("description")
        self.max_search_results: int | None = config.get("max_search_results")

        raw_storage = config.get("storage") or LocalFileStorage()
        self._storage: Storage = resolve_namespace(raw_storage, f"{_STORAGE_NAMESPACE}/{self.name}")
        self.extraction: ExtractionConfig | bool | None = self._resolve_extraction(config)
        self._write_locks: dict[str, asyncio.Lock] = {}

    def _resolve_extraction(
        self, config: FileMemoryStoreConfig
    ) -> ExtractionConfig | bool | None:
        extraction = config.get("extraction")
        if not extraction:
            return extraction
        if extraction is True:
            return ExtractionConfig(extractor=_create_key_aware_extractor(self._storage))
        extraction_config: ExtractionConfig = extraction
        if "extractor" not in extraction_config or extraction_config.get("extractor") is None:
            return {**extraction_config, "extractor": _create_key_aware_extractor(self._storage)}
        return extraction_config

    async def search(self, query: str, options: SearchOptions | None = None) -> list[MemoryEntry]:
        """Search knowledge files by keyword token-overlap scoring.

        Delegates to the storage backend's ``search()`` when available, or falls
        back to a local keyword scan.

        Args:
            query: Natural-language search query.
            options: Optional search configuration (e.g. max_search_results).

        Returns:
            Top matches ranked by relevance.
        """
        max_results = (
            (options.get("max_search_results") if options else None)
            or self.max_search_results
            or _DEFAULT_MAX_SEARCH_RESULTS
        )

        if hasattr(self._storage, "search"):
            results: list[StorageSearchResult] = await self._storage.search(query)
            entries: list[MemoryEntry] = []
            for result in results[:max_results]:
                data = await self._storage.read(result.key)
                if data:
                    entries.append(
                        MemoryEntry(
                            content=data.decode("utf-8", errors="replace").strip(),
                            metadata={"path": result.key, "score": result.score},
                        )
                    )
            return entries

        return await self._keyword_search(query, max_results)

    async def _keyword_search(self, query: str, max_results: int) -> list[MemoryEntry]:
        """Fallback keyword search scanning all stored files."""
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        all_keys = await self._storage.list("")
        scored: list[tuple[MemoryEntry, int]] = []

        for offset in range(0, len(all_keys), _BATCH_SIZE):
            batch_keys = all_keys[offset : offset + _BATCH_SIZE]
            batch_results = await asyncio.gather(
                *[self._score_key(key, query_tokens) for key in batch_keys],
                return_exceptions=True,
            )
            for result in batch_results:
                if isinstance(result, BaseException):
                    continue
                if result is not None:
                    scored.append(result)

        scored.sort(key=lambda item: item[1], reverse=True)
        return [entry for entry, _ in scored[:max_results]]

    async def _score_key(self, key: str, query_tokens: set[str]) -> tuple[MemoryEntry, int] | None:
        """Score a single key against query tokens."""
        try:
            data = await self._storage.read(key)
            if data is None:
                return None

            body = data.decode("utf-8", errors="replace")
            searchable = f"{_basename(key)} {body}"
            score = token_overlap_score(query_tokens, searchable)
            if score == 0:
                return None

            return (
                MemoryEntry(
                    content=body.strip(),
                    metadata={"path": key, "score": score},
                ),
                score,
            )
        except Exception as error:
            logger.debug("key=<%s> | skipped unreadable memory entry: %s", key, error)
            return None

    async def add(self, content: str, metadata: Metadata | None = None) -> str:
        """Add a knowledge entry to the store.

        The filename is derived from the first line of content (slugified, truncated to
        50 chars). If a file with the same slug already exists, new facts (lines after
        the heading) are appended rather than overwriting.

        Args:
            content: The knowledge content to store.
            metadata: Unused; accepted for interface compatibility.

        Returns:
            The canonical storage key the entry was written under.
        """
        lines = content.split("\n")
        first_line = re.sub(r"^#+\s*", "", lines[0])
        slug = _slugify(first_line) or f"entry-{int(time.time() * 1000)}"
        key = _normalize_key(f"{slug}.md").lower()

        lock = self._write_locks.setdefault(key, asyncio.Lock())
        async with lock:
            existing = await self._storage.read(key)
            if existing:
                existing_content = existing.decode("utf-8", errors="replace")
                new_facts = "\n".join(lines[1:]).strip()
                merged = f"{existing_content.rstrip()}\n{new_facts}" if new_facts else existing_content
            else:
                merged = content

            await self._storage.write(key, merged.encode("utf-8"))

        if not self._write_locks.get(key):
            self._write_locks.pop(key, None)

        return key
