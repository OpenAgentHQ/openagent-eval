"""BM25 lexical retriever for OpenAgent Eval.

A classic keyword/lexical baseline using ``rank-bm25``. Unlike dense vector
retrievers it needs no embeddings and often serves as the comparison baseline
in RAG evaluations (does the expensive vector retriever actually beat BM25?).
Scores are min-max normalized into ``[0, 1]``.
"""

from __future__ import annotations

import functools
import re
import sys
import unicodedata
from typing import Any

import numpy as np

from openagent_eval.exceptions.provider import (
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document
from openagent_eval.providers.retrievers._documents import document_id, load_documents
from openagent_eval.providers.retrievers._scoring import minmax_normalize

VALID_TOKENIZERS: tuple[str, ...] = ("whitespace", "simple", "word")


@functools.lru_cache(maxsize=1)
def _word_token_regex() -> re.Pattern[str]:
    """Compile a Unicode word tokenizer regex lazily (includes combining marks).

    Built on first use of ``tokenizer="word"`` so importing ``bm25`` pays zero
    Unicode-table scan overhead. Matches word characters plus Unicode combining
    marks (categories ``Mn``, ``Mc``, ``Me``) so scripts such as Hindi, Tamil,
    and Thai preserve vowel signs and diacritics.
    """
    combining_marks = "".join(
        re.escape(chr(cp))
        for cp in range(sys.maxunicode + 1)
        if unicodedata.category(chr(cp)).startswith("M")
    )
    word_char = rf"[\w{combining_marks}]"
    return re.compile(
        rf"{word_char}+(?:['.](?={word_char}){word_char}+)*",
        re.UNICODE,
    )


class BM25Retriever(Retriever):
    """In-memory BM25 retriever (``rank-bm25``)."""

    name: str = "bm25"
    description: str = "BM25 lexical retriever (rank-bm25)"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {"documents", "documents_path", "k", "tokenizer"}
    )

    def __init__(
        self,
        documents: list[dict[str, Any]] | None = None,
        documents_path: str | None = None,
        k: int = 5,
        tokenizer: str = "whitespace",
        **_: Any,
    ) -> None:
        """Initialize the BM25 retriever.

        Args:
            documents: List of ``{"content": str, "metadata"?: dict,
                "id"?: str}`` dicts to index.
            documents_path: Optional path to a JSON list or JSONL file of
                documents (used when ``documents`` is not supplied).
            k: Default number of results to return.
            tokenizer: ``"whitespace"`` (default), ``"simple"`` (lowercased whitespace), or ``"word"`` (lowercased, punctuation-aware).
        """
        if tokenizer not in VALID_TOKENIZERS:
            valid = ", ".join(VALID_TOKENIZERS)
            raise ProviderError(
                message=f"Unknown BM25 tokenizer {tokenizer!r}. Expected one of: {valid}.",
                provider_name=self.name,
            )
        self._raw_docs = documents or load_documents(documents_path)
        self._k = k
        self._tokenizer = tokenizer
        self._indexed = False
        self._bm25 = None
        self._docs: list[Document] = []

    @property
    def document_count(self) -> int:
        """Number of documents loaded for indexing."""
        return len(self._raw_docs)

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text for BM25 indexing/querying."""
        if self._tokenizer == "word":
            normalized = (
                unicodedata.normalize("NFC", text).replace("\u2019", "'").lower()
            )
            return _word_token_regex().findall(normalized)
        if self._tokenizer == "simple":
            return text.lower().split()
        return text.split()

    async def _ensure_index(self) -> None:
        """Build the BM25 index on first use."""
        if self._indexed:
            return
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:  # pragma: no cover - depends on installed dep
            raise ImportError(
                "rank-bm25 is required for the bm25 retriever. "
                "Install it with: pip install openagent-eval[bm25]"
            ) from exc

        try:
            if not self._raw_docs:
                # BM25Okapi([]) raises ZeroDivisionError; an empty corpus is
                # valid (just returns no results) so handle it gracefully.
                self._bm25 = None
                self._docs = []
                self._indexed = True
                return
            corpus = [self._tokenize(d.get("content", "")) for d in self._raw_docs]
            if not any(corpus):
                # Every document produced zero tokens (e.g. punctuation/emoji-only
                # content under tokenizer="word"); BM25Okapi divides by zero avgdl.
                self._bm25 = None
                self._docs = []
                self._indexed = True
                return
            self._bm25 = BM25Okapi(corpus)
            self._docs = [
                Document(
                    content=d.get("content", ""),
                    metadata=d.get("metadata", {}) or {},
                    id=document_id(d),
                )
                for d in self._raw_docs
            ]
            self._indexed = True
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"Failed to build BM25 index: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

    async def retrieve(
        self,
        query: str,
        k: int | None = None,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        """Retrieve the ``k`` highest BM25-scoring documents."""
        k = self._k if k is None else k
        self.validate_inputs(query=query, k=k)
        await self._ensure_index()

        if self._bm25 is None or not self._docs:
            return []

        try:
            # get_scores returns a numpy array; convert to a plain list so the
            # shared min-max normalizer (which checks `if not scores`) works.
            raw_scores = self._bm25.get_scores(self._tokenize(query)).tolist()
            norm = minmax_normalize(raw_scores)
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"BM25 scoring failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        top_k = min(k, len(self._docs))
        if top_k == 0:
            return []
        order = np.argsort(-np.asarray(raw_scores))[:top_k]

        return [
            Document(
                content=self._docs[idx].content,
                metadata=self._docs[idx].metadata,
                score=norm[idx],
                id=self._docs[idx].id,
            )
            for idx in order
        ]
