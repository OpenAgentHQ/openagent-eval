"""FAISS retriever adapter for OpenAgent Eval.

Builds (or loads) a local FAISS index from documents embedded with the
configured :class:`~openagent_eval.providers.embedders.base.Embedder` and
performs fast approximate/exact similarity search in process.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document
from openagent_eval.providers.retrievers._documents import document_id, load_documents

if TYPE_CHECKING:
    from openagent_eval.providers.embedders.base import Embedder

_METRICS = ("l2", "ip", "cosine")


class FAISSRetriever(Retriever):
    """Local FAISS (faiss-cpu) dense vector retriever."""

    name: str = "faiss"
    description: str = "FAISS local vector index retriever"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {"documents", "embedder", "index_path", "metric", "k", "documents_path"}
    )

    def __init__(
        self,
        documents: list[dict[str, Any]] | None = None,
        embedder: Embedder | None = None,
        index_path: str | None = None,
        metric: str = "l2",
        k: int = 5,
        documents_path: str | None = None,
        **_: Any,
    ) -> None:
        """Initialize the FAISS retriever.

        Args:
            documents: Documents to index (``{"content", "metadata"?, "id"?}``).
            embedder: Required embedder for query/document vectors.
            index_path: Optional path to a prebuilt ``.index`` file to load
                instead of embedding the documents. The documents are still
                required, in the order they were added to the index.
            metric: ``"l2"``, ``"ip"`` (inner product) or ``"cosine"``, in any
                case. ``"cosine"`` L2-normalizes the vectors.
            k: Default number of results.
            documents_path: Optional path to a JSON list or JSONL file of
                documents (used when ``documents`` is not supplied).

        Raises:
            ProviderConnectionError: If no embedder is supplied.
            ProviderError: If ``metric`` is unknown, or ``index_path`` is
                given without documents.
        """
        if embedder is None:
            raise ProviderConnectionError(
                message="FAISSRetriever requires an embedder (set retriever.embedder)",
                provider_name=self.name,
            )
        self._metric = str(metric).lower()
        if self._metric not in _METRICS:
            raise ProviderError(
                message=(
                    f"Unknown FAISS metric {metric!r}. "
                    f"Accepted values: {', '.join(_METRICS)}"
                ),
                provider_name=self.name,
            )
        self._embedder = embedder
        self._raw_docs = documents or load_documents(documents_path)
        if index_path and not self._raw_docs:
            raise ProviderError(
                message=(
                    "FAISS index_path needs the indexed text: add documents or "
                    "documents_path (the index file stores no text)"
                ),
                provider_name=self.name,
            )
        self._index_path = index_path
        self._k = k
        self._index: Any = None
        self._docs: list[Document] = []

    @property
    def document_count(self) -> int:
        """Number of documents loaded for indexing."""
        return len(self._raw_docs)

    def _to_matrix(self, vectors: list[list[float]]) -> np.ndarray:
        """Convert vectors to float32, L2-normalizing them for cosine."""
        matrix = np.asarray(vectors, dtype="float32")
        if self._metric != "cosine":
            return matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        normalized: np.ndarray = matrix / np.where(norms == 0, 1.0, norms)
        return normalized

    async def _build_index(self, faiss: Any) -> Any:
        """Embed the documents into a new flat index."""
        texts = [d.get("content", "") for d in self._raw_docs]
        vectors = self._to_matrix(await self._embedder.embed(texts))
        flat = faiss.IndexFlatL2 if self._metric == "l2" else faiss.IndexFlatIP
        index = flat(vectors.shape[1])
        index.add(vectors)
        return index

    async def _ensure_index(self) -> None:
        """Build or load the FAISS index.

        Raises:
            ProviderExecutionError: If the index can't be built or loaded, or
                a loaded index doesn't match the number of documents.
        """
        if self._index is not None or not self._raw_docs:
            return
        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - depends on installed dep
            raise ImportError(
                "faiss-cpu is required for the faiss retriever. "
                "Install it with: pip install openagent-eval[faiss]"
            ) from exc

        try:
            if self._index_path:
                index = faiss.read_index(self._index_path)
            else:
                index = await self._build_index(faiss)
            docs = [
                Document(
                    content=d.get("content", ""),
                    metadata=d.get("metadata", {}) or {},
                    id=document_id(d),
                )
                for d in self._raw_docs
            ]
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"Failed to build/load FAISS index: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        if index.ntotal != len(docs):
            raise ProviderExecutionError(
                message=(
                    f"FAISS index holds {index.ntotal} vectors but there are "
                    f"{len(docs)} documents"
                ),
                provider_name=self.name,
            )
        self._index, self._docs = index, docs

    def _document_at(self, idx: int) -> Document:
        """Return the document for an index id.

        Raises:
            ProviderExecutionError: If a prebuilt index uses its own ids.
        """
        if not 0 <= idx < len(self._docs):
            raise ProviderExecutionError(
                message=(
                    f"FAISS index returned id {idx} but there are "
                    f"{len(self._docs)} documents. Ids must be document "
                    "positions, starting at 0; build the index without custom ids"
                ),
                provider_name=self.name,
            )
        return self._docs[idx]

    async def retrieve(
        self,
        query: str,
        k: int | None = None,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        """Embed the query and search the FAISS index."""
        k = self._k if k is None else k
        self.validate_inputs(query=query, k=k)
        await self._ensure_index()
        if self._index is None or self._index.ntotal == 0:
            return []

        try:
            qvec = self._to_matrix([await self._embedder.embed_query(query)])
            scores, indices = self._index.search(qvec, min(k, self._index.ntotal))
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"FAISS search failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        documents: list[Document] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx == -1:  # FAISS found fewer than k results
                continue
            # FAISS returns distances; normalize to [0,1] (higher = better).
            norm = 1.0 / (1.0 + float(score)) if self._metric == "l2" else float(score)
            doc = self._document_at(int(idx))
            documents.append(
                Document(
                    content=doc.content,
                    metadata=doc.metadata,
                    score=max(0.0, min(1.0, norm)),
                    id=doc.id,
                )
            )
        return documents
