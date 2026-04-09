"""Orchestra MCP server facade exposing RAG and runtime status."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from orchestra_rag.retriever import HybridRetriever


class SearchService(Protocol):
    """Search contract for RAG-backed endpoints."""

    def search(self, namespace: str, query: str, limit: int = 5) -> list[dict[str, str]]:
        """Return top results for the query."""


class RuntimeStateProvider(Protocol):
    """Provides orchestration status summary."""

    def status(self) -> dict[str, str]:
        """Return a lightweight status payload."""


@dataclass(slots=True)
class OrchestraMcpServer:
    """Simple class-oriented facade for MCP tool handlers."""

    search_service: SearchService
    runtime_state_provider: RuntimeStateProvider
    retriever: HybridRetriever | None = None

    def penpot_kb_search(self, query: str, limit: int = 5) -> dict[str, object]:
        return {"results": self.search_service.search("penpot", query, limit=limit), "query": query}

    def design_styles_search(self, query: str, limit: int = 5) -> dict[str, object]:
        return {
            "results": self.search_service.search("design-styles", query, limit=limit),
            "query": query,
        }

    def project_context_search(self, query: str, limit: int = 5) -> dict[str, object]:
        return {
            "results": self.search_service.search("project-context", query, limit=limit),
            "query": query,
        }

    def orchestration_status(self) -> dict[str, str]:
        return self.runtime_state_provider.status()

    def project_kb_record(
        self,
        namespace: str,
        source: str,
        chunks: list[dict[str, Any]],
        reason: str = "",
    ) -> dict[str, object]:
        """Append validated chunks to KB JSON and reload the in-process retriever store."""
        if self.retriever is None:
            return {"ok": False, "error": "kb retriever not configured for writes"}
        from orchestra_rag.kb_write import append_chunks_to_kb_file

        res = append_chunks_to_kb_file(
            self.retriever.kb_root,
            namespace.strip(),
            source.strip(),
            chunks,
            self.retriever.rag,
        )
        if res.ok:
            self.retriever.reload_from_disk()
        out: dict[str, object] = {
            "ok": res.ok,
            "chunks_written": res.chunks_written,
            "error": res.error,
        }
        if res.path is not None:
            out["path"] = str(res.path)
        if reason:
            out["reason"] = reason
        return out
