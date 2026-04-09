"""ACP-related integration for Orchestra.

The **Agent Client Protocol** (ACP) is JSON-RPC 2.0 between clients and agents:
``initialize``, optional ``authenticate``, ``session/new`` or ``session/load``,
``session/prompt``, and notifications such as ``session/update``. See
https://agentclientprotocol.com/protocol/overview

This package provides:

- **Registry cache** — fetches metadata from the public ACP registry CDN
  (same ecosystem as ACP).
- **Routing / auth helpers** — backend chain, session file, CLI login probes.
- **CLI subprocess adapters** — run ``cursor-agent`` / ``codex`` as external
  processes. That path is *compatible* with products that speak ACP internally,
  but it is **not** Orchestra speaking JSON-RPC ACP on the wire. A future
  ``stdio`` JSON-RPC client would be needed for full protocol compliance.
"""

from .auth import AcpAuthManager
from .client import AcpProtocolClient
from .registry import AcpRegistryCache
from .resolver import ResolvedBackend, choose_backend, resolve_backend_chain
from .session import AcpSessionStore

__all__ = [
    "AcpAuthManager",
    "AcpProtocolClient",
    "AcpRegistryCache",
    "AcpSessionStore",
    "ResolvedBackend",
    "choose_backend",
    "resolve_backend_chain",
]
