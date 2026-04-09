from __future__ import annotations

import orchestra_adapters
import orchestra_config
import orchestra_core
import orchestra_mcp
import orchestra_mission
import orchestra_rag
import orchestra_state


def test_package_exports_exist() -> None:
    assert hasattr(orchestra_config, "AppConfig")
    assert hasattr(orchestra_core, "AgentRuntime")
    assert hasattr(orchestra_mcp, "PenpotMcpClient")
    assert hasattr(orchestra_rag, "HybridRetriever")
    assert hasattr(orchestra_adapters, "render_host_config")
    assert hasattr(orchestra_state, "SessionStore")
    assert hasattr(orchestra_mission, "Mission")
