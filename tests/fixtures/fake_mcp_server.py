from __future__ import annotations

import json
import sys


def _read_message() -> dict:
    content_length = None
    while True:
        line = sys.stdin.buffer.readline()
        if line == b"":
            raise EOFError
        if line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("ascii").strip()
        if decoded.lower().startswith("content-length:"):
            content_length = int(decoded.split(":", 1)[1].strip())
    if content_length is None:
        raise RuntimeError("Missing Content-Length")
    payload = sys.stdin.buffer.read(content_length)
    return json.loads(payload.decode("utf-8"))


def _write_message(payload: dict) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
    sys.stdout.buffer.write(header + encoded)
    sys.stdout.buffer.flush()


def _handle_request(message: dict) -> None:
    method = message.get("method")
    request_id = message.get("id")
    if request_id is None:
        return
    if method == "initialize":
        _write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "fake-mcp", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            }
        )
        return
    if method == "tools/list":
        _write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "tools": [
                        {
                            "name": "get-current-page",
                            "inputSchema": {"type": "object", "required": []},
                        },
                        {
                            "name": "get-selected-shapes",
                            "inputSchema": {"type": "object", "required": []},
                        },
                        {
                            "name": "get-device-size-presets",
                            "inputSchema": {"type": "object", "required": []},
                        },
                    ]
                },
            }
        )
        return
    if method == "tools/call":
        params = message.get("params", {})
        tool_name = params.get("name")
        _write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": f"called:{tool_name}"}],
                    "isError": False,
                },
            }
        )
        return
    _write_message(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Unknown method: {method}"},
        }
    )


def main() -> None:
    while True:
        try:
            message = _read_message()
        except EOFError:
            return
        _handle_request(message)


if __name__ == "__main__":
    main()
