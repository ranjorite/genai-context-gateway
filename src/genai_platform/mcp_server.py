"""Model Context Protocol (MCP) tool adapter exposing the JWT-protected Context Gateway."""

from __future__ import annotations

import json
import sys
from typing import Any

from fastapi.testclient import TestClient

from genai_platform.gateway.app import create_app


MCP_TOOLS = [
    {
        "name": "query_context",
        "description": "Search unstructured healthcare reviews & policies with Hybrid RAG and provenance.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 4},
            },
            "required": ["query"],
        },
    },
    {
        "name": "query_sql",
        "description": "Run a read-only SELECT query over hospitals, payers, physicians, and visits.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string"},
                "limit": {"type": "integer", "default": 25},
            },
            "required": ["sql"],
        },
    },
    {
        "name": "get_wait_times",
        "description": "Get live simulated wait time for an authorized hospital (or shortest wait overall).",
        "inputSchema": {
            "type": "object",
            "properties": {"hospital": {"type": "string"}},
        },
    },
    {
        "name": "compliance_report",
        "description": "Retrieve live OWASP LLM Top 10 & NIST AI RMF compliance posture.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class GatewayMCPServer:
    """In-process or stdio MCP JSON-RPC 2.0 server backed by the FastAPI Context Gateway."""

    def __init__(
        self,
        http_client: Any,
        client_id: str = "reference-agent",
        client_secret: str = "local-agent-secret",
    ) -> None:
        self.client = http_client
        self.client_id = client_id
        self.client_secret = client_secret
        self._token: str | None = None

    def _headers(self) -> dict[str, str]:
        if not self._token:
            resp = self.client.post(
                "/auth/token",
                json={"client_id": self.client_id, "client_secret": self.client_secret},
            )
            resp.raise_for_status()
            self._token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {self._token}"}

    def handle_request(self, rpc: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a JSON-RPC 2.0 MCP request (initialize, tools/list, tools/call)."""
        req_id = rpc.get("id")
        method = rpc.get("method", "")
        params = rpc.get("params", {})

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "genai-context-gateway-mcp", "version": "0.1.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments", {})
            headers = self._headers()

            if name == "query_context":
                r = self.client.post("/v1/context/query", headers=headers, json=args)
            elif name == "query_sql":
                r = self.client.post("/v1/context/sql", headers=headers, json=args)
            elif name == "get_wait_times":
                r = self.client.post("/v1/tools/wait-times", headers=headers, json=args)
            elif name == "compliance_report":
                r = self.client.get("/v1/compliance/report", headers=headers)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }

            payload = r.json()
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": r.status_code >= 400,
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def main() -> None:
    """Run MCP server over stdio."""
    app = create_app()
    server = GatewayMCPServer(http_client=TestClient(app))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        response = server.handle_request(json.loads(line))
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
