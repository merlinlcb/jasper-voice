"""Minimal MCP client for mate's and SolidCraft's tools, plus a caching bridge.

Jasper runs inside Home Assistant on the HA host (homeassistant.local). The MCP
servers (mate on 127.0.0.1:8761, SolidCraft on 127.0.0.1:8763) bind loopback on
the desktop only, so Jasper reaches them through aihub's wake-proxy (which also
wakes a sleeping desktop). The proxy is a plain forward, so from Jasper's point
of view each server is just an HTTP MCP endpoint.

The client speaks *streamable HTTP* and copes with both server styles:

* mate is stateless (``json_response`` enabled, see ~/sysmate/mcp_server.py):
  a tool list or call is a single JSON-RPC POST — no session, no handshake.
* SolidCraft is sessioned: it refuses requests until an ``initialize``
  handshake has run, then requires the returned ``Mcp-Session-Id`` header on
  every request (verified against the live server).

Session handling is automatic and lazy: if a request fails with a
session-related error the client runs ``initialize``, caches the session id and
retries once. A stateless server therefore never sees an ``initialize`` call,
and an expired session re-handshakes transparently.

The tool list is fetched lazily and cached, because it may cross a wake-proxy
that has to power on the desktop. If a server is unreachable the bridge
degrades to an empty tool set, so Jasper keeps answering with its HA-native
tools.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp

_LOGGER = logging.getLogger(__name__)

# Re-list mate's tools at most this often, so a changing tool set is picked up
# without paying for a (possibly waking) round trip on every utterance.
_REFRESH_SECONDS = 300


class MateMCPError(Exception):
    """Raised when mate's MCP endpoint returns an error or a bad status."""


def _endpoint_url(base: str) -> str:
    """Return the ``/mcp`` URL from a configured base (or already-full) URL.

    Accepts either ``http://host:port`` (we append ``/mcp``) or a full
    ``http://host:port/mcp`` (used as-is).
    """
    base = base.rstrip("/")
    parts = urlsplit(base)
    if parts.path and parts.path != "/":
        return base
    return urlunsplit((parts.scheme, parts.netloc, "/mcp", "", ""))


def _result_text(result: dict[str, Any]) -> str:
    """Join the text blocks of an MCP CallToolResult."""
    parts = [b.get("text", "") for b in (result.get("content") or []) if b.get("type") == "text"]
    return "\n".join(parts)


class MateMCP:
    """A very small MCP streamable-HTTP client.

    Stateless servers (mate) are used as-is; sessioned servers (SolidCraft)
    get an ``initialize`` handshake the first time they ask for one, and the
    cached ``Mcp-Session-Id`` is attached to later requests.
    """

    def __init__(self, base_url: str, token: str, timeout: int = 25) -> None:
        self._url = _endpoint_url(base_url)
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        # DNS-rebinding protection: sessioned MCP servers (SolidCraft) reject
        # requests whose Host header is not loopback with 403 "forbidden Host
        # header". The wake-proxy and desk-tunnel forward Host verbatim, so a
        # request to http://solidcraft.lan:8763 would arrive as
        # Host: proxy-host:18763 and be refused. When the configured URL is
        # not loopback, send the loopback form the server actually bound to;
        # aiohttp honours an explicit Host header (verified on 3.14.5).
        # Keep the port: mate (python MCP SDK) allowlists "127.0.0.1:*" and
        # answers a bare "127.0.0.1" with 421 Invalid Host header, while
        # SolidCraft ignores the port. Verified from the HA host 2026-12-11.
        parts = urlsplit(self._url)
        if (parts.hostname or "") not in ("127.0.0.1", "localhost", "::1"):
            port = parts.port or (443 if parts.scheme == "https" else 80)
            self._headers["Host"] = f"127.0.0.1:{port}"
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._id = 0
        self._session_id: str | None = None

    @staticmethod
    def _is_session_error(status: int, body: str, had_session: bool) -> bool:
        """True when the server is asking for (a new) MCP session."""
        low = body[:400].lower()
        if "session" in low:
            # e.g. SolidCraft's "missing Mcp-Session-Id header" or an
            # expired-session complaint.
            return True
        # A 404 while we believe we have a session means it expired.
        return status == 404 and had_session

    async def _initialize(self) -> None:
        """Run the MCP initialize handshake and cache the session id."""
        self._id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "jasper", "version": "1.0"},
            },
        }
        # No session header on initialize — that is what this establishes.
        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.post(
                self._url, json=payload, headers=dict(self._headers)
            ) as resp:
                body = await resp.text()
                sid = resp.headers.get("Mcp-Session-Id")
                if resp.status != 200:
                    raise MateMCPError(
                        f"MCP initialize HTTP {resp.status}: {body[:200]}"
                    )
        if not sid:
            raise MateMCPError("MCP initialize returned no Mcp-Session-Id header")
        self._session_id = sid

    async def _post(
        self, method: str, params: dict[str, Any], _retry: bool = True
    ) -> dict[str, Any]:
        self._id += 1
        payload = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        headers = dict(self._headers)
        had_session = self._session_id is not None
        if had_session:
            headers["Mcp-Session-Id"] = self._session_id  # type: ignore[arg-type]
        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.post(self._url, json=payload, headers=headers) as resp:
                body = await resp.text()
                status = resp.status
        if _retry and self._is_session_error(status, body, had_session):
            # Sessioned (or newly-sessioned) server: handshake, then retry once.
            await self._initialize()
            return await self._post(method, params, _retry=False)
        if status != 200:
            raise MateMCPError(f"MCP {method} HTTP {status}: {body[:200]}")
        data = json.loads(body)
        if "error" in data:
            err = data["error"]
            raise MateMCPError(f"MCP {method} error: {err.get('message', err)}")
        return data.get("result") or {}

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self._post("tools/list", {})
        return result.get("tools") or []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Call a tool; return (text, isError)."""
        result = await self._post("tools/call", {"name": name, "arguments": arguments})
        return _result_text(result), bool(result.get("isError"))


class MateBridge:
    """Caches mate's tool list and maps it onto OpenAI function schemas.

    Holds the endpoint + Bearer token the user enters in the config flow. The
    bridge is a no-op (disabled) when either is missing or mate is turned off,
    and degrades to an empty tool set when mate is unreachable, so a voice turn
    never blocks on the desktop being awake.
    """

    def __init__(self, base_url: str | None, token: str | None, timeout: int = 25) -> None:
        self._enabled = bool(base_url and token)
        self._client = MateMCP(base_url, token, timeout) if self._enabled else None
        self._cache: list[dict[str, Any]] = []
        self._fetched_at = 0.0

    @property
    def enabled(self) -> bool:
        """True when a mate endpoint + token are configured (may still be down)."""
        return self._enabled

    async def _refresh(self, force: bool = False) -> list[dict[str, Any]]:
        if self._client is None:
            return []
        now = time.monotonic()
        if not force and self._cache and (now - self._fetched_at) < _REFRESH_SECONDS:
            return self._cache
        try:
            self._cache = await self._client.list_tools()
            self._fetched_at = now
        except (MateMCPError, aiohttp.ClientError, TimeoutError) as err:
            _LOGGER.warning("Jasper could not list mate tools: %s", err)
            # Keep any stale cache; back off so a down server is not hammered.
            if not self._cache:
                self._fetched_at = now
        except Exception:  # noqa: BLE001
            _LOGGER.exception("Jasper mate tools/list failed")
        return self._cache

    async def schemas(self) -> list[dict[str, Any]]:
        """mate's tools as OpenAI ``tools[]`` entries (cached)."""
        out: list[dict[str, Any]] = []
        for t in await self._refresh():
            name = t.get("name")
            if not name:
                continue
            schema = t.get("inputSchema") or {"type": "object", "properties": {}}
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": t.get("description", ""),
                        "parameters": schema,
                    },
                }
            )
        return out

    async def names(self) -> set[str]:
        return {t["name"] for t in await self._refresh() if t.get("name")}

    def _coerce(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Decode string values the schema wants as array/object.

        Local models often JSON-encode nested arguments (``"commands": "[...]"``),
        which mate rejects as the wrong type; decode those before sending.
        """
        tool = next((t for t in self._cache if t.get("name") == name), None)
        props = ((tool or {}).get("inputSchema") or {}).get("properties") or {}
        for key, val in list(args.items()):
            want = (props.get(key) or {}).get("type")
            if isinstance(val, str) and want in ("array", "object"):
                try:
                    decoded = json.loads(val)
                except json.JSONDecodeError:
                    continue
                if isinstance(decoded, list if want == "array" else dict):
                    args[key] = decoded
        return args

    async def call(self, name: str, arguments: str | None) -> str:
        """Run a mate tool; return a short string for the model (never raises)."""
        if self._client is None:
            return "mate tools are not configured."
        try:
            parsed = json.loads(arguments) if arguments else {}
            if not isinstance(parsed, dict):
                parsed = {}
        except json.JSONDecodeError:
            parsed = {}
        parsed = self._coerce(name, parsed)
        try:
            text, is_error = await self._client.call_tool(name, parsed)
        except (MateMCPError, aiohttp.ClientError, TimeoutError) as err:
            _LOGGER.warning("Jasper mate call %s failed: %s", name, err)
            return f"The mate tool {name} could not run: {err}"
        except Exception:  # noqa: BLE001
            _LOGGER.exception("Jasper mate call %s raised", name)
            return f"The mate tool {name} failed."
        if is_error and not text:
            return f"The mate tool {name} reported an error."
        return text