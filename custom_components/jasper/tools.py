"""Tool definitions and handlers for the Jasper conversation agent.

Tools are exposed to the local LLM as OpenAI-style function schemas. Each tool
has an async handler that runs *inside* Home Assistant and returns a short
string that is fed back to the model as the tool result. The HA-native tools
below use HA's own state machine and service bus, so — like the rest of the
agent — they need no network hop and no long-lived token.

The registry here is HA-native tools only. Other tool sources are added as
separate *providers* rather than changing the agent loop in conversation.py:

* **mate** (sysmate: mail, calendar, reminders, documents, the desktop) is wired
  by ``mcp_client.MateBridge``, which fetches mate's tools over MCP and maps them
  onto OpenAI schemas. Its schemas are appended to these in ``_run_turn`` and
  dispatched to the bridge by name; ``is_ha_tool`` below is how the loop tells the
  two apart. It is opt-in and degrades gracefully when mate is unreachable.
* **Nod** tooling (lab-gateway, Freshservice, the brief source, Obsidian) is still pending —
  routed through Nod rather than wired directly. See the README "Tools" section.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from homeassistant.core import HomeAssistant

_LOGGER = logging.getLogger(__name__)

# A handler takes HA + the parsed tool arguments and returns a short string the
# model reads as the tool result.
ToolHandler = Callable[[HomeAssistant, dict[str, Any]], Awaitable[str]]


@dataclass(frozen=True)
class Tool:
    """One callable tool: an OpenAI function schema plus its HA handler."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for the arguments object
    handler: ToolHandler

    def openai_schema(self) -> dict[str, Any]:
        """Render as an OpenAI ``tools[]`` entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# --- HA-native tool handlers ---------------------------------------------


async def _get_weather(hass: HomeAssistant, args: dict[str, Any]) -> str:
    """Read a Home Assistant weather entity (optionally filtered by name)."""
    states = hass.states.async_all("weather")
    if not states:
        return "No weather entity is configured in Home Assistant."

    location = (args.get("location") or "").strip().lower()
    chosen = states[0]
    if location:
        for st in states:
            name = (st.attributes.get("friendly_name") or st.entity_id).lower()
            if location in name:
                chosen = st
                break

    attrs = chosen.attributes
    temp = attrs.get("temperature")
    unit = attrs.get("temperature_unit", "")
    label = attrs.get("friendly_name") or chosen.entity_id

    parts = [f"{label}: {chosen.state}, {temp}{unit}.".rstrip(", ")]

    humidity = attrs.get("humidity")
    if humidity is not None:
        parts.append(f"Humidity {humidity}%.")

    forecast = attrs.get("forecast") or []
    if forecast:
        today = forecast[0]
        cond = today.get("condition", "")
        hi = today.get("temperature")
        lo = today.get("templow")
        if cond or hi is not None:
            span = f", {lo} to {hi}{unit}" if lo is not None and hi is not None else ""
            parts.append(f"Today {cond}{span}.".strip())

    return " ".join(parts)


async def _find_entities(hass: HomeAssistant, args: dict[str, Any]) -> str:
    """Find entities whose id or friendly name contains a substring."""
    query = (args.get("query") or "").strip().lower()
    domain = (args.get("domain") or "").strip().lower()

    results: list[str] = []
    for st in hass.states.async_all():
        if domain and not st.entity_id.startswith(domain + "."):
            continue
        name = (st.attributes.get("friendly_name") or "").lower()
        if query and query not in st.entity_id and query not in name:
            continue
        friendly = st.attributes.get("friendly_name") or ""
        results.append(f"{st.entity_id} = {st.state} ({friendly})".strip())
        if len(results) >= 25:
            break

    if not results:
        return "No matching entities found."
    return "; ".join(results)


async def _get_entity_state(hass: HomeAssistant, args: dict[str, Any]) -> str:
    """Return one entity's state and a trimmed set of attributes."""
    entity_id = (args.get("entity_id") or "").strip()
    st = hass.states.get(entity_id)
    if st is None:
        return f"No entity with id {entity_id!r} exists."

    # Keep the useful attributes but keep the string short for the model.
    skip = {"friendly_name"}
    attrs = {k: v for k, v in st.attributes.items() if k not in skip}
    blob = json.dumps(attrs, default=str)[:600]
    friendly = st.attributes.get("friendly_name") or entity_id
    return f"{friendly} ({entity_id}) = {st.state}. Attributes: {blob}"


async def _call_hass_service(hass: HomeAssistant, args: dict[str, Any]) -> str:
    """Call a Home Assistant service (turn on/off, set temperature, etc.)."""
    domain = (args.get("domain") or "").strip()
    service = (args.get("service") or "").strip()
    entity_id = (args.get("entity_id") or "").strip()
    service_data = args.get("service_data") or {}
    if not isinstance(service_data, dict):
        service_data = {}

    if not domain or not service:
        return "Both domain and service are required."

    data = dict(service_data)
    if entity_id and "entity_id" not in data:
        data["entity_id"] = entity_id

    try:
        await hass.services.async_call(domain, service, data, blocking=True)
    except Exception as err:  # noqa: BLE001 - surface any service-call failure
        _LOGGER.warning("Jasper service call %s.%s failed: %s", domain, service, err)
        return f"The service call {domain}.{service} failed: {err}"

    target = f" on {entity_id}" if entity_id else ""
    return f"OK: called {domain}.{service}{target}."


# --- Registry -------------------------------------------------------------

HA_TOOLS: list[Tool] = [
    Tool(
        name="get_weather",
        description=(
            "Get the current weather and short forecast from Home Assistant's "
            "weather entity. Use this for any question about weather instead of "
            "guessing."
        ),
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": (
                        "Optional city or area to pick a matching weather entity "
                        "by name. Leave empty for the default weather."
                    ),
                },
            },
            "required": [],
        },
        handler=_get_weather,
    ),
    Tool(
        name="find_entities",
        description=(
            "Search Home Assistant entities by name or id substring, optionally "
            "limited to a domain (light, switch, climate, sensor, ...). Use this "
            "to discover the entity_id to act on."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Substring to match against entity id or friendly name.",
                },
                "domain": {
                    "type": "string",
                    "description": "Optional domain filter, e.g. light or switch.",
                },
            },
            "required": [],
        },
        handler=_find_entities,
    ),
    Tool(
        name="get_entity_state",
        description="Get the current state and key attributes of one entity.",
        parameters={
            "type": "object",
            "properties": {
                "entity_id": {
                    "type": "string",
                    "description": "Full entity id, e.g. light.kitchen.",
                },
            },
            "required": ["entity_id"],
        },
        handler=_get_entity_state,
    ),
    Tool(
        name="call_hass_service",
        description=(
            "Call a Home Assistant service to control the home, e.g. domain=light "
            "service=turn_on with entity_id=light.kitchen, or domain=climate "
            "service=set_temperature with service_data={\"temperature\": 21}."
        ),
        parameters={
            "type": "object",
            "properties": {
                "domain": {
                    "type": "string",
                    "description": "Integration domain, e.g. light, switch, climate, homeassistant.",
                },
                "service": {
                    "type": "string",
                    "description": "Service name, e.g. turn_on, turn_off, toggle, set_temperature.",
                },
                "entity_id": {
                    "type": "string",
                    "description": "Target entity id, if the service takes one.",
                },
                "service_data": {
                    "type": "object",
                    "description": "Extra service data, e.g. {\"brightness\": 128}.",
                },
            },
            "required": ["domain", "service"],
        },
        handler=_call_hass_service,
    ),
]


def openai_tools() -> list[dict[str, Any]]:
    """Return the tool schemas to send to the model in the ``tools`` field."""
    return [t.openai_schema() for t in HA_TOOLS]


_HA_TOOL_NAMES = frozenset(t.name for t in HA_TOOLS)


def is_ha_tool(name: str) -> bool:
    """True if ``name`` is one of the HA-native tools (not a mate/MCP tool).

    The conversation agent uses this to route a model tool call: HA tools run
    on HA's bus, everything else is forwarded to mate over MCP.
    """
    return name in _HA_TOOL_NAMES


async def dispatch(hass: HomeAssistant, name: str, arguments: str | None) -> str:
    """Run a tool by name and return its string result (never raises)."""
    for tool in HA_TOOLS:
        if tool.name != name:
            continue
        try:
            parsed = json.loads(arguments) if arguments else {}
            if not isinstance(parsed, dict):
                parsed = {}
        except json.JSONDecodeError:
            parsed = {}
        try:
            return await tool.handler(hass, parsed)
        except Exception as err:  # noqa: BLE001 - a bad tool must not kill the turn
            _LOGGER.exception("Jasper tool %s raised", name)
            return f"Tool error: {err}"
    return f"Unknown tool: {name}"