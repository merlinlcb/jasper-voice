"""Constants for the Jasper voice-bridge integration."""

from __future__ import annotations

from homeassistant.const import Platform

DOMAIN = "jasper"
PLATFORMS: list[Platform] = [Platform.CONVERSATION]

# Config-entry keys (entered by the user in the config flow).
CONF_ENDPOINT = "endpoint"          # e.g. http://radiance.lan:8090
CONF_API_KEY = "api_key"            # Radiance gate Bearer key
CONF_MODEL = "model"                # e.g. qwen4-35b-a3b-iq4r
CONF_SYSTEM_PROMPT = "system_prompt"
CONF_TEMPERATURE = "temperature"
CONF_MAX_TOKENS = "max_tokens"
CONF_TIMEOUT = "timeout"            # seconds for the HTTP call
CONF_HISTORY_TURNS = "history_turns"  # how many prior turns to feed back

# mate tools over MCP (opt-in). mate binds 127.0.0.1:8761 on the desktop; the
# HA host reaches it through aihub's wake-proxy, so MATE_URL is that proxy's
# base URL and MATE_TOKEN a scoped bearer key (see mcp_client.py).
CONF_MATE_ENABLED = "mate_enabled"
CONF_MATE_URL = "mate_url"          # e.g. http://mate.lan:8761 (wake-proxy LAN listener)
CONF_MATE_TOKEN = "mate_token"      # scoped Bearer key for mate's MCP server

# SolidCraft CAD tools over MCP (opt-in). The desktop runs
# solidcraft-mcp.service (127.0.0.1:8763, headless, Bearer token from
# ~/.config/solidcraft/mcp-token); the HA host reaches it through aihub's
# wake-proxy the same way it reaches mate.
CONF_SOLIDCRAFT_ENABLED = "solidcraft_enabled"
CONF_SOLIDCRAFT_URL = "solidcraft_url"        # e.g. http://solidcraft.lan:8763
CONF_SOLIDCRAFT_TOKEN = "solidcraft_token"    # Bearer token for the MCP server

# Defaults.
DEFAULT_ENDPOINT = "http://radiance.lan:8090"
DEFAULT_MODEL = "qwen4-35b-a3b-iq4r"
DEFAULT_TEMPERATURE = 0.6
DEFAULT_MAX_TOKENS = 300
DEFAULT_TIMEOUT = 60
DEFAULT_HISTORY_TURNS = 6
DEFAULT_MATE_ENABLED = False
DEFAULT_SOLIDCRAFT_ENABLED = False

DEFAULT_SYSTEM_PROMPT = (
    "You are Jasper, the resident voice assistant. You are speaking aloud over a "
    "smart speaker, so your reply is read by a text-to-speech voice. "
    "Rules: answer in at most two short sentences. No markdown, no lists, no "
    "code blocks, no emoji, no preamble like \"Sure\". Be warm, precise and "
    "slightly dry in tone, the way a butler would be. If you do not know, say so "
    "plainly in one sentence."
)