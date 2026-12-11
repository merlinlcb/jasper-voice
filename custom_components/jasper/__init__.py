"""The Jasper voice-bridge integration.

A custom conversation agent that forwards what a voice satellite heard to a
local OpenAI-compatible inference endpoint (Radiance / Qwen) and speaks the
answer back with a Jasper persona.

No Home Assistant long-lived access token is involved: the agent runs *inside*
HA and talks to HA's own bus, so it needs no external credential. The only
secret is the Radiance API key, which the user enters in the config flow.
"""

from __future__ import annotations

import logging

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse, SupportsResponse
from homeassistant.helpers import config_validation as cv

from .brief import MorningBrief
from .const import DOMAIN, PLATFORMS

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Jasper from a config entry."""
    hass.data.setdefault(DOMAIN, {})
    hass.data[DOMAIN][entry.entry_id] = entry.data
    brief = hass.data[DOMAIN].setdefault("brief", MorningBrief(hass))
    _register_services(hass, brief)

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # Re-read options live if the user edits the entry later.
    entry.async_on_unload(entry.add_update_listener(_async_update_listener))
    return True


def _register_services(hass: HomeAssistant, brief: MorningBrief) -> None:
    """jasper.build_brief (05:25 automation) and jasper.speak_brief (05:40)."""
    if hass.services.has_service(DOMAIN, "build_brief"):
        return

    async def build(call: ServiceCall) -> ServiceResponse:
        return {"text": await brief.build()}

    async def speak(call: ServiceCall) -> None:
        text = await brief.text(rebuild_if_stale=call.data["rebuild_if_stale"])
        await hass.services.async_call(
            "assist_satellite", "announce",
            {"message": text or "I have no brief yet today.", "preannounce": False},
            target={"entity_id": call.data["entity_id"]}, blocking=True,
        )

    hass.services.async_register(
        DOMAIN, "build_brief", build, supports_response=SupportsResponse.OPTIONAL
    )
    hass.services.async_register(
        DOMAIN, "speak_brief", speak,
        schema=vol.Schema({
            vol.Required("entity_id"): cv.entity_ids,
            vol.Optional("rebuild_if_stale", default=True): cv.boolean,
        }),
    )


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unload_ok:
        hass.data[DOMAIN].pop(entry.entry_id, None)
    return unload_ok


async def _async_update_listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Reload when options change."""
    await hass.config_entries.async_reload(entry.entry_id)