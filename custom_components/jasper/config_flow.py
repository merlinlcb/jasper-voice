"""Config flow for the Jasper voice bridge.

the user enters the Radiance endpoint, its API key and the model here. The key is
stored in the HA config entry (it never leaves the HA host and no HA token is
created), which is why the "configure the token myself" preference is honoured:
there is no HA token to configure, only the local model key, entered by hand.
"""

from __future__ import annotations

import logging
from typing import Any

import aiohttp
import voluptuous as vol

from homeassistant.config_entries import ConfigEntry, ConfigFlow, ConfigFlowResult, OptionsFlow
from homeassistant.helpers import config_validation as cv

from .const import (
    CONF_API_KEY,
    CONF_ENDPOINT,
    CONF_HISTORY_TURNS,
    CONF_MATE_ENABLED,
    CONF_MATE_TOKEN,
    CONF_MATE_URL,
    CONF_MAX_TOKENS,
    CONF_SOLIDCRAFT_ENABLED,
    CONF_SOLIDCRAFT_TOKEN,
    CONF_SOLIDCRAFT_URL,
    CONF_MODEL,
    CONF_SYSTEM_PROMPT,
    CONF_TEMPERATURE,
    CONF_TIMEOUT,
    DEFAULT_ENDPOINT,
    DEFAULT_HISTORY_TURNS,
    DEFAULT_MATE_ENABLED,
    DEFAULT_MAX_TOKENS,
    DEFAULT_SOLIDCRAFT_ENABLED,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    DOMAIN,
)

_LOGGER = logging.getLogger(__name__)

STEP_USER_DATA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_ENDPOINT, default=DEFAULT_ENDPOINT): cv.string,
        vol.Required(CONF_MODEL, default=DEFAULT_MODEL): cv.string,
        vol.Required(CONF_API_KEY): cv.string,
        vol.Optional(CONF_TEMPERATURE, default=DEFAULT_TEMPERATURE): vol.Coerce(float),
        vol.Optional(CONF_MAX_TOKENS, default=DEFAULT_MAX_TOKENS): cv.positive_int,
        vol.Optional(CONF_HISTORY_TURNS, default=DEFAULT_HISTORY_TURNS): cv.positive_int,
        vol.Optional(CONF_TIMEOUT, default=DEFAULT_TIMEOUT): cv.positive_int,
        vol.Optional(CONF_SYSTEM_PROMPT, default=DEFAULT_SYSTEM_PROMPT): cv.string,
        vol.Optional(CONF_MATE_ENABLED, default=DEFAULT_MATE_ENABLED): bool,
        vol.Optional(CONF_MATE_URL, default=""): cv.string,
        vol.Optional(CONF_MATE_TOKEN, default=""): cv.string,
        vol.Optional(CONF_SOLIDCRAFT_ENABLED, default=DEFAULT_SOLIDCRAFT_ENABLED): bool,
        vol.Optional(CONF_SOLIDCRAFT_URL, default=""): cv.string,
        vol.Optional(CONF_SOLIDCRAFT_TOKEN, default=""): cv.string,
    }
)


async def _verify_endpoint(user_input: dict[str, Any]) -> tuple[bool, str | None]:
    """Hit /v1/models to confirm the endpoint + key work before saving."""
    url = user_input[CONF_ENDPOINT].rstrip("/") + "/v1/models"
    headers = {"Authorization": f"Bearer {user_input[CONF_API_KEY]}"}
    try:
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url, headers=headers) as resp:
                if resp.status == 200:
                    return True, None
                if resp.status in (401, 403):
                    return False, "auth"
                return False, "cannot_connect"
    except (aiohttp.ClientError, TimeoutError):
        return False, "cannot_connect"
    except Exception:  # noqa: BLE001
        _LOGGER.exception("Jasper config-flow verify failed")
        return False, "cannot_connect"


class JasperConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle the Jasper config flow."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask for the endpoint + key, then verify with a tiny completion."""
        errors: dict[str, str] = {}

        if user_input is not None:
            ok, err = await _verify_endpoint(user_input)
            if ok:
                return self.async_create_entry(title="Jasper", data=user_input)
            errors["base"] = err

        return self.async_show_form(
            step_id="user", data_schema=STEP_USER_DATA_SCHEMA, errors=errors
        )

    @staticmethod
    def async_get_options_flow(config_entry: ConfigEntry) -> "JasperOptionsFlow":
        """Enable the Configure button so the user can edit settings later."""
        return JasperOptionsFlow(config_entry)


class JasperOptionsFlow(OptionsFlow):
    """Edit an existing Jasper entry without re-running setup.

    Every field is pre-filled from the saved config, so editing one value (a
    token, a URL) never means re-hunting the others. The endpoint is only
    re-verified when the endpoint or the API key itself changed — adjusting a
    mate/SolidCraft token should not depend on the model server being awake.
    """

    def __init__(self, config_entry: ConfigEntry) -> None:
        """Keep a handle on the entry being edited."""
        self._entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show the full form pre-filled; save whatever changed."""
        errors: dict[str, str] = {}
        cfg = {**self._entry.data, **self._entry.options}

        if user_input is not None:
            key_changed = (
                user_input.get(CONF_ENDPOINT) != cfg.get(CONF_ENDPOINT)
                or user_input.get(CONF_API_KEY) != cfg.get(CONF_API_KEY)
            )
            if key_changed:
                ok, err = await _verify_endpoint(user_input)
                if not ok:
                    errors["base"] = err or "cannot_connect"
            if not errors:
                return self.async_create_entry(title="", data=user_input)

        # Same schema as first-time setup, but every default comes from what
        # is already saved, so nothing has to be retyped.
        schema = vol.Schema(
            {
                vol.Required(CONF_ENDPOINT, default=cfg.get(CONF_ENDPOINT)): cv.string,
                vol.Required(CONF_MODEL, default=cfg.get(CONF_MODEL)): cv.string,
                vol.Required(CONF_API_KEY, default=cfg.get(CONF_API_KEY)): cv.string,
                vol.Optional(
                    CONF_TEMPERATURE, default=cfg.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE)
                ): vol.Coerce(float),
                vol.Optional(
                    CONF_MAX_TOKENS, default=cfg.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
                ): cv.positive_int,
                vol.Optional(
                    CONF_HISTORY_TURNS,
                    default=cfg.get(CONF_HISTORY_TURNS, DEFAULT_HISTORY_TURNS),
                ): cv.positive_int,
                vol.Optional(
                    CONF_TIMEOUT, default=cfg.get(CONF_TIMEOUT, DEFAULT_TIMEOUT)
                ): cv.positive_int,
                vol.Optional(
                    CONF_SYSTEM_PROMPT,
                    default=cfg.get(CONF_SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT),
                ): cv.string,
                vol.Optional(
                    CONF_MATE_ENABLED, default=bool(cfg.get(CONF_MATE_ENABLED))
                ): bool,
                vol.Optional(CONF_MATE_URL, default=cfg.get(CONF_MATE_URL, "")): cv.string,
                vol.Optional(CONF_MATE_TOKEN, default=cfg.get(CONF_MATE_TOKEN, "")): cv.string,
                vol.Optional(
                    CONF_SOLIDCRAFT_ENABLED,
                    default=bool(cfg.get(CONF_SOLIDCRAFT_ENABLED)),
                ): bool,
                vol.Optional(
                    CONF_SOLIDCRAFT_URL, default=cfg.get(CONF_SOLIDCRAFT_URL, "")
                ): cv.string,
                vol.Optional(
                    CONF_SOLIDCRAFT_TOKEN, default=cfg.get(CONF_SOLIDCRAFT_TOKEN, "")
                ): cv.string,
            }
        )
        return self.async_show_form(
            step_id="init", data_schema=schema, errors=errors
        )