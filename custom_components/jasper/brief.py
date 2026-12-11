"""Jasper's spoken morning brief (built and spoken by Home Assistant).

Built at 05:25 by an HA automation (``jasper.build_brief``), spoken on the Echo
Dot at 05:40 (``jasper.speak_brief``), and replayed on request ("Jasper,
recall"). The text is kept in an HA Store, so it survives restarts.

Sources (settings and credentials in /config/jasper_brief.json, mode 600):

* ``brief_url`` + ``/brief`` (optional): any HTTP endpoint returning plain text
  with calendar, reminders, tasks and a homelab summary.
* HA ``weather.forecast_home``: current conditions and today's forecast.
* FreshRSS Google Reader API (optional): last ~18 h of headlines from the
  categories in NEWS_LABELS.
* A read-only ticket gateway (optional, ``freshservice_url`` + ``freshservice_token``): open + pending
  ticket count, weekdays only.
* Any OpenAI-compatible model (``llm_url`` / ``llm_key``) words the lab
  section and the two-sentence news synopsis.

Every source is optional: a failure drops that section (or falls back to a
plain-text version) instead of losing the whole brief.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any
from urllib.parse import quote

import aiohttp

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

_LOGGER = logging.getLogger(__name__)

CONFIG_FILE = "jasper_brief.json"
STORE_KEY = "jasper.brief"
WEATHER_ENTITY = "weather.forecast_home"
NEWS_LABELS = ("1 - Wires", "2 - International Broadcasters")
NEWS_HOURS = 18
NEWS_MAX = 45

# Proxmox guest ID -> (hostname, name Jasper says). The brief source reports guests as
# "CT 155 santa"; nobody remembers what 155 is. Override or extend with a
# "names" object ({"155": "the Santa booking site"}) in jasper_brief.json.
GUEST_NAMES: dict[int, tuple[str, str]] = {
    # 101: ("homeassistant", "Home Assistant"),
}
HOST_NAMES: dict[str, str] = {}  # e.g. {"pbs": "the backup server"}

_GUEST_RE = re.compile(r"\b(?:CT|VM|LXC)\s?(\d{3,4})\b(?:\s+([\w.-]+))?")


def _friendly(text: str, extra: dict | None = None) -> str:
    """Replace "CT 155 santa" style guest references with a spoken name."""
    extra = {int(k): v for k, v in (extra or {}).items() if str(k).isdigit()}

    def repl(m: re.Match) -> str:
        vmid, word = int(m.group(1)), m.group(2)
        host, name = GUEST_NAMES.get(vmid, (None, None))
        name = extra.get(vmid) or name
        if name is None:  # unknown guest: its hostname beats a number
            return f"the {word} container" if word else m.group(0)
        if word and host and word.lower() == host.lower():
            return name
        return name + (f" {word}" if word else "")

    text = _GUEST_RE.sub(repl, text)
    for host, name in HOST_NAMES.items():
        text = re.sub(rf"\b{re.escape(host)}\b", name, text)
    return text


_LLM_SYSTEM = (
    "You write parts of a spoken morning briefing for the user, read aloud by a "
    "voice assistant. Reply with JSON only: {\"lab\": \"...\", \"news\": \"...\"}.\n"
    "lab: two to four short spoken sentences about the homelab, using only facts "
    "in LAB NOTES. Lead with what needs action, then the most important "
    "warnings, then one short clause on backups (e.g. 'all 50 backups ran'). "
    "Mention vulnerabilities in one short clause only if critical, naming apps "
    "by their short name (frigate, not ghcr.io/blakeblackshear/frigate). Name "
    "machines plainly and keep the service names exactly as LAB NOTES give them "
    "(never say container or VM numbers); never read out IP addresses, file paths, image paths, "
    "unit names or URLs. If nothing needs action, say the lab is healthy.\n"
    "news: exactly two sentences on the most significant world news in "
    "HEADLINES (wars, diplomacy, elections, disasters, the economy), merging "
    "related stories. Skip sports, celebrity and human-interest items. No "
    "source names, no opinions.\n"
    "Plain conversational English, no lists, no markdown, no emoji."
)


def _load_settings(hass: HomeAssistant) -> dict[str, Any]:
    with open(hass.config.path(CONFIG_FILE), encoding="utf-8") as fh:
        return json.load(fh)


class MorningBrief:
    """Builds, stores and returns the brief text."""

    def __init__(self, hass: HomeAssistant) -> None:
        self._hass = hass
        self._store: Store = Store(hass, 1, STORE_KEY)
        self._data: dict[str, Any] | None = None
        self._lock = asyncio.Lock()

    async def latest(self) -> dict[str, Any]:
        if self._data is None:
            self._data = await self._store.async_load() or {}
        return self._data

    async def is_today(self) -> bool:
        built = (await self.latest()).get("built_at")
        if not built:
            return False
        when = dt_util.as_local(dt_util.parse_datetime(built))
        return when.date() == dt_util.now().date()

    async def text(self, rebuild_if_stale: bool = True) -> str:
        if rebuild_if_stale and not await self.is_today():
            return await self.build()
        return (await self.latest()).get("text") or ""

    async def build(self) -> str:
        async with self._lock:
            text = await self._compose()
            self._data = {"text": text, "built_at": dt_util.now().isoformat()}
            await self._store.async_save(self._data)
            _LOGGER.info("Jasper brief built (%d chars)", len(text))
            return text

    # -- gathering -----------------------------------------------------------

    async def _compose(self) -> str:
        try:
            cfg = await self._hass.async_add_executor_job(_load_settings, self._hass)
        except (OSError, ValueError) as err:
            _LOGGER.error("Jasper brief settings unreadable: %s", err)
            cfg = {}
        now = dt_util.now()
        weekday = now.weekday() < 5
        timeout = aiohttp.ClientTimeout(total=40)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            brief_source, headlines, tickets = await asyncio.gather(
                self._brief_source(session, cfg),
                self._news(session, cfg),
                self._tickets(session, cfg) if weekday else _none(),
                return_exceptions=True,
            )
        brief_source = _ok(brief_source, "brief_source") or ""
        headlines = _ok(headlines, "news") or []
        tickets = _ok(tickets, "tickets")
        weather = await self._weather()

        calendar, personal, lab_notes = _split_brief_source(brief_source)
        lab_notes = _friendly(lab_notes, cfg.get("names"))
        words = await self._llm(cfg, lab_notes, headlines)

        day = now.day
        suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        parts = [f"Good morning, the user. It's {now:%A}, {now:%B} {day}{suffix}."]
        if weather:
            parts.append(weather)
        parts.append(calendar or "I couldn't read your calendar this morning.")
        parts.extend(personal)
        lab = words.get("lab") or _fallback_lab(lab_notes)
        if lab:
            parts.append(lab)
        if tickets is not None:
            parts.append(tickets)
        news = words.get("news") or _fallback_news(headlines)
        if news:
            parts.append("In the news: " + news if words.get("news") else news)
        return " ".join(p.strip() for p in parts if p and p.strip())

    async def _brief_source(self, session: aiohttp.ClientSession, cfg: dict) -> str:
        url = cfg.get("brief_url", "http://brief.lan:8765") + "/brief"
        async with session.get(url) as resp:
            resp.raise_for_status()
            return await resp.text()

    async def _news(self, session: aiohttp.ClientSession, cfg: dict) -> list[str]:
        base = cfg.get("freshrss_api_url")
        if not base:
            return []
        async with session.post(
            f"{base}/accounts/ClientLogin",
            data={"Email": cfg["freshrss_user"], "Passwd": cfg["freshrss_api_password"]},
        ) as resp:
            resp.raise_for_status()
            auth = re.search(r"^Auth=(.+)$", await resp.text(), re.M)
        if not auth:
            raise ValueError("FreshRSS login returned no token")
        headers = {"Authorization": f"GoogleLogin auth={auth.group(1).strip()}"}
        since = int(dt_util.utcnow().timestamp()) - NEWS_HOURS * 3600
        seen: set[str] = set()
        out: list[tuple[int, str]] = []
        for label in NEWS_LABELS:
            stream = quote(f"user/-/label/{label}", safe="/")
            url = f"{base}/reader/api/0/stream/contents/{stream}?n=60&ot={since}&output=json"
            async with session.get(url, headers=headers) as resp:
                resp.raise_for_status()
                data = await resp.json(content_type=None)
            for item in data.get("items") or []:
                title = re.sub(r"\s+", " ", item.get("title") or "").strip()
                key = title.lower()[:60]
                if title and key not in seen:
                    seen.add(key)
                    out.append((int(item.get("published") or 0), title))
        out.sort(reverse=True)
        return [t for _, t in out[:NEWS_MAX]]

    async def _tickets(self, session: aiohttp.ClientSession, cfg: dict) -> str | None:
        url, token = cfg.get("freshservice_url"), cfg.get("freshservice_token")
        if not (url and token):
            return None
        payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "my_tickets", "arguments": {"status": "open", "limit": 1}}}
        async with session.post(url, json=payload,
                                headers={"Authorization": f"Bearer {token}"}) as resp:
            resp.raise_for_status()
            data = await resp.json(content_type=None)
        res = data.get("result") or {}
        text = " ".join(b.get("text", "") for b in res.get("content") or [])
        if res.get("isError"):
            raise ValueError(text[:200])
        if text.startswith("No "):
            return "Freshservice: no tickets waiting on you."
        m = re.search(r"\bof (\d+) open ticket", text)
        if not m:
            raise ValueError(f"unexpected ticket reply: {text[:120]}")
        n = int(m.group(1))
        return (f"Freshservice: {n} ticket{'s' if n != 1 else ''} "
                f"open or pending for you.")

    async def _weather(self) -> str:
        state = self._hass.states.get(WEATHER_ENTITY)
        if state is None:
            return ""
        unit = state.attributes.get("temperature_unit", "°F").replace("°", "")
        deg = "degrees" if unit in ("F", "C") else unit
        cond = state.state.replace("-", " ").replace("partlycloudy", "partly cloudy")
        now_t = state.attributes.get("temperature")
        line = f"Right now it's {_num(now_t)} {deg} and {cond}." if now_t is not None else ""
        try:
            resp = await self._hass.services.async_call(
                "weather", "get_forecasts", {"entity_id": WEATHER_ENTITY, "type": "daily"},
                blocking=True, return_response=True,
            )
            today = (resp or {}).get(WEATHER_ENTITY, {}).get("forecast", [])[0]
        except Exception as err:  # noqa: BLE001
            _LOGGER.warning("Jasper brief: no forecast: %s", err)
            return line
        hi, lo = today.get("temperature"), today.get("templow")
        rain = today.get("precipitation_probability")
        fc = (today.get("condition") or "").replace("-", " ").replace("partlycloudy", "partly cloudy")
        bits = []
        if hi is not None:
            bits.append(f"a high of {_num(hi)}")
        if lo is not None:
            bits.append(f"a low of {_num(lo)}")
        line += f" Today: {fc}" + (", with " + " and ".join(bits) if bits else "") + "."
        if rain:
            line += f" {_num(rain)} percent chance of precipitation."
        return line.strip()

    async def _llm(self, cfg: dict, lab: str, headlines: list[str]) -> dict[str, str]:
        url, key = cfg.get("llm_url"), cfg.get("llm_key")
        if not url or not (lab or headlines):
            return {}
        user = ("LAB NOTES:\n" + (lab or "(none)") + "\n\nHEADLINES:\n"
                + "\n".join(f"- {h}" for h in headlines or ["(none)"]))
        payload = {
            "model": cfg.get("llm_model", "qwen3-30b-a3b-cpu"),
            "messages": [{"role": "system", "content": _LLM_SYSTEM},
                         {"role": "user", "content": user}],
            "temperature": 0.3,
            "max_tokens": cfg.get("llm_max_tokens", 2000),  # reasoning models think first
            "response_format": {"type": "json_object"},
        }
        # On-demand CPU model: ~30 s cold start plus ~1 min of prompt reading.
        timeout = aiohttp.ClientTimeout(total=cfg.get("llm_timeout", 300))
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    f"{url.rstrip('/')}/v1/chat/completions", json=payload,
                    headers={"Authorization": f"Bearer {key}"},
                ) as resp:
                    body = await resp.text()
                    if resp.status != 200:
                        raise ValueError(f"HTTP {resp.status}: {body[:200]}")
            content = json.loads(body)["choices"][0]["message"]["content"]
            out = json.loads(content[content.find("{"): content.rfind("}") + 1])
            out = {k: _clean(str(out.get(k) or "")) for k in ("lab", "news")}
            # Belt and braces: speak registry/image paths by their last part.
            out["lab"] = re.sub(r"\b(?:[\w.-]+/)+([\w.-]+)", r"\1", out["lab"])
            return out
        except Exception as err:  # noqa: BLE001
            _LOGGER.warning("Jasper brief: LLM unavailable, using plain text: %s", err)
            return {}


async def _none() -> None:
    return None


def _ok(value: Any, what: str) -> Any:
    if isinstance(value, BaseException):
        _LOGGER.warning("Jasper brief: %s unavailable: %s", what, value)
        return None
    return value


def _num(v: Any) -> str:
    try:
        return str(round(float(v)))
    except (TypeError, ValueError):
        return str(v)


def _clean(s: str) -> str:
    s = re.sub(r"[*_#`]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _split_brief_source(text: str) -> tuple[str, list[str], str]:
    """Split the brief source's brief into (calendar sentence, personal lines, lab notes)."""
    calendar, personal, lab = "", [], []
    for line in text.splitlines():
        if line.startswith("Today:"):
            items = line[len("Today:"):].strip()
            items = items.replace(" @ ", " at ").replace("!!", "")
            items = re.sub(r"(birthday)'s birthday", r"\1", items, flags=re.I)
            if items.startswith("nothing on the calendar"):
                calendar = "Your calendar is clear today."
            elif items.startswith("(calendar:"):
                calendar = ""
            else:
                calendar = "On your calendar: " + items.replace("; ", ", ") + "."
        elif line.startswith(("Reminders:", "Due:", "Warranty ending:")):
            head, _, rest = line.partition(":")
            label = {"Reminders": "Reminders", "Due": "Tasks due",
                     "Warranty ending": "Warranties ending"}[head]
            personal.append(f"{label}: {rest.strip().replace('; ', ', ')}.")
        elif line.strip():
            lab.append(line)
    return calendar, personal, "\n".join(lab)


def _fallback_lab(notes: str) -> str:
    lines = notes.splitlines()
    head = next((l for l in lines if l.startswith("Homelab:")), "")
    if not head:
        return ""
    acts = [re.sub(r"\s*\(.*?\)", "", l.strip()[2:]) for l in lines if l.strip().startswith("! ")]
    return head.replace("Homelab:", "In the lab:") + "." + (
        " Needs action: " + "; ".join(acts) + "." if acts else "")


def _fallback_news(headlines: list[str]) -> str:
    if not headlines:
        return ""
    return "Top headlines: " + ". ".join(h.rstrip(".") for h in headlines[:2]) + "."
