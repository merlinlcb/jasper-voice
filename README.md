# Jasper

A Home Assistant **conversation agent** that sends what your voice satellite hears to a
**local** OpenAI-compatible LLM, lets the model act on your home through tools, and speaks
a short butler-style answer back. It also builds and reads a spoken morning brief.

Built for a converted Echo Dot (2nd gen) running as an HA voice satellite, but any Assist
satellite works.

```
satellite mic → on-device wake word
             → HA → speech-to-text (e.g. faster-whisper)
             → Jasper agent ──HTTP──▶ your local model (/v1/chat/completions)
             → text-to-speech (e.g. Piper) → satellite speaker
```

## Why

HA's built-in `conversation.home_assistant` agent only matches known intents and drops
everything else. Jasper subclasses `ConversationEntity`, forwards every utterance to your
model, and runs a tool loop, so "is the garage door open?" or "turn the lounge lights
down" go through the model with real state, not guesses.

## Features

- **Local model only.** Any OpenAI-compatible server (llama.cpp, vLLM, Ollama, LM Studio...).
  No cloud, no HA long-lived token: the agent runs inside HA and uses HA's own bus.
- **Home Assistant tools:** weather, find entities, read state, call services.
- **Optional MCP tool servers** (streamable HTTP): plug in a desktop helper or a CAD tool
  server and Jasper gets their tools too. Unreachable servers are skipped silently.
- **Small-model fallback:** if your server reports a fallback model (e.g. while a game holds
  the GPU), Jasper drops heavy tools and stays short.
- **Morning brief:** `jasper.build_brief` gathers weather, an optional plain-text brief
  endpoint, FreshRSS headlines and a ticket count, has the model word it, and stores it.
  `jasper.speak_brief` announces it; "Jasper, recall" replays it without the LLM.
- **Dictation mode:** with `input_boolean.jasper_dictation` on, what you say is typed on
  your desktop through the MCP helper instead of being answered.

## Install

1. Copy `custom_components/jasper` into your HA `/config/custom_components/`
   (or run `HA_HOST=root@homeassistant.local ./scripts/install.sh`, which copies over SSH).
2. Restart Home Assistant.
3. Settings → Devices & Services → Add Integration → **Jasper**. Enter the endpoint
   (e.g. `http://radiance.lan:8090`), the model name and the API key. The flow checks
   `/v1/models` before saving.
4. Settings → Voice assistants → your pipeline → Conversation agent = **Jasper**.

### Morning brief (optional)

Create `/config/jasper_brief.json` (mode 600). Every key is optional; a missing or failing
source just drops its section:

```json
{
  "llm_url": "http://radiance.lan:8090/v1",
  "llm_key": "...",
  "brief_url": "http://brief.lan:8765",
  "freshrss_api_url": "https://rss.example/api/greader.php",
  "freshrss_user": "me",
  "freshrss_api_password": "...",
  "freshservice_url": "http://tickets.lan:8791",
  "freshservice_token": "...",
  "llm_model": "qwen4-35b-a3b-iq4r",
  "names": {"101": "Home Assistant"}
}
```

Then add two automations: call `jasper.build_brief` a little before you wake up and
`jasper.speak_brief` when you want to hear it.

## Echo Dot (2nd gen) as the satellite

The Dot conversion itself is done with
[echo-dot-assist](https://github.com/Gamer92000/echo-dot-assist). Follow its guide; Jasper
needs nothing special from it. Notes from our setup:

- **Wake word:** use a microWakeWord model from
  [esphome/micro-wake-word-models](https://github.com/esphome/micro-wake-word-models)
  (Apache-2.0). Upload it through the satellite's settings page renamed to `model.tflite`
  with a normalized manifest (`{"type":"micro","model":"model.tflite",...}`). A clean boot
  log only proves there were no errors, not that the model loaded: say it and watch.
- **Voice:** any [Piper voice](https://huggingface.co/rhasspy/piper-voices) works.
  `en_GB-alan-medium` suits the butler persona. This repo ships no voice models.

## Files

| File | Purpose |
|------|---------|
| `const.py` | config keys, defaults, persona prompt |
| `config_flow.py` | setup + options form, verifies the endpoint |
| `conversation.py` | the agent: tool loop, history, fallback, dictation, recall |
| `tools.py` | HA-native tools as OpenAI function schemas |
| `mcp_client.py` | minimal MCP client (no HA imports, testable alone) |
| `brief.py` | morning brief builder and store |

## License

MIT
