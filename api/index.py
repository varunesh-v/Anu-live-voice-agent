"""FastAPI ASGI entrypoint for V Company's Anu voice agent (local & Vercel Hobby)."""

import base64
import json
import os
from pathlib import Path

import certifi
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

# Ensure Python's ssl default context uses certifi CA bundle (needed on macOS Python.org builds).
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env.local")
load_dotenv(_ROOT / ".env")

from api.bot import VALID_MODELS, VALID_REASONING_EFFORTS, VoiceSessionConfig, run_voice_bot
from api.prompts import SCENARIOS, ScenarioId

app = FastAPI(title="V Company - Anu Voice Agent API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _default_max_duration() -> int:
    raw = os.environ.get("MAX_CALL_DURATION_SECS", "60")
    try:
        return max(30, min(240, int(raw)))
    except ValueError:
        return 60


def _decode_b64_json(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    try:
        padded = raw + "=" * (-len(raw) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8")
        parsed = json.loads(decoded)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}
    except Exception as exc:
        logger.warning(f"Failed to decode context_b64: {exc}")
    return {}


def _decode_b64_text(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        padded = raw + "=" * (-len(raw) % 4)
        text = base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8").strip()
        return text or None
    except Exception as exc:
        logger.warning(f"Failed to decode custom_prompt_b64: {exc}")
    return None


@app.get("/api/health")
async def health():
    """Return service readiness, configured models, and V Company scenario catalog."""
    has_sarvam = bool(os.environ.get("SARVAM_API_KEY", "").strip())
    has_groq = bool(os.environ.get("GROQ_API_KEY", "").strip())
    return {
        "status": "ok" if (has_sarvam and has_groq) else "missing_keys",
        "company": "V Company",
        "agent": "Anu",
        "keys": {"sarvam": has_sarvam, "groq": has_groq},
        "models": {
            "stt": "saaras:v4",
            "tts": "bulbul:v4-flash",
            "llm": "openai/gpt-oss-120b",
            "turn": "LocalSmartTurnAnalyzerV3",
            "noise_filter": "RNNoiseFilter (user_input_only)",
            "human_touch": "HumanTouchProcessor (breathing)",
            "tools": ["end_call"],
        },
        "maxCallDurationSecs": _default_max_duration(),
        "scenarios": [
            {"id": s.id, "title": s.title, "subtitle": s.subtitle} for s in SCENARIOS.values()
        ],
    }


@app.websocket("/api/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Handle one real-time Anu voice session over Pipecat FastAPIWebsocketTransport."""
    query = websocket.query_params
    scenario_raw = query.get("scenario", "cod_verify")
    scenario: ScenarioId = scenario_raw if scenario_raw in SCENARIOS else "cod_verify"  # type: ignore[assignment]

    llm_model = query.get("llm_model", "openai/gpt-oss-120b")
    if llm_model not in VALID_MODELS:
        llm_model = "openai/gpt-oss-120b"

    effort = query.get("reasoning_effort", "low")
    if effort not in VALID_REASONING_EFFORTS:
        effort = "low"

    noise_filter = query.get("noise_filter", "true").lower() != "false"

    max_secs = _default_max_duration()
    if "max_duration_secs" in query:
        try:
            max_secs = max(30, min(240, int(query["max_duration_secs"])))
        except ValueError:
            pass

    config = VoiceSessionConfig(
        scenario=scenario,
        llm_model=llm_model,
        reasoning_effort=effort,  # type: ignore[arg-type]
        noise_filter=noise_filter,
        max_duration_secs=max_secs,
        context_overrides=_decode_b64_json(query.get("context_b64")),
        custom_prompt=_decode_b64_text(query.get("custom_prompt_b64")),
    )

    if not os.environ.get("SARVAM_API_KEY") or not os.environ.get("GROQ_API_KEY"):
        await websocket.close(code=1011, reason="Missing SARVAM_API_KEY or GROQ_API_KEY")
        return

    await websocket.accept()
    try:
        await run_voice_bot(websocket, config)
    except WebSocketDisconnect:
        logger.info("WebSocket closed by client")
    except Exception as exc:
        logger.exception(f"Unhandled error in Anu voice session: {exc}")
        try:
            await websocket.close(code=1011)
        except Exception:
            pass
