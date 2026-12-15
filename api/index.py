"""FastAPI ASGI entrypoint for V Company's Anu voice agent (local & Vercel Hobby)."""

import base64
import json
import os
from pathlib import Path

import certifi
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

# Ensure Python's ssl default context uses certifi CA bundle (needed on macOS Python.org builds).
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env.local")
load_dotenv(_ROOT / ".env")

from api.bot import VALID_MODELS, VALID_REASONING_EFFORTS, VoiceSessionConfig, run_voice_bot
from api.prompts import SCENARIOS, ScenarioId
from api.rate_limit import (
    QUOTA_COOKIE_NAME,
    VISITOR_COOKIE_NAME,
    cors_allowed_origins,
    get_rate_limiter,
    is_allowed_origin,
)

app = FastAPI(title="V Company - Anu Voice Agent API", version="0.1.0")

_cors_origins, _cors_regex = cors_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_regex,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def _default_max_duration() -> int:
    raw = os.environ.get("MAX_CALL_DURATION_SECS", "60")
    try:
        return max(30, min(240, int(raw)))
    except ValueError:
        return 60


def _is_https_request(request: Request) -> bool:
    if request.headers.get("x-forwarded-proto", "").strip().lower() == "https":
        return True
    if request.url.scheme == "https":
        return True
    return bool(os.environ.get("VERCEL"))


def _set_quota_cookies(response: Response, request: Request, vid: str, used: int) -> None:
    limiter = get_rate_limiter()
    visitor_tok, quota_tok, ttl_secs = limiter.build_cookie_tokens(vid, used)
    secure = _is_https_request(request)
    response.set_cookie(
        key=VISITOR_COOKIE_NAME,
        value=visitor_tok,
        max_age=60 * 60 * 24 * 30,
        httponly=True,
        samesite="lax",
        secure=secure,
        path="/",
    )
    response.set_cookie(
        key=QUOTA_COOKIE_NAME,
        value=quota_tok,
        max_age=ttl_secs,
        httponly=True,
        samesite="lax",
        secure=secure,
        path="/",
    )


def _decode_b64_json(raw: str | None) -> dict[str, str]:
    if not raw or len(raw) > 2048:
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
    if not raw or len(raw) > 2400:
        return None
    try:
        padded = raw + "=" * (-len(raw) % 4)
        text = base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8").strip()
        return text or None
    except Exception as exc:
        logger.warning(f"Failed to decode custom_prompt_b64: {exc}")
    return None


@app.get("/api/health")
async def health(request: Request, response: Response):
    """Return service readiness, configured models, V Company workflows, and daily quota."""
    has_sarvam = bool(os.environ.get("SARVAM_API_KEY", "").strip())
    has_groq = bool(os.environ.get("GROQ_API_KEY", "").strip())
    limiter = get_rate_limiter()
    snap, vid, used = await limiter.get_quota_snapshot(
        request.cookies,
        request.headers,
        request.client.host if request.client else None,
    )
    _set_quota_cookies(response, request, vid, used)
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
        "quota": snap.to_dict(),
        "scenarios": [
            {"id": s.id, "title": s.title, "subtitle": s.subtitle} for s in SCENARIOS.values()
        ],
    }


@app.post("/api/call-ticket")
async def issue_call_ticket(request: Request):
    """Enforce the 3 calls/day unauthenticated cap and issue a single-use WS ticket."""
    if not is_allowed_origin(
        request.headers.get("origin"),
        request.headers.get("x-forwarded-host") or request.headers.get("host"),
    ):
        return JSONResponse({"detail": "Invalid request origin."}, status_code=403)

    if not os.environ.get("SARVAM_API_KEY", "").strip() or not os.environ.get("GROQ_API_KEY", "").strip():
        return JSONResponse(
            {"detail": "Voice API keys are not configured on the server."},
            status_code=503,
        )

    limiter = get_rate_limiter()
    allowed, message, ticket, snap, vid, used = await limiter.issue_call_ticket(
        request.cookies,
        request.headers,
        request.client.host if request.client else None,
    )
    payload = (
        {"ticket": ticket, "quota": snap.to_dict()}
        if allowed
        else {"detail": message, "quota": snap.to_dict()}
    )
    resp = JSONResponse(payload, status_code=200 if allowed else 429)
    _set_quota_cookies(resp, request, vid, used)
    return resp


@app.websocket("/api/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Handle one real-time Anu voice session over Pipecat FastAPIWebsocketTransport."""
    if not is_allowed_origin(
        websocket.headers.get("origin"),
        websocket.headers.get("x-forwarded-host") or websocket.headers.get("host"),
    ):
        await websocket.close(code=4403, reason="Invalid request origin")
        return

    if not os.environ.get("SARVAM_API_KEY") or not os.environ.get("GROQ_API_KEY"):
        await websocket.close(code=1011, reason="Missing SARVAM_API_KEY or GROQ_API_KEY")
        return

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

    server_max = _default_max_duration()
    max_secs = server_max
    if "max_duration_secs" in query:
        try:
            max_secs = max(30, min(server_max, int(query["max_duration_secs"])))
        except ValueError:
            pass

    limiter = get_rate_limiter()
    ok, close_code, close_reason, lock_handle = await limiter.verify_and_lock_ws_call(
        query.get("ticket"),
        websocket.headers,
        websocket.client.host if websocket.client else None,
        lock_ttl_secs=max_secs + 45,
    )
    if not ok:
        await websocket.close(code=close_code, reason=close_reason)
        return

    config = VoiceSessionConfig(
        scenario=scenario,
        llm_model=llm_model,
        reasoning_effort=effort,  # type: ignore[arg-type]
        noise_filter=noise_filter,
        max_duration_secs=max_secs,
        context_overrides=_decode_b64_json(query.get("context_b64")),
        custom_prompt=_decode_b64_text(query.get("custom_prompt_b64")),
    )

    try:
        await websocket.accept()
        await run_voice_bot(websocket, config)
    except WebSocketDisconnect:
        logger.info("WebSocket closed by client")
    except Exception as exc:
        logger.exception(f"Unhandled error in Anu voice session: {exc}")
        try:
            await websocket.close(code=1011)
        except Exception:
            pass
    finally:
        await limiter.release_ws_call_lock(lock_handle)
