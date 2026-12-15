"""Per-visitor & per-IP daily call rate limiting and single-use WebSocket ticket security.

Enforces an unauthenticated daily cap (default: 3 calls/day per user) using:
- Signed HttpOnly visitor & quota cookies (`anu_visitor`, `anu_quota`) so limits survive
  serverless cold starts even without Redis.
- Hashed client IP + visitor ID tracking in Upstash Redis / Vercel KV (when configured)
  or a local file-backed store (`RATE_LIMIT_FILE`) to block incognito / cookie-clearing bypasses.
- Short-lived, single-use HMAC-signed WebSocket call tickets (`POST /api/call-ticket` ->
  `WS /api/ws?ticket=...`) and a 1-concurrent-call lock per caller.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any, Mapping
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import aiohttp
from loguru import logger

VISITOR_COOKIE_NAME = "anu_visitor"
QUOTA_COOKIE_NAME = "anu_quota"


def _int_env(name: str, default: int, *, minimum: int = 1, maximum: int = 1000) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        return max(minimum, min(maximum, int(raw)))
    except ValueError:
        return default


def get_daily_call_limit() -> int:
    """Return configured daily calls per visitor/IP (default 3)."""
    return _int_env("DAILY_CALL_LIMIT", 3, minimum=1, maximum=100)


def get_ticket_ttl_secs() -> int:
    """Return single-use WebSocket call-ticket lifetime in seconds."""
    return _int_env("CALL_TICKET_TTL_SECS", 90, minimum=15, maximum=300)


def get_quota_timezone() -> timezone | ZoneInfo:
    """Return the timezone used for daily midnight resets (default Asia/Kolkata)."""
    tz_name = os.environ.get("QUOTA_TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata"
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return timezone.utc


def current_day_window(now_ts: float | None = None) -> tuple[str, str, int]:
    """Return `(YYYY-MM-DD, reset_iso, seconds_until_reset)` in `QUOTA_TIMEZONE`."""
    tz = get_quota_timezone()
    now = datetime.fromtimestamp(now_ts if now_ts is not None else time.time(), tz=tz)
    next_midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    ttl_secs = max(60, int((next_midnight - now).total_seconds()))
    return now.strftime("%Y-%m-%d"), next_midnight.isoformat(), ttl_secs


_EPHEMERAL_FALLBACK_SECRET = secrets.token_bytes(32)


def get_signing_secret() -> bytes:
    """Return HMAC secret (explicit env, deterministic API-key hash, or ephemeral fallback)."""
    explicit = os.environ.get("QUOTA_SIGNING_SECRET", "").strip()
    if explicit:
        return hashlib.sha256(explicit.encode("utf-8")).digest()

    sarvam = os.environ.get("SARVAM_API_KEY", "").strip()
    groq = os.environ.get("GROQ_API_KEY", "").strip()
    if sarvam or groq:
        return hashlib.sha256(f"anu-quota:{sarvam}:{groq}".encode("utf-8")).digest()

    return _EPHEMERAL_FALLBACK_SECRET


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64url_decode(raw: str) -> bytes:
    padded = raw + "=" * (-len(raw) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def sign_payload(payload: dict[str, Any], secret: bytes) -> str:
    """Encode and HMAC-SHA256 sign a compact JSON token."""
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    body = _b64url_encode(raw)
    sig = hmac.new(secret, body.encode("ascii"), hashlib.sha256).digest()
    return f"{body}.{_b64url_encode(sig)}"


def verify_payload(token: str | None, secret: bytes) -> dict[str, Any] | None:
    """Verify HMAC signature and decode JSON dict payload, returning None if invalid."""
    if not token or "." not in token:
        return None
    try:
        body, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(secret, body.encode("ascii"), hashlib.sha256).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        parsed = json.loads(_b64url_decode(body).decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _normalize_ip(raw_ip: str) -> str:
    cleaned = raw_ip.strip()
    if cleaned.startswith("::ffff:"):
        cleaned = cleaned[7:]
    if cleaned == "::1":
        return "127.0.0.1"
    return cleaned


def extract_client_ip(headers: Mapping[str, str], client_host: str | None) -> str:
    """Extract normalized client IP preferring trusted proxy/Vercel headers."""
    lowered = {k.lower(): v for k, v in headers.items()}
    for header in ("x-vercel-forwarded-for", "cf-connecting-ip", "x-real-ip", "x-forwarded-for"):
        val = lowered.get(header, "").strip()
        if val:
            first = val.split(",")[0].strip()
            if first:
                return _normalize_ip(first)
    if client_host:
        return _normalize_ip(client_host)
    return "unknown"


def hash_identifier(secret: bytes, prefix: str, raw_value: str) -> str:
    """Hash IP or visitor identifiers before storage so raw IPs aren't persisted."""
    digest = hmac.new(secret, f"{prefix}:{raw_value}".encode("utf-8"), hashlib.sha256).hexdigest()
    return digest[:32]


def is_allowed_origin(origin: str | None, host_header: str | None) -> bool:
    """Validate browser Origin against current host, Vercel env hosts, or local dev."""
    if not origin:
        return True

    parsed = urlparse(origin.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False

    origin_host = parsed.netloc.lower()
    origin_hostname = (parsed.hostname or "").lower()

    if not os.environ.get("VERCEL") and origin_hostname in {"localhost", "127.0.0.1", "::1"}:
        return True

    if host_header and origin_host == host_header.strip().lower():
        return True

    allowed_hosts: set[str] = set()
    for env_key in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
        env_val = os.environ.get(env_key, "").strip().lower()
        if env_val:
            allowed_hosts.add(env_val.removeprefix("https://").removeprefix("http://").rstrip("/"))

    for extra in os.environ.get("ALLOWED_ORIGINS", "").split(","):
        cleaned = extra.strip().lower().rstrip("/")
        if not cleaned:
            continue
        if cleaned == origin.strip().lower().rstrip("/"):
            return True
        extra_parsed = urlparse(cleaned)
        if extra_parsed.netloc:
            allowed_hosts.add(extra_parsed.netloc)

    return origin_host in allowed_hosts


def cors_allowed_origins() -> tuple[list[str], str | None]:
    """Build explicit CORS origins and optional regex supporting credentialed requests."""
    origins: list[str] = []
    for env_key in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            host = env_val.removeprefix("https://").removeprefix("http://").rstrip("/")
            origins.append(f"https://{host}")
    for extra in os.environ.get("ALLOWED_ORIGINS", "").split(","):
        cleaned = extra.strip().rstrip("/")
        if cleaned and cleaned != "*":
            origins.append(cleaned)

    regex = None if os.environ.get("VERCEL") else r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
    return list(dict.fromkeys(origins)), regex


def _redis_credentials() -> tuple[str, str] | None:
    url = (
        os.environ.get("UPSTASH_REDIS_REST_URL", "").strip()
        or os.environ.get("KV_REST_API_URL", "").strip()
    )
    token = (
        os.environ.get("UPSTASH_REDIS_REST_TOKEN", "").strip()
        or os.environ.get("KV_REST_API_TOKEN", "").strip()
    )
    if url and token:
        return url.rstrip("/"), token
    return None


@dataclass(frozen=True)
class QuotaSnapshot:
    """Serialized daily quota summary returned to the frontend."""

    limit: int
    used: int
    remaining: int
    reset_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "limit": self.limit,
            "used": self.used,
            "remaining": self.remaining,
            "resetAt": self.reset_at,
        }


class LocalRateLimitStore:
    """Async file-backed + in-memory rate-limit store for single-instance/local dev."""

    def __init__(self, state_path: Path | None = None):
        self._state_path = state_path or Path(
            os.environ.get("RATE_LIMIT_FILE", "/tmp/anu-rate-limit.json")
        )
        self._lock = asyncio.Lock()
        self._state: dict[str, Any] | None = None

    def _load_locked(self, day: str) -> dict[str, Any]:
        if self._state is None:
            loaded: dict[str, Any] | None = None
            try:
                if self._state_path.exists():
                    raw = json.loads(self._state_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        loaded = raw
            except Exception:
                loaded = None
            self._state = loaded or {"counts": {}, "tickets": {}, "active": {}}

        self._prune_locked(day)
        return self._state

    def _prune_locked(self, current_day: str) -> None:
        assert self._state is not None
        now = time.time()
        counts = self._state.setdefault("counts", {})
        for old_day in [d for d in counts.keys() if d != current_day]:
            del counts[old_day]

        tickets = self._state.setdefault("tickets", {})
        for jti in [k for k, exp in tickets.items() if float(exp) <= now]:
            del tickets[jti]

        active = self._state.setdefault("active", {})
        for key in [k for k, pair in active.items() if not isinstance(pair, list) or len(pair) != 2 or float(pair[1]) <= now]:
            del active[key]

    def _save_locked(self) -> None:
        if self._state is None:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._state_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(self._state), encoding="utf-8")
            tmp_path.replace(self._state_path)
        except Exception as exc:
            logger.debug(f"Could not persist local rate limit state: {exc}")

    async def get_usage(self, day: str, *keys: str) -> int:
        async with self._lock:
            state = self._load_locked(day)
            day_counts = state["counts"].get(day, {})
            return max((int(day_counts.get(k, 0)) for k in keys), default=0)

    async def increment_usage(self, day: str, ttl_secs: int, *keys: str) -> int:
        del ttl_secs  # Day-key pruning clears stale counts cleanly.
        async with self._lock:
            state = self._load_locked(day)
            day_counts = state["counts"].setdefault(day, {})
            new_max = 0
            for key in keys:
                updated = int(day_counts.get(key, 0)) + 1
                day_counts[key] = updated
                new_max = max(new_max, updated)
            self._save_locked()
            return new_max

    async def consume_ticket_jti(self, day: str, jti: str, ttl_secs: int) -> bool:
        async with self._lock:
            state = self._load_locked(day)
            tickets = state["tickets"]
            if jti in tickets:
                return False
            tickets[jti] = time.time() + ttl_secs
            self._save_locked()
            return True

    async def is_active(self, day: str, *keys: str) -> bool:
        async with self._lock:
            state = self._load_locked(day)
            active = state["active"]
            return any(k in active for k in keys)

    async def acquire_active(self, day: str, token: str, ttl_secs: int, *keys: str) -> bool:
        async with self._lock:
            state = self._load_locked(day)
            active = state["active"]
            if any(k in active for k in keys):
                return False
            exp = time.time() + ttl_secs
            for k in keys:
                active[k] = [token, exp]
            self._save_locked()
            return True

    async def release_active(self, token: str, *keys: str) -> None:
        async with self._lock:
            if self._state is None:
                return
            active = self._state.get("active", {})
            changed = False
            for k in keys:
                pair = active.get(k)
                if isinstance(pair, list) and len(pair) == 2 and pair[0] == token:
                    del active[k]
                    changed = True
            if changed:
                self._save_locked()


class UpstashRedisStore:
    """Shared atomic rate-limit store backed by Upstash Redis / Vercel KV REST."""

    def __init__(self, url: str, token: str):
        self._url = url.rstrip("/")
        self._token = token

    async def _pipeline(self, commands: list[list[Any]]) -> list[Any]:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        timeout = aiohttp.ClientTimeout(total=4.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{self._url}/pipeline", headers=headers, json=commands) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    raise RuntimeError(f"Upstash pipeline failed ({resp.status}): {body}")
                data = await resp.json()
                return [item.get("result") if isinstance(item, dict) else None for item in data]

    async def get_usage(self, day: str, *keys: str) -> int:
        if not keys:
            return 0
        cmds = [["GET", f"anu:day:{day}:{k}"] for k in keys]
        results = await self._pipeline(cmds)
        return max((int(val) for val in results if val is not None), default=0)

    async def increment_usage(self, day: str, ttl_secs: int, *keys: str) -> int:
        if not keys:
            return 0
        cmds: list[list[Any]] = []
        for k in keys:
            rkey = f"anu:day:{day}:{k}"
            cmds.append(["INCR", rkey])
            cmds.append(["EXPIRE", rkey, ttl_secs, "NX"])
        results = await self._pipeline(cmds)
        counts = [int(results[i]) for i in range(0, len(results), 2) if results[i] is not None]
        return max(counts, default=0)

    async def consume_ticket_jti(self, day: str, jti: str, ttl_secs: int) -> bool:
        del day
        results = await self._pipeline([["SET", f"anu:jti:{jti}", "1", "EX", ttl_secs, "NX"]])
        return results[0] == "OK"

    async def is_active(self, day: str, *keys: str) -> bool:
        del day
        if not keys:
            return False
        cmds = [["EXISTS", f"anu:active:{k}"] for k in keys]
        results = await self._pipeline(cmds)
        return any(int(r or 0) > 0 for r in results)

    async def acquire_active(self, day: str, token: str, ttl_secs: int, *keys: str) -> bool:
        del day
        acquired: list[str] = []
        for k in keys:
            rkey = f"anu:active:{k}"
            res = await self._pipeline([["SET", rkey, token, "EX", ttl_secs, "NX"]])
            if res[0] != "OK":
                await self.release_active(token, *acquired)
                return False
            acquired.append(k)
        return True

    async def release_active(self, token: str, *keys: str) -> None:
        if not keys:
            return
        script = (
            'if redis.call("get", KEYS[1]) == ARGV[1] '
            'then return redis.call("del", KEYS[1]) else return 0 end'
        )
        cmds = [["EVAL", script, 1, f"anu:active:{k}", token] for k in keys]
        await self._pipeline(cmds)


class RateLimiter:
    """High-level quota, visitor cookie, and single-use call-ticket coordinator."""

    def __init__(self, store: LocalRateLimitStore | UpstashRedisStore):
        self._store = store

    def resolve_visitor(
        self,
        cookies: Mapping[str, str],
        headers: Mapping[str, str],
        client_host: str | None,
    ) -> tuple[str, bool, str, int]:
        """Return `(visitor_id, visitor_cookie_valid, ip_hash, signed_cookie_used)`."""
        secret = get_signing_secret()
        day, _, _ = current_day_window()

        visitor_payload = verify_payload(cookies.get(VISITOR_COOKIE_NAME), secret)
        if visitor_payload and isinstance(visitor_payload.get("vid"), str) and visitor_payload["vid"]:
            vid = visitor_payload["vid"]
            vid_valid = True
        else:
            vid = secrets.token_hex(16)
            vid_valid = False

        quota_payload = verify_payload(cookies.get(QUOTA_COOKIE_NAME), secret)
        cookie_used = 0
        if (
            quota_payload
            and quota_payload.get("day") == day
            and quota_payload.get("vid") == vid
            and isinstance(quota_payload.get("used"), int)
        ):
            cookie_used = max(0, quota_payload["used"])

        ip = extract_client_ip(headers, client_host)
        ip_hash = hash_identifier(secret, "ip", ip)
        return vid, vid_valid, ip_hash, cookie_used

    def build_cookie_tokens(self, vid: str, used: int) -> tuple[str, str, int]:
        """Create signed `(visitor_cookie, quota_cookie, ttl_secs)` strings."""
        secret = get_signing_secret()
        day, _, ttl_secs = current_day_window()
        visitor_tok = sign_payload({"vid": vid, "iat": int(time.time())}, secret)
        quota_tok = sign_payload({"vid": vid, "day": day, "used": max(0, used)}, secret)
        return visitor_tok, quota_tok, ttl_secs

    async def get_quota_snapshot(
        self,
        cookies: Mapping[str, str],
        headers: Mapping[str, str],
        client_host: str | None,
    ) -> tuple[QuotaSnapshot, str, int]:
        """Inspect current daily usage without consuming a call."""
        limit = get_daily_call_limit()
        day, reset_at, _ = current_day_window()
        vid, _, ip_hash, cookie_used = self.resolve_visitor(cookies, headers, client_host)
        store_used = await self._store.get_usage(day, f"ip:{ip_hash}", f"vid:{vid}")
        used = min(limit, max(cookie_used, store_used))
        snap = QuotaSnapshot(
            limit=limit,
            used=used,
            remaining=max(0, limit - used),
            reset_at=reset_at,
        )
        return snap, vid, used

    async def issue_call_ticket(
        self,
        cookies: Mapping[str, str],
        headers: Mapping[str, str],
        client_host: str | None,
    ) -> tuple[bool, str, str | None, QuotaSnapshot, str, int]:
        """Validate daily limit & active lock, consume 1 call, and mint a signed ticket."""
        limit = get_daily_call_limit()
        ttl_ticket = get_ticket_ttl_secs()
        day, reset_at, ttl_day = current_day_window()
        vid, _, ip_hash, cookie_used = self.resolve_visitor(cookies, headers, client_host)
        keys = (f"ip:{ip_hash}", f"vid:{vid}")

        if await self._store.is_active(day, *keys):
            store_used = await self._store.get_usage(day, *keys)
            used = min(limit, max(cookie_used, store_used))
            snap = QuotaSnapshot(
                limit=limit,
                used=used,
                remaining=max(0, limit - used),
                reset_at=reset_at,
            )
            return False, "A call is already active from your connection. End it before starting another.", None, snap, vid, used

        store_used = await self._store.get_usage(day, *keys)
        effective_used = max(cookie_used, store_used)
        if effective_used >= limit:
            snap = QuotaSnapshot(
                limit=limit,
                used=limit,
                remaining=0,
                reset_at=reset_at,
            )
            return (
                False,
                f"Daily limit reached ({limit} calls/day without sign-in). Resets after midnight.",
                None,
                snap,
                vid,
                limit,
            )

        store_after = await self._store.increment_usage(day, ttl_day, *keys)
        new_used = max(cookie_used + 1, store_after)
        if new_used > limit:
            snap = QuotaSnapshot(
                limit=limit,
                used=limit,
                remaining=0,
                reset_at=reset_at,
            )
            return (
                False,
                f"Daily limit reached ({limit} calls/day without sign-in). Resets after midnight.",
                None,
                snap,
                vid,
                limit,
            )

        secret = get_signing_secret()
        jti = secrets.token_hex(12)
        ticket = sign_payload(
            {
                "jti": jti,
                "vid": vid,
                "iph": ip_hash,
                "day": day,
                "exp": int(time.time()) + ttl_ticket,
            },
            secret,
        )
        snap = QuotaSnapshot(
            limit=limit,
            used=new_used,
            remaining=max(0, limit - new_used),
            reset_at=reset_at,
        )
        return True, "", ticket, snap, vid, new_used

    async def verify_and_lock_ws_call(
        self,
        ticket: str | None,
        headers: Mapping[str, str],
        client_host: str | None,
        lock_ttl_secs: int,
    ) -> tuple[bool, int, str, tuple[str, str, str] | None]:
        """Validate single-use WS ticket, consume `jti`, and acquire active call lock."""
        secret = get_signing_secret()
        payload = verify_payload(ticket, secret)
        if not payload:
            return False, 4403, "Valid call ticket required.", None

        day, _, _ = current_day_window()
        now = time.time()
        exp = payload.get("exp")
        jti = payload.get("jti")
        vid = payload.get("vid")
        iph = payload.get("iph")

        if (
            not isinstance(exp, (int, float))
            or float(exp) < now
            or not isinstance(jti, str)
            or not jti
            or not isinstance(vid, str)
            or not vid
            or not isinstance(iph, str)
            or not iph
            or payload.get("day") != day
        ):
            return False, 4403, "Expired or invalid call ticket.", None

        caller_ip = extract_client_ip(headers, client_host)
        caller_iph = hash_identifier(secret, "ip", caller_ip)
        if not hmac.compare_digest(caller_iph, iph):
            return False, 4403, "Call ticket does not match caller network.", None

        ttl_remaining = max(15, int(float(exp) - now) + 15)
        fresh = await self._store.consume_ticket_jti(day, jti, ttl_remaining)
        if not fresh:
            return False, 4403, "Call ticket already used.", None

        call_token = secrets.token_hex(12)
        keys = (f"ip:{caller_iph}", f"vid:{vid}")
        locked = await self._store.acquire_active(day, call_token, max(30, lock_ttl_secs), *keys)
        if not locked:
            return False, 4429, "A call is already active from your connection.", None

        return True, 1000, "", (call_token, keys[0], keys[1])

    async def release_ws_call_lock(self, lock_handle: tuple[str, str, str] | None) -> None:
        if not lock_handle:
            return
        token, k1, k2 = lock_handle
        await self._store.release_active(token, k1, k2)


_RATE_LIMITER: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    """Return process-wide RateLimiter using Upstash Redis if configured, else local file store."""
    global _RATE_LIMITER
    if _RATE_LIMITER is None:
        redis_creds = _redis_credentials()
        if redis_creds:
            url, token = redis_creds
            logger.info("Rate limiter configured with Upstash Redis / Vercel KV REST")
            _RATE_LIMITER = RateLimiter(UpstashRedisStore(url, token))
        else:
            _RATE_LIMITER = RateLimiter(LocalRateLimitStore())
    return _RATE_LIMITER


def reset_rate_limiter_for_tests(state_path: Path | None = None) -> RateLimiter:
    """Reset singleton limiter (for isolated automated tests)."""
    global _RATE_LIMITER
    _RATE_LIMITER = RateLimiter(LocalRateLimitStore(state_path=state_path))
    return _RATE_LIMITER
