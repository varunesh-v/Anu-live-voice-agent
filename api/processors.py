"""Custom Pipecat guardrail processors, turn counter, and call duration controller."""

import asyncio
import re
from collections.abc import Awaitable, Callable

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

_MARKDOWN_RE = re.compile(r"[*_`#]+")
_WHITESPACE_RE = re.compile(r"\s{2,}")
_SENSITIVE_DIGIT_RUN_RE = re.compile(r"\b\d{12,19}\b")
_PROMPT_LEAK_RE = re.compile(
    r"(?:SHARED_VOICE_RULES|GUARDRAILS_RULES|Unbreakable Guardrails|Opening Instruction:|How You Sound Like a Real Human)",
    re.IGNORECASE,
)


def sanitize_spoken_text(text: str) -> str:
    """Clean markdown artifacts and block accidental sensitive-digit or prompt leaks."""
    if _PROMPT_LEAK_RE.search(text):
        return ""
    cleaned = _MARKDOWN_RE.sub("", text)
    cleaned = _SENSITIVE_DIGIT_RUN_RE.sub("[redacted]", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned


class OutputGuardrailProcessor(FrameProcessor):
    """Strips inline `<think>...</think>` blocks, markdown, and prompt/PII leaks before TTS.

    Runs between the Groq LLM and Sarvam TTS so internal reasoning tokens, markdown
    symbols, or unsafe echoes never get spoken aloud to the caller.
    """

    def __init__(self, is_close_armed: Callable[[], bool] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._in_think = False
        self._tag_buffer = ""
        self._turn_text_parts: list[str] = []
        self._is_close_armed = is_close_armed or (lambda: False)

    def current_turn_asked_question(self) -> bool:
        """Return whether the current/latest streamed LLM turn spoke a question."""
        return "?" in "".join(self._turn_text_parts)

    def set_close_armed_check(self, is_close_armed: Callable[[], bool]) -> None:
        """Register predicate suppressing trailing LLM text once call close is armed."""
        self._is_close_armed = is_close_armed

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame) and direction == FrameDirection.DOWNSTREAM:
            self._turn_text_parts.clear()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMTextFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._is_close_armed():
                self._tag_buffer = ""
                self._in_think = False
                self._turn_text_parts.clear()
                return
            cleaned = self._filter_chunk(frame.text)
            if cleaned:
                self._turn_text_parts.append(cleaned)
                await self.push_frame(LLMTextFrame(text=cleaned), direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._is_close_armed():
                self._tag_buffer = ""
                self._in_think = False
                self._turn_text_parts.clear()
                await self.push_frame(frame, direction)
                return
            tail = self._flush_tail()
            if tail:
                self._turn_text_parts.append(tail)
                await self.push_frame(LLMTextFrame(text=tail), direction)
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

    def _filter_chunk(self, chunk: str) -> str:
        """Consume one streamed LLM text chunk and emit safe spoken characters."""
        self._tag_buffer += chunk
        output: list[str] = []

        while self._tag_buffer:
            if self._in_think:
                end_idx = self._tag_buffer.find("</think>")
                if end_idx != -1:
                    self._tag_buffer = self._tag_buffer[end_idx + len("</think>") :]
                    self._in_think = False
                    continue
                if len(self._tag_buffer) > 7:
                    self._tag_buffer = self._tag_buffer[-7:]
                break

            start_idx = self._tag_buffer.find("<think>")
            if start_idx != -1:
                if start_idx > 0:
                    output.append(self._tag_buffer[:start_idx])
                self._tag_buffer = self._tag_buffer[start_idx + len("<think>") :]
                self._in_think = True
                continue

            lt_idx = self._tag_buffer.rfind("<")
            if lt_idx != -1 and "<think>".startswith(self._tag_buffer[lt_idx:]):
                if lt_idx > 0:
                    output.append(self._tag_buffer[:lt_idx])
                self._tag_buffer = self._tag_buffer[lt_idx:]
                break

            output.append(self._tag_buffer)
            self._tag_buffer = ""

        return sanitize_spoken_text("".join(output))

    def _flush_tail(self) -> str:
        """Flush buffered text at response end when not inside an unclosed think block."""
        if self._in_think:
            self._tag_buffer = ""
            self._in_think = False
            return ""
        tail = self._tag_buffer
        self._tag_buffer = ""
        return sanitize_spoken_text(tail)


# Preserve backwards-compatible symbol name.
ThinkTagSanitizer = OutputGuardrailProcessor


class ClosingInputGate(FrameProcessor):
    """Blocks incoming caller audio, VAD, and STT transcripts once closing is armed.

    Prevents caller interruptions, echo bleed, or late STT fragments from cutting
    off Anu's spoken closing line or triggering extra LLM turns after `end_call`.
    """

    _BLOCKED_TYPES = (
        InputAudioRawFrame,
        TranscriptionFrame,
        InterimTranscriptionFrame,
        VADUserStartedSpeakingFrame,
        UserStartedSpeakingFrame,
    )

    def __init__(self, is_close_armed: Callable[[], bool] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._is_close_armed = is_close_armed or (lambda: False)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if (
            direction == FrameDirection.DOWNSTREAM
            and self._is_close_armed()
            and isinstance(frame, self._BLOCKED_TYPES)
        ):
            return
        await self.push_frame(frame, direction)


class SpeakingStateTracker(FrameProcessor):
    """Tracks whether Anu is currently speaking and how many replies she has delivered."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.is_bot_speaking = False
        self.bot_turns_started = 0
        self.bot_turns_finished = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self.is_bot_speaking = True
            self.bot_turns_started += 1
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.is_bot_speaking = False
            self.bot_turns_finished += 1
        await self.push_frame(frame, direction)


class CallDurationController:
    """Enforces clean per-call cutoff with an optional spoken closing inside the 60s ceiling."""

    def __init__(
        self,
        *,
        max_seconds: int,
        cut_after_seconds: int | None = 55,
        closing_line: str | None = None,
        speaking_tracker: SpeakingStateTracker,
        queue_frame: Callable[[Frame], Awaitable[None]],
        notify_client: Callable[[dict], Awaitable[None]],
        end_session: Callable[[str], Awaitable[None]],
        is_close_armed: Callable[[], bool] | None = None,
        mark_close_armed: Callable[[], None] | None = None,
    ):
        self._max_seconds = max(1, max_seconds)
        if cut_after_seconds is not None and self._max_seconds >= cut_after_seconds:
            self._cut_seconds = cut_after_seconds
        else:
            self._cut_seconds = self._max_seconds
        self._closing_line = closing_line
        self._speaking_tracker = speaking_tracker
        self._queue_frame = queue_frame
        self._notify_client = notify_client
        self._end_session = end_session
        self._is_close_armed = is_close_armed or (lambda: False)
        self._mark_close_armed = mark_close_armed or (lambda: None)
        self._task: asyncio.Task | None = None
        self._stopped = False

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="vcompany-call-timer")

    async def stop(self) -> None:
        self._stopped = True
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _run(self) -> None:
        try:
            await asyncio.sleep(self._cut_seconds)
            if self._stopped or self._is_close_armed():
                return

            grace_elapsed = 0.0
            while self._speaking_tracker.is_bot_speaking and grace_elapsed < 1.25:
                await asyncio.sleep(0.25)
                grace_elapsed += 0.25

            if self._stopped or self._is_close_armed():
                return

            self._mark_close_armed()
            logger.info(
                f"Call reached {self._cut_seconds}s cutoff (max {self._max_seconds}s); closing session."
            )

            if self._closing_line:
                prior_finished = self._speaking_tracker.bot_turns_finished
                await self._queue_frame(
                    TTSSpeakFrame(text=self._closing_line, append_to_context=False)
                )
                started_wait = 0.0
                while (
                    not self._speaking_tracker.is_bot_speaking
                    and self._speaking_tracker.bot_turns_finished == prior_finished
                    and started_wait < 2.0
                ):
                    await asyncio.sleep(0.1)
                    started_wait += 0.1

                play_wait = 0.0
                while self._speaking_tracker.is_bot_speaking and play_wait < 4.0:
                    await asyncio.sleep(0.1)
                    play_wait += 0.1

                await asyncio.sleep(0.25)

            payload: dict = {
                "type": "call_ended",
                "reason": "time_limit",
                "max_seconds": self._cut_seconds,
            }
            if self._closing_line:
                payload["closing_line"] = self._closing_line

            try:
                await self._notify_client(payload)
            except Exception:
                pass

            await self._end_session("max_call_duration_reached")
        except asyncio.CancelledError:
            pass
