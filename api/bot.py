"""Pipecat pipeline assembly, tool calling (end_call), and WebSocket runner for Anu (V Company)."""

import asyncio
from dataclasses import dataclass, field
import os
from typing import Any, Literal

from fastapi import WebSocket
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    FunctionCallResultProperties,
    LLMRunFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frameworks.rtvi import RTVIObserverParams, RTVIProcessor
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from api.human_touch import HumanTouchProcessor, human_sounds_enabled
from api.processors import (
    CallDurationController,
    ClosingInputGate,
    OutputGuardrailProcessor,
    SpeakingStateTracker,
)
from api.prompts import (
    ScenarioId,
    build_system_prompt,
    get_scenario,
    sanitize_context_value,
)

ANU_TTS_VOICE = "kavitha_te_conversation"
ANU_TTS_LANGUAGE = "en-IN"
VALID_REASONING_EFFORTS: set[str] = {"low", "medium", "high"}
VALID_MODELS: set[str] = {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}

END_CALL_CLOSINGS: dict[str, str] = {
    "completed": "Thank you for your time, have a good day.",
    "busy": "No worries at all, catch you another time. Have a good day.",
    "wrong_person": "Sorry for disturbing you. Have a good day.",
    "stop": "Got it, won't call again. Have a good day.",
    "abusive": "Okay, I'll end the call here. Have a good day.",
}

END_CALL_DESCRIPTION = (
    "End the V Company call cleanly (write NO text—system speaks the closing thank-you line). "
    "Reasons: completed (ONLY after resolving the workflow AND caller says no/nothing/bye—NEVER before resolving, NEVER on off-topic replies, NEVER in the same turn you ask a question, nor on 'yes'/'okay' mid-flow), "
    "busy (driving, meeting, call later—NEVER on 'one second' pauses), "
    "wrong_person (explicit no/wrong number/different person—NEVER on STT phonetic spelling of the same name like 'Sir Guru' for 'Sarguru'; speaks 'Sorry for disturbing you. Have a good day.'), "
    "stop (caller asks to cut/end the call, hang up, disconnect, or stop calling—call immediately with NO text), "
    "abusive (personal profanity or sexual/flirtatious remarks repeated after one calm warning, never service complaints)."
)


@dataclass
class VoiceSessionConfig:
    """Validated per-call configuration passed from the web client."""

    scenario: ScenarioId = "cod_verify"
    llm_model: str = "openai/gpt-oss-120b"
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    noise_filter: bool = True
    max_duration_secs: int = 60
    context_overrides: dict[str, str] = field(default_factory=dict)
    custom_prompt: str | None = None

    def normalized(self) -> "VoiceSessionConfig":
        """Clamp and sanitize user-supplied options against allowed values."""
        llm_model = self.llm_model if self.llm_model in VALID_MODELS else "openai/gpt-oss-120b"
        effort = self.reasoning_effort if self.reasoning_effort in VALID_REASONING_EFFORTS else "low"
        max_secs = max(30, min(240, int(self.max_duration_secs)))
        return VoiceSessionConfig(
            scenario=self.scenario,
            llm_model=llm_model,
            reasoning_effort=effort,  # type: ignore[arg-type]
            noise_filter=bool(self.noise_filter),
            max_duration_secs=max_secs,
            context_overrides=self.context_overrides,
            custom_prompt=self.custom_prompt,
        )


def build_end_call_tools(handler: Any | None = None) -> ToolsSchema:
    """Build the Pipecat ToolsSchema exposing `end_call(reason)` to Groq GPT-OSS."""
    return ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="end_call",
                description=END_CALL_DESCRIPTION,
                properties={
                    "reason": {
                        "type": "string",
                        "enum": list(END_CALL_CLOSINGS.keys()),
                        "description": "Reason the V Company call is ending.",
                    }
                },
                required=["reason"],
                handler=handler,
            )
        ]
    )


def validate_end_call_request(reason: str, bot_turns_started: int) -> tuple[bool, str]:
    """Validate an LLM `end_call(reason)` invocation against V Company guardrails."""
    clean_reason = str(reason or "").strip().lower()
    if clean_reason not in END_CALL_CLOSINGS:
        allowed = ", ".join(END_CALL_CLOSINGS.keys())
        return False, f"Invalid end_call reason. Use one of: {allowed}."
    if clean_reason == "completed" and bot_turns_started <= 1:
        return (
            False,
            "The workflow has not been completed yet. Reply to the caller and finish the "
            "V Company task before calling end_call(reason='completed').",
        )
    return True, clean_reason


def should_defer_completed_end_call(reason: str, current_turn_asked_question: bool) -> bool:
    """Defer `completed` hangup when the LLM asked a question in the very same turn."""
    return reason == "completed" and current_turn_asked_question


def build_rtvi_observer_params() -> RTVIObserverParams:
    """Build RTVI observer settings so client speaker state follows filtered Silero VAD."""
    return RTVIObserverParams(
        bot_output_enabled=True,
        user_input_enabled=True,
        user_speaking_enabled=True,
        vad_user_speaking_enabled=True,
        bot_speaking_enabled=True,
        user_audio_level_enabled=False,
        bot_audio_level_enabled=False,
    )


_DEFAULT_STT_KEYTERMS: tuple[str, ...] = (
    "Anu",
    "V Company",
    "cut the call",
    "end the call",
    "hang up",
    "disconnect",
    "stop calling",
    "wrong person",
    "wrong number",
    "reschedule",
    "cancel",
    "cash on delivery",
)


def build_stt_keyterms(config: VoiceSessionConfig) -> list[str]:
    """Build capped Saaras v4 recognition hints from scenario context and hangup phrases."""
    scenario = get_scenario(config.scenario)
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = term.strip()[:64]
        lowered = cleaned.lower()
        if cleaned and not cleaned.isdigit() and lowered not in seen:
            seen.add(lowered)
            terms.append(cleaned)

    for key, default_val in scenario.default_context.items():
        override_val = (config.context_overrides or {}).get(key)
        raw = override_val if override_val else default_val
        cleaned = sanitize_context_value(scenario.id, key, raw)
        _add(cleaned)

    for phrase in _DEFAULT_STT_KEYTERMS:
        _add(phrase)

    return terms[:50]


def build_pipeline_components(config: VoiceSessionConfig) -> dict:
    """Build Pipecat service instances for inspection/testing or live execution."""
    cfg = config.normalized()
    sarvam_api_key = os.environ.get("SARVAM_API_KEY", "").strip()
    groq_api_key = os.environ.get("GROQ_API_KEY", "").strip()

    if not sarvam_api_key:
        raise RuntimeError("Missing SARVAM_API_KEY environment variable")
    if not groq_api_key:
        raise RuntimeError("Missing GROQ_API_KEY environment variable")

    system_prompt = build_system_prompt(
        cfg.scenario,
        context_overrides=cfg.context_overrides,
        custom_prompt_override=cfg.custom_prompt,
    )

    stt = SarvamSTTService(
        api_key=sarvam_api_key,
        sample_rate=16000,
        keyterms=build_stt_keyterms(cfg),
        settings=SarvamSTTService.Settings(
            model="saaras:v4",
            language=Language.EN_IN,
        ),
    )

    llm = GroqLLMService(
        api_key=groq_api_key,
        settings=GroqLLMService.Settings(
            model=cfg.llm_model,
            reasoning_effort=cfg.reasoning_effort,
            max_completion_tokens=300,
            system_instruction=system_prompt,
        ),
    )

    tts = SarvamTTSService(
        api_key=sarvam_api_key,
        sample_rate=24000,
        settings=SarvamTTSService.Settings(
            model="bulbul:v4-flash",
            voice=ANU_TTS_VOICE,
            language=ANU_TTS_LANGUAGE,
            min_buffer_size=30,
            max_chunk_length=150,
            pace=1.05,
            pitch=0.1,
            loudness=0.70,
            temperature=0.78,
        ),
    )

    tools = build_end_call_tools()
    context = LLMContext(tools=tools)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            user_turn_strategies=UserTurnStrategies(
                stop=[
                    TurnAnalyzerUserTurnStopStrategy(
                        turn_analyzer=LocalSmartTurnAnalyzerV3(
                            params=SmartTurnParams(stop_secs=1.6)
                        )
                    )
                ]
            ),
        ),
    )

    return {
        "config": cfg,
        "system_prompt": system_prompt,
        "stt": stt,
        "llm": llm,
        "tts": tts,
        "tools": tools,
        "context": context,
        "user_aggregator": user_aggregator,
        "assistant_aggregator": assistant_aggregator,
        "output_guardrail": OutputGuardrailProcessor(),
        "human_touch": HumanTouchProcessor(rate=24000) if human_sounds_enabled() else None,
        "speaking_tracker": SpeakingStateTracker(),
    }


async def run_voice_bot(websocket: WebSocket, config: VoiceSessionConfig) -> None:
    """Run one full-duplex Anu voice session over an accepted FastAPI WebSocket."""
    cfg = config.normalized()
    components = build_pipeline_components(cfg)

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_in_filter=RNNoiseFilter() if cfg.noise_filter else None,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
            add_wav_header=False,
            serializer=ProtobufFrameSerializer(),
            session_timeout=cfg.max_duration_secs + 30,
        ),
    )

    speaking_tracker: SpeakingStateTracker = components["speaking_tracker"]
    human_touch: HumanTouchProcessor | None = components["human_touch"]
    output_guardrail: OutputGuardrailProcessor = components["output_guardrail"]

    close_armed = False
    close_task: asyncio.Task | None = None
    output_guardrail.set_close_armed_check(lambda: close_armed)

    pipeline_processors = [
        transport.input(),
        ClosingInputGate(is_close_armed=lambda: close_armed),
        components["stt"],
        ClosingInputGate(is_close_armed=lambda: close_armed),
        components["user_aggregator"],
        components["llm"],
        output_guardrail,
        components["tts"],
        *([human_touch] if human_touch is not None else []),
        transport.output(),
        speaking_tracker,
        components["assistant_aggregator"],
    ]
    pipeline = Pipeline(pipeline_processors)

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=cfg.max_duration_secs + 15,
        rtvi_observer_params=build_rtvi_observer_params(),
    )

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)

    async def notify_client(payload: dict) -> None:
        if worker.rtvi:
            await worker.rtvi.send_server_message(payload)

    async def end_session(reason: str) -> None:
        try:
            await worker.end(reason=reason)
        except Exception as exc:
            logger.warning(f"Graceful worker.end failed ({exc}); cancelling runner")
            await runner.cancel()

    def mark_close_armed() -> None:
        nonlocal close_armed
        close_armed = True

    timer = CallDurationController(
        max_seconds=cfg.max_duration_secs,
        cut_after_seconds=55,
        closing_line=END_CALL_CLOSINGS["completed"],
        speaking_tracker=speaking_tracker,
        queue_frame=worker.queue_frame,
        notify_client=notify_client,
        end_session=end_session,
        is_close_armed=lambda: close_armed,
        mark_close_armed=mark_close_armed,
    )

    async def _speak_closing_and_end(reason: str, closing_line: str) -> None:
        await timer.stop()
        # Let any just-queued phrase finish speaking before playing the closing line.
        max_wait = 0.4 if reason == "stop" else 1.5
        wait_active = 0.0
        while speaking_tracker.is_bot_speaking and wait_active < max_wait:
            await asyncio.sleep(0.1)
            wait_active += 0.1
        await asyncio.sleep(0.05)
        prior_finished = speaking_tracker.bot_turns_finished
        await worker.queue_frame(TTSSpeakFrame(text=closing_line, append_to_context=False))

        # Wait briefly for closing audio to start, then finish playing before disconnect.
        started_wait = 0.0
        while (
            not speaking_tracker.is_bot_speaking
            and speaking_tracker.bot_turns_finished == prior_finished
            and started_wait < 2.5
        ):
            await asyncio.sleep(0.1)
            started_wait += 0.1

        play_wait = 0.0
        while speaking_tracker.is_bot_speaking and play_wait < 6.0:
            await asyncio.sleep(0.15)
            play_wait += 0.15

        await asyncio.sleep(0.35)
        try:
            await notify_client(
                {"type": "call_ended", "reason": reason, "closing_line": closing_line}
            )
        except Exception:
            pass
        await end_session(f"tool_end_call:{reason}")

    async def handle_end_call(params: FunctionCallParams) -> None:
        nonlocal close_armed, close_task
        if close_armed:
            await params.result_callback(
                {"ok": True},
                properties=FunctionCallResultProperties(run_llm=False),
            )
            return

        raw_reason = str((params.arguments or {}).get("reason") or "")
        ok, detail = validate_end_call_request(raw_reason, speaking_tracker.bot_turns_started)
        if not ok:
            logger.warning(f"end_call({raw_reason!r}) rejected: {detail}")
            await params.result_callback(
                {"ok": False, "error": detail},
                properties=FunctionCallResultProperties(run_llm=True),
            )
            return

        if should_defer_completed_end_call(detail, output_guardrail.current_turn_asked_question()):
            logger.warning("end_call('completed') deferred because Anu just asked a question")
            await params.result_callback(
                {
                    "ok": False,
                    "deferred": True,
                    "error": "Wait for the caller to reply to your question before ending the call.",
                },
                properties=FunctionCallResultProperties(run_llm=False),
            )
            return

        close_armed = True
        closing_line = END_CALL_CLOSINGS[detail]
        logger.info(f"end_call({detail}) accepted; speaking closing line")
        await params.result_callback(
            {"ok": True, "reason": detail, "closing_line": closing_line},
            properties=FunctionCallResultProperties(run_llm=False),
        )
        close_task = asyncio.create_task(
            _speak_closing_and_end(detail, closing_line),
            name="vcompany-tool-end-call",
        )

    components["llm"].register_function("end_call", handle_end_call)

    greeted = False

    if worker.rtvi:

        @worker.rtvi.event_handler("on_client_ready")
        async def on_client_ready(rtvi: RTVIProcessor):
            nonlocal greeted
            if greeted:
                return
            greeted = True
            logger.info(f"Client ready; starting Anu ({cfg.scenario}, {cfg.max_duration_secs}s)")
            await notify_client(
                {
                    "type": "call_started",
                    "scenario": cfg.scenario,
                    "max_seconds": cfg.max_duration_secs,
                }
            )
            timer.start()
            await asyncio.sleep(0.05)
            await worker.queue_frame(LLMRunFrame())

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport_ref, ws):
        logger.info("Client disconnected; cleaning up Anu session")
        await timer.stop()
        if close_task and not close_task.done():
            close_task.cancel()
        await runner.cancel()

    @transport.event_handler("on_session_timeout")
    async def on_session_timeout(transport_ref, ws):
        logger.info("WebSocket transport session_timeout triggered")
        await timer.stop()
        await end_session("transport_session_timeout")

    try:
        await runner.run()
    finally:
        await timer.stop()
        if close_task and not close_task.done():
            close_task.cancel()
