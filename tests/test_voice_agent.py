"""Automated unit and pipeline tests for V Company's Anu voice agent (zero API calls)."""

import random
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.index as api_index
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transcriptions.language import Language
from pipecat.workers.runner import WorkerRunner

from api.bot import (
    END_CALL_CLOSINGS,
    END_CALL_DESCRIPTION,
    VoiceSessionConfig,
    build_pipeline_components,
    build_rtvi_observer_params,
    build_stt_keyterms,
    should_defer_completed_end_call,
    validate_end_call_request,
)
from api.human_touch import HumanTouchProcessor, Humanizer, breath_variants, cough_variants
from api.index import app
from api.rate_limit import QUOTA_COOKIE_NAME, reset_rate_limiter_for_tests
from api.processors import (
    CallDurationController,
    ClosingInputGate,
    OutputGuardrailProcessor,
    SpeakingStateTracker,
    sanitize_spoken_text,
)
from api.prompts import (
    FIELD_RULES,
    MAX_ALPHA_CHARS,
    MAX_CUSTOM_PROMPT_CHARS,
    MAX_NUMBER_CHARS,
    SCENARIOS,
    build_system_prompt,
    sanitize_context_value,
    sanitize_custom_prompt,
)


class _Collector(FrameProcessor):
    """Test helper processor that records downstream frames."""

    def __init__(self):
        super().__init__()
        self.frames = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self.frames.append(frame)
        await self.push_frame(frame, direction)


def test_all_three_vcompany_prompts_have_human_rules_and_guardrails():
    assert set(SCENARIOS.keys()) == {
        "cod_verify",
        "appointment_reminder",
        "post_service_feedback",
    }
    assert "order_id" not in FIELD_RULES["cod_verify"]
    assert "delivery_city" not in FIELD_RULES["cod_verify"]
    assert "location" not in FIELD_RULES["appointment_reminder"]
    assert "technician_note" not in FIELD_RULES["appointment_reminder"]
    assert "reference_id" not in FIELD_RULES["post_service_feedback"]

    # Date and time must be separate fields across every scenario.
    for required_pair in (
        ("cod_verify", "delivery_date", "delivery_time"),
        ("appointment_reminder", "appointment_date", "appointment_time"),
        ("post_service_feedback", "service_date", "service_time"),
    ):
        sid, date_key, time_key = required_pair
        assert date_key in FIELD_RULES[sid]
        assert time_key in FIELD_RULES[sid]
        assert FIELD_RULES[sid][date_key].kind == "select"
        assert FIELD_RULES[sid][time_key].kind == "select"

    for scenario_id, scenario in SCENARIOS.items():
        assert scenario.default_context["customer_name"] == "Varun"
        prompt = build_system_prompt(scenario_id)
        assert "{" not in prompt
        assert "}" not in prompt
        assert not any("\u0900" <= ch <= "\u097f" for ch in prompt)
        assert "\\n" not in scenario.role_prompt
        assert len(prompt) < 4600

        assert "Anu" in prompt
        assert "V Company" in prompt
        assert "60s" in prompt
        assert "NEVER Hindi numbers" in prompt
        assert "Romanized Hindi/Hinglish" in prompt
        assert "NEVER Devanagari" in prompt
        assert "Wed, 16 Dec" in prompt
        assert "Wednesday, sixteenth December" in prompt
        assert "Unbreakable Guardrails" in prompt
        assert "end_call" in prompt
        assert "Umm," in prompt
        assert "Hmm," in prompt
        assert "Ah," in prompt
        assert "So," in prompt
        assert "finee" not in prompt.lower()
        assert "okayyy" not in prompt.lower()
        assert "Sir Guru" in prompt
        assert "Off-topic/flirt" in prompt
        assert "sexual/flirtatious" in prompt
        assert "Hi, I'm Anu, an AI assistant" in prompt
        assert "This is a demo call." in prompt
        assert "Am I speaking with " in prompt
        assert 'end_call(reason="wrong_person")' in prompt
        assert "Sorry for disturbing you. Have a good day." in prompt
        assert "Of course, take your time." in prompt
        assert "Okay, I'll wait." in prompt
        assert "Question+bye" in prompt
        assert "valid feedback, NOT abuse" in prompt
        assert "Great!" not in prompt
        assert "!" not in prompt
        assert "order_id" not in prompt.lower()
        assert "delivery_city" not in prompt.lower()
        assert "bengaluru" not in prompt.lower()
        assert "technician_note" not in prompt.lower()
        assert "reference_id" not in prompt.lower()


def test_scenario_specific_edge_cases_and_turn2_continuity():
    cod = SCENARIOS["cod_verify"]
    assert "calling from V Company" not in cod.opening_summary_template
    assert "you will be receiving it " in cod.role_prompt
    assert "different time" in cod.role_prompt
    assert "cannot edit amount" in cod.role_prompt
    assert "family member ordered" in cod.role_prompt
    assert "paid by UPI already" in cod.role_prompt
    assert "guard/neighbor" in cod.role_prompt
    assert "Already cancelled/delivered" in cod.role_prompt
    assert "Partial reschedule" in cod.role_prompt

    appt = SCENARIOS["appointment_reminder"]
    assert "calling from V Company" not in appt.opening_summary_template
    assert "Already moved/cancelled/completed" in appt.role_prompt
    assert "Wants to cancel now" in appt.role_prompt
    assert "Running 15-30m late" in appt.role_prompt
    assert "Household member attending" in appt.role_prompt
    assert "call beforehand" in appt.role_prompt

    fb = SCENARIOS["post_service_feedback"]
    assert "calling from V Company" not in fb.opening_summary_template
    assert "NEVER ask for a rating" in fb.role_prompt
    assert "Work still in progress" in fb.role_prompt
    assert "Non-numeric" in fb.role_prompt
    assert "score+reason together" in fb.role_prompt
    assert "Already rated on WhatsApp/app" in fb.role_prompt


def test_context_field_char_limits_and_sanitization():
    assert MAX_ALPHA_CHARS == 10
    assert MAX_NUMBER_CHARS == 6

    for scenario_id, rules in FIELD_RULES.items():
        for field_key, rule in rules.items():
            if rule.kind == "letters":
                mixed = "Ab12!Cd34EfGhIj"
                cleaned = sanitize_context_value(scenario_id, field_key, mixed)
                assert cleaned == "AbCdEfGhIj"
                assert len(cleaned) == 10
                assert sanitize_context_value(scenario_id, field_key, "12345") == ""
            elif rule.kind == "numbers":
                mixed = "₹98abc765432"
                cleaned = sanitize_context_value(scenario_id, field_key, mixed)
                assert cleaned == "987654"
                assert len(cleaned) == 6
                assert sanitize_context_value(scenario_id, field_key, "abcdef") == ""
            else:
                oversized = f"<script>{'A' * (rule.max_len + 40)}</script>"
                cleaned = sanitize_context_value(scenario_id, field_key, oversized)
                assert len(cleaned) <= rule.max_len
                assert "<" not in cleaned
                assert ">" not in cleaned

    huge_prompt = "P" * (MAX_CUSTOM_PROMPT_CHARS + 200)
    assert len(sanitize_custom_prompt(huge_prompt) or "") == MAX_CUSTOM_PROMPT_CHARS


def test_prompt_overrides_and_context():
    prompt = build_system_prompt(
        "cod_verify",
        context_overrides={"customer_name": "Kiran Rao", "cod_amount": "₹2,100"},
        custom_prompt_override="Verify COD politely for V Company.",
    )
    assert "Kiran Rao" in prompt
    assert "2100 rupees" in prompt
    assert "Verify COD politely for V Company." in prompt
    assert "Unbreakable Guardrails" in prompt
    assert "Identity Gate" in prompt
    assert "NEVER Devanagari" in prompt
    assert "{" not in prompt and "}" not in prompt


def test_sanitize_spoken_text_blocks_markdown_pii_and_prompt_leaks():
    assert sanitize_spoken_text("**Hello** `world` #1") == "Hello world 1"
    assert sanitize_spoken_text("Card 4111222233334444 ok") == "Card [redacted] ok"
    assert sanitize_spoken_text("Here is GUARDRAILS_RULES secret") == ""


@pytest.mark.asyncio
async def test_output_guardrail_handles_split_think_chunks():
    guard = OutputGuardrailProcessor()
    collector = _Collector()
    pipeline = Pipeline([guard, collector])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(allow_interruptions=False),
        enable_rtvi=False,
        enable_turn_tracking=False,
    )
    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker_ref, frame):
        chunks = [
            "<thi",
            "nk>internal reasoning step</thi",
            "nk>Umm, Namaste! Main **Anu** hoon V Company se.",
        ]
        for chunk in chunks:
            await worker_ref.queue_frame(LLMTextFrame(text=chunk))
        await worker_ref.queue_frame(LLMFullResponseEndFrame())
        await worker_ref.queue_frame(EndFrame())

    await runner.run()

    spoken = "".join(f.text for f in collector.frames if isinstance(f, LLMTextFrame))
    assert "internal reasoning step" not in spoken
    assert "<think>" not in spoken
    assert "**" not in spoken
    assert "Umm, Namaste! Main Anu hoon V Company se." in spoken


def test_humanizer_injects_breath_in_pause_after_speech(monkeypatch):
    monkeypatch.setenv("ANU_BREATH_CHANCE", "1.0")
    monkeypatch.setenv("ANU_COUGH_CHANCE", "0.0")
    rate = 24000
    h = Humanizer(rate=rate, rng=random.Random(1))
    h.start_reply()
    # 2.5 seconds of voiced tone followed by 380 ms silence, then resumed speech.
    t = np.linspace(0, 2.5, int(2.5 * rate), endpoint=False)
    voiced = (np.sin(2 * np.pi * 220 * t) * 4000).astype(np.int16).tobytes()
    silence = np.zeros(int(0.38 * rate), dtype=np.int16).tobytes()
    resume = (np.sin(2 * np.pi * 220 * t[:2400]) * 4000).astype(np.int16).tobytes()

    h.feed(voiced)
    h.feed(silence)
    out = h.feed(resume)
    tail = h.end_reply()
    combined = np.frombuffer(out + tail, dtype=np.int16)
    pause_window = combined[: int(0.38 * rate)]
    assert np.any(pause_window != 0)
    h.drop()


def test_humanizer_mid_speech_soft_cough_and_warm_spectrum(monkeypatch):
    monkeypatch.setenv("ANU_BREATH_CHANCE", "0.0")
    monkeypatch.setenv("ANU_COUGH_CHANCE", "1.0")
    rate = 24000

    # Verify synthesized breaths and off-mic coughs stay warm (< 5% energy above 4 kHz).
    for clip in breath_variants(rate) + cough_variants(rate):
        freqs = np.fft.rfftfreq(len(clip), 1 / rate)
        power = np.abs(np.fft.rfft(clip)) ** 2
        high_ratio = float(np.sum(power[freqs > 4000]) / (np.sum(power) + 1e-12))
        assert high_ratio < 0.05
        assert abs(float(clip[0])) < 0.05 and abs(float(clip[-1])) < 0.05

    h = Humanizer(rate=rate, rng=random.Random(3))
    # Reply 1 calibrates speech volume and does not cough.
    h.start_reply()
    t = np.linspace(0, 2.0, int(2.0 * rate), endpoint=False)
    voiced = (np.sin(2 * np.pi * 220 * t) * 4200).astype(np.int16).tobytes()
    h.feed(voiced)
    h.end_reply()
    assert not h.coughed

    # Reply 2 hits a clause pause while speaking -> triggers mid-speech off-mic cough once.
    h.start_reply()
    clause_pause = np.zeros(int(0.18 * rate), dtype=np.int16).tobytes()
    resume = (np.sin(2 * np.pi * 220 * t[:2400]) * 4200).astype(np.int16).tobytes()
    h.feed(voiced[: int(0.5 * rate) * 2])
    h.feed(clause_pause)
    resumed_chunk = h.feed(resume)
    assert h.coughed
    assert len(resumed_chunk) > len(clause_pause)
    h.end_reply()


def test_validate_end_call_request_guardrails():
    ok, msg = validate_end_call_request("completed", bot_turns_started=1)
    assert not ok
    assert "not been completed" in msg

    ok, reason = validate_end_call_request("completed", bot_turns_started=2)
    assert ok and reason == "completed"

    ok, reason = validate_end_call_request("wrong_person", bot_turns_started=1)
    assert ok and reason == "wrong_person"
    assert END_CALL_CLOSINGS["wrong_person"] == "Sorry for disturbing you. Have a good day."

    ok, err = validate_end_call_request("unknown_reason", bot_turns_started=3)
    assert not ok
    assert "Invalid end_call reason" in err

    assert "one second" in END_CALL_DESCRIPTION
    assert "service complaints" in END_CALL_DESCRIPTION
    assert "Sorry for disturbing you. Have a good day." in END_CALL_DESCRIPTION
    assert END_CALL_CLOSINGS["completed"].startswith("Thank you")
    assert should_defer_completed_end_call("completed", True)
    assert not should_defer_completed_end_call("completed", False)
    assert not should_defer_completed_end_call("stop", True)


@pytest.mark.asyncio
async def test_output_guardrail_tracks_same_turn_questions():
    import asyncio

    guardrail = OutputGuardrailProcessor()
    collector = _Collector()
    pipeline = Pipeline([guardrail, collector])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(allow_interruptions=False),
        enable_rtvi=False,
        enable_turn_tracking=False,
    )
    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)

    snapshots = []

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker_ref, frame):
        await worker_ref.queue_frame(LLMFullResponseStartFrame())
        await worker_ref.queue_frame(LLMTextFrame(text="Got it, marked cancelled. Anything else?"))
        await worker_ref.queue_frame(LLMFullResponseEndFrame())
        await asyncio.sleep(0.05)
        snapshots.append(guardrail.current_turn_asked_question())

        await worker_ref.queue_frame(LLMFullResponseStartFrame())
        await worker_ref.queue_frame(LLMTextFrame(text="Okay, I see."))
        await worker_ref.queue_frame(LLMFullResponseEndFrame())
        await asyncio.sleep(0.05)
        snapshots.append(guardrail.current_turn_asked_question())
        await worker_ref.queue_frame(EndFrame())

    await runner.run()
    assert snapshots == [True, False]


@pytest.mark.asyncio
async def test_call_duration_controller_cuts_at_55s_with_clean_closing():
    tracker = SpeakingStateTracker()
    queued_frames = []
    notifications = []
    ended_reasons = []

    async def queue_frame(frame):
        queued_frames.append(frame)

    async def notify_client(payload):
        notifications.append(payload)

    async def end_session(reason):
        ended_reasons.append(reason)

    controller = CallDurationController(
        max_seconds=60,
        cut_after_seconds=55,
        closing_line="Thank you for your time, have a good day.",
        speaking_tracker=tracker,
        queue_frame=queue_frame,
        notify_client=notify_client,
        end_session=end_session,
    )
    assert controller._cut_seconds == 55

    # Verify runtime cutoff speaks closing cleanly without premature 15s-left warning.
    armed = False

    def mark_armed():
        nonlocal armed
        armed = True

    fast_controller = CallDurationController(
        max_seconds=1,
        cut_after_seconds=1,
        closing_line="Thank you for your time, have a good day.",
        speaking_tracker=tracker,
        queue_frame=queue_frame,
        notify_client=notify_client,
        end_session=end_session,
        is_close_armed=lambda: armed,
        mark_close_armed=mark_armed,
    )
    fast_controller.start()
    assert fast_controller._task is not None
    await fast_controller._task
    assert armed
    assert len(queued_frames) == 1
    assert isinstance(queued_frames[0], TTSSpeakFrame)
    assert queued_frames[0].text == "Thank you for your time, have a good day."
    assert notifications == [
        {
            "type": "call_ended",
            "reason": "time_limit",
            "max_seconds": 1,
            "closing_line": "Thank you for your time, have a good day.",
        }
    ]
    assert ended_reasons == ["max_call_duration_reached"]


def test_health_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "test_sarvam")
    monkeypatch.setenv("GROQ_API_KEY", "test_groq")
    monkeypatch.setenv("MAX_CALL_DURATION_SECS", "60")
    monkeypatch.setenv("DAILY_CALL_LIMIT", "3")
    reset_rate_limiter_for_tests(state_path=tmp_path / "rl.json")

    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["company"] == "V Company"
    assert data["agent"] == "Anu"
    assert data["maxCallDurationSecs"] == 60
    assert data["quota"]["limit"] == 3
    assert data["quota"]["used"] == 0
    assert data["quota"]["remaining"] == 3
    assert "end_call" in data["models"]["tools"]
    assert len(data["scenarios"]) == 3


def test_build_pipeline_components_initializes_tools_and_human_touch(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test_sarvam")
    monkeypatch.setenv("GROQ_API_KEY", "test_groq")

    cfg = VoiceSessionConfig(
        scenario="appointment_reminder",
        llm_model="openai/gpt-oss-120b",
        reasoning_effort="low",
        noise_filter=True,
        max_duration_secs=60,
    )
    parts = build_pipeline_components(cfg)
    assert parts["config"].max_duration_secs == 60
    assert "Anu" in parts["system_prompt"]
    assert "V Company" in parts["system_prompt"]
    assert parts["stt"]._settings.model == "saaras:v4"
    assert parts["stt"]._settings.language == Language.EN_IN
    assert parts["stt"]._get_language_string() == "en-IN"
    assert "cut the call" in parts["stt"]._keyterms

    keyterms = build_stt_keyterms(
        VoiceSessionConfig(
            scenario="cod_verify",
            context_overrides={"customer_name": "Sarguru", "item_name": "Purifier"},
        )
    )
    assert "Sarguru" in keyterms
    assert "cut the call" in keyterms
    assert "hang up" in keyterms
    assert len(keyterms) <= 50
    assert parts["tts"]._settings.model == "bulbul:v4-flash"
    assert parts["tts"]._settings.voice == "kavitha_te_conversation"
    assert parts["tts"]._settings.language == "en-IN"
    assert parts["tts"]._settings.pace == 1.05
    assert parts["tts"]._settings.pitch == 0.1
    assert parts["tts"]._settings.loudness == 0.70
    assert parts["tts"]._settings.temperature == 0.78
    assert parts["llm"]._settings.model == "openai/gpt-oss-120b"
    assert parts["llm"]._settings.reasoning_effort == "low"
    assert parts["llm"]._settings.max_completion_tokens == 300
    assert isinstance(parts["human_touch"], HumanTouchProcessor)
    assert len(parts["tools"].standard_tools) == 1
    assert parts["tools"].standard_tools[0].name == "end_call"
    turn_strategy = parts["user_aggregator"]._params.user_turn_strategies.stop[0]
    assert turn_strategy._turn_analyzer.params.stop_secs == 1.6

    observer_params = build_rtvi_observer_params()
    assert observer_params.vad_user_speaking_enabled is True
    assert observer_params.user_speaking_enabled is True
    assert observer_params.bot_speaking_enabled is True


@pytest.mark.asyncio
async def test_closing_gates_suppress_post_end_call_input_and_llm_chatter():
    close_armed = False
    input_gate = ClosingInputGate(is_close_armed=lambda: close_armed)
    output_guard = OutputGuardrailProcessor(is_close_armed=lambda: close_armed)
    in_collector = _Collector()
    out_collector = _Collector()

    in_worker = PipelineWorker(
        Pipeline([input_gate, in_collector]),
        params=PipelineParams(allow_interruptions=False),
        enable_rtvi=False,
        enable_turn_tracking=False,
    )
    out_worker = PipelineWorker(
        Pipeline([output_guard, out_collector]),
        params=PipelineParams(allow_interruptions=False),
        enable_rtvi=False,
        enable_turn_tracking=False,
    )
    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(in_worker, out_worker)

    @in_worker.event_handler("on_pipeline_started")
    async def on_in_started(worker_ref, frame):
        nonlocal close_armed
        close_armed = False
        await worker_ref.queue_frame(
            InputAudioRawFrame(audio=b"\x00\x01", sample_rate=16000, num_channels=1)
        )
        await worker_ref.queue_frame(
            TranscriptionFrame(text="cut the call", user_id="u1", timestamp="t1")
        )
        await worker_ref.queue_frame(EndFrame())

    @out_worker.event_handler("on_pipeline_started")
    async def on_out_started(worker_ref, frame):
        await worker_ref.queue_frame(LLMTextFrame(text="Sure."))
        await worker_ref.queue_frame(LLMFullResponseEndFrame())
        await worker_ref.queue_frame(EndFrame())

    await runner.run()

    assert any(isinstance(f, InputAudioRawFrame) for f in in_collector.frames)
    assert any(isinstance(f, TranscriptionFrame) for f in in_collector.frames)
    assert any(isinstance(f, LLMTextFrame) and f.text == "Sure." for f in out_collector.frames)

    # Now arm close and confirm caller audio/VAD/transcripts and stray LLM chunks drop,
    # while TTSSpeakFrame passes untouched.
    close_armed = True
    in_collector.frames.clear()
    out_collector.frames.clear()

    in_worker2 = PipelineWorker(
        Pipeline([ClosingInputGate(is_close_armed=lambda: close_armed), in_collector]),
        params=PipelineParams(allow_interruptions=False),
        enable_rtvi=False,
        enable_turn_tracking=False,
    )
    out_worker2 = PipelineWorker(
        Pipeline([OutputGuardrailProcessor(is_close_armed=lambda: close_armed), out_collector]),
        params=PipelineParams(allow_interruptions=False),
        enable_rtvi=False,
        enable_turn_tracking=False,
    )
    runner2 = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner2.add_workers(in_worker2, out_worker2)

    @in_worker2.event_handler("on_pipeline_started")
    async def on_in2_started(worker_ref, frame):
        await worker_ref.queue_frame(
            InputAudioRawFrame(audio=b"\x00\x01", sample_rate=16000, num_channels=1)
        )
        await worker_ref.queue_frame(VADUserStartedSpeakingFrame())
        await worker_ref.queue_frame(UserStartedSpeakingFrame())
        await worker_ref.queue_frame(
            TranscriptionFrame(text="hello?", user_id="u1", timestamp="t2")
        )
        await worker_ref.queue_frame(EndFrame())

    @out_worker2.event_handler("on_pipeline_started")
    async def on_out2_started(worker_ref, frame):
        await worker_ref.queue_frame(LLMTextFrame(text="Anything else?"))
        await worker_ref.queue_frame(LLMFullResponseEndFrame())
        await worker_ref.queue_frame(
            TTSSpeakFrame(text=END_CALL_CLOSINGS["stop"], append_to_context=False)
        )
        await worker_ref.queue_frame(EndFrame())

    await runner2.run()

    assert not any(
        isinstance(
            f,
            (
                InputAudioRawFrame,
                TranscriptionFrame,
                VADUserStartedSpeakingFrame,
                UserStartedSpeakingFrame,
            ),
        )
        for f in in_collector.frames
    )
    assert any(isinstance(f, EndFrame) for f in in_collector.frames)
    assert not any(isinstance(f, LLMTextFrame) for f in out_collector.frames)
    assert any(
        isinstance(f, TTSSpeakFrame) and f.text == END_CALL_CLOSINGS["stop"]
        for f in out_collector.frames
    )


def test_daily_rate_limit_three_calls_blocks_fourth_and_incognito(monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "test_sarvam")
    monkeypatch.setenv("GROQ_API_KEY", "test_groq")
    monkeypatch.setenv("DAILY_CALL_LIMIT", "3")
    reset_rate_limiter_for_tests(state_path=tmp_path / "rl.json")

    client = TestClient(app)

    # Foreign origin is blocked before quota or ticket issuance.
    bad_origin = client.post("/api/call-ticket", headers={"Origin": "https://evil.example"})
    assert bad_origin.status_code == 403

    # 3 allowed calls per day without sign-in.
    for idx in range(1, 4):
        res = client.post("/api/call-ticket")
        assert res.status_code == 200
        body = res.json()
        assert isinstance(body["ticket"], str) and body["ticket"]
        assert body["quota"]["used"] == idx
        assert body["quota"]["remaining"] == 3 - idx

    # 4th attempt is blocked with HTTP 429.
    fourth = client.post("/api/call-ticket")
    assert fourth.status_code == 429
    assert fourth.json()["quota"]["remaining"] == 0

    # Incognito / cleared cookies from same IP is still blocked.
    incognito_client = TestClient(app)
    incognito_res = incognito_client.post("/api/call-ticket")
    assert incognito_res.status_code == 429
    assert incognito_res.json()["quota"]["remaining"] == 0

    # Tampering with quota cookie cannot bypass the server HMAC check or IP cap.
    incognito_client.cookies.set(QUOTA_COOKIE_NAME, "forged.signature")
    tampered = incognito_client.post("/api/call-ticket")
    assert tampered.status_code == 429

    # Missing API keys fails 503 without consuming quota.
    reset_rate_limiter_for_tests(state_path=tmp_path / "rl2.json")
    monkeypatch.delenv("SARVAM_API_KEY")
    missing_keys = client.post("/api/call-ticket")
    assert missing_keys.status_code == 503


def test_websocket_requires_single_use_ticket_and_clamps_duration_and_concurrency(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("SARVAM_API_KEY", "test_sarvam")
    monkeypatch.setenv("GROQ_API_KEY", "test_groq")
    monkeypatch.setenv("MAX_CALL_DURATION_SECS", "60")
    monkeypatch.setenv("DAILY_CALL_LIMIT", "3")
    reset_rate_limiter_for_tests(state_path=tmp_path / "rl_ws.json")

    captured_configs = []
    client = TestClient(app)

    async def fake_run_voice_bot(ws, cfg):
        captured_configs.append(cfg)
        # While active, concurrent ticket requests from the same caller must be rejected.
        concurrent = client.post("/api/call-ticket")
        assert concurrent.status_code == 429
        assert "already active" in concurrent.json()["detail"].lower()
        await ws.send_json({"type": "test_ok", "max_secs": cfg.max_duration_secs})
        await ws.close(code=1000)

    monkeypatch.setattr(api_index, "run_voice_bot", fake_run_voice_bot)

    # Missing ticket must fail immediately without calling run_voice_bot.
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/ws"):
            pass
    assert not captured_configs

    # Foreign Origin must fail immediately.
    res = client.post("/api/call-ticket")
    assert res.status_code == 200
    ticket = res.json()["ticket"]

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            f"/api/ws?ticket={ticket}",
            headers={"Origin": "https://evil.example"},
        ):
            pass
    assert not captured_configs

    # Valid single-use ticket connects and clamps client max_duration_secs=240 down to 60.
    with client.websocket_connect(f"/api/ws?ticket={ticket}&max_duration_secs=240") as ws:
        msg = ws.receive_json()
        assert msg == {"type": "test_ok", "max_secs": 60}
    assert len(captured_configs) == 1
    assert captured_configs[0].max_duration_secs == 60

    # Replaying the exact same ticket must fail.
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/api/ws?ticket={ticket}"):
            pass
    assert len(captured_configs) == 1

    # After active lock is released in finally, caller can still use remaining daily quota (call #2).
    res2 = client.post("/api/call-ticket")
    assert res2.status_code == 200
    assert res2.json()["quota"]["remaining"] == 1
