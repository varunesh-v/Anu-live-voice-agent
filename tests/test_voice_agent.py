"""Automated unit and pipeline tests for V Company's Anu voice agent (zero API calls)."""

import random
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pipecat.frames.frames import EndFrame, LLMFullResponseEndFrame, LLMTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from api.bot import (
    END_CALL_CLOSINGS,
    END_CALL_DESCRIPTION,
    VoiceSessionConfig,
    build_pipeline_components,
    validate_end_call_request,
)
from api.human_touch import HumanTouchProcessor, Humanizer, breath_variants, cough_variants
from api.index import app
from api.processors import (
    CallDurationController,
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
        assert "okayyy," in prompt
        assert "ahh," in prompt
        assert "uhh," in prompt
        assert "huhh," in prompt
        assert "finee" not in prompt.lower()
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


@pytest.mark.asyncio
async def test_call_duration_controller_cuts_at_58s_without_premature_warning():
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
        cut_after_seconds=58,
        speaking_tracker=tracker,
        queue_frame=queue_frame,
        notify_client=notify_client,
        end_session=end_session,
    )
    assert controller._cut_seconds == 58

    # Verify runtime cutoff fires cleanly with zero 15s-left call_warning or LLM end_call prompt.
    fast_controller = CallDurationController(
        max_seconds=1,
        cut_after_seconds=1,
        speaking_tracker=tracker,
        queue_frame=queue_frame,
        notify_client=notify_client,
        end_session=end_session,
    )
    fast_controller.start()
    assert fast_controller._task is not None
    await fast_controller._task
    assert queued_frames == []
    assert notifications == [{"type": "call_ended", "reason": "time_limit", "max_seconds": 1}]
    assert ended_reasons == ["max_call_duration_reached"]


def test_health_endpoint(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test_sarvam")
    monkeypatch.setenv("GROQ_API_KEY", "test_groq")
    monkeypatch.setenv("MAX_CALL_DURATION_SECS", "60")

    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["company"] == "V Company"
    assert data["agent"] == "Anu"
    assert data["maxCallDurationSecs"] == 60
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
