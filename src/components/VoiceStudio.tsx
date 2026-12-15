"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { PipecatClient } from "@pipecat-ai/client-js";
import { ProtobufFrameSerializer, WebSocketTransport } from "@pipecat-ai/websocket-transport";
import { ArrowUpRight, Mail, Mic, MicOff, Phone, PhoneOff } from "lucide-react";
import { ScenarioSelector } from "@/components/ScenarioSelector";
import { TranscriptFeed } from "@/components/TranscriptFeed";
import { ActiveSpeaker, VoiceOrb } from "@/components/VoiceOrb";
import { VCOMPANY_SCENARIOS, getScenarioConfig } from "@/lib/scenarios";
import {
  AgentSettings,
  CallPhase,
  CallQuota,
  HealthResponse,
  ScenarioId,
  TranscriptEntry,
} from "@/lib/types";

function toBase64Url(value: string): string {
  const bytes = new TextEncoder().encode(value);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function formatClock(totalSeconds: number): string {
  const clamped = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function resolveApiUrl(path: string): string {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const wsEnv = process.env.NEXT_PUBLIC_WS_URL?.trim();
  if (wsEnv) {
    try {
      const parsed = new URL(wsEnv);
      const httpProtocol = parsed.protocol === "wss:" ? "https:" : "http:";
      return `${httpProtocol}//${parsed.host}${normalizedPath}`;
    } catch {
      return normalizedPath;
    }
  }
  return normalizedPath;
}

function resolveWsEndpoint(params: URLSearchParams): string {
  const wsEnv = process.env.NEXT_PUBLIC_WS_URL?.trim();
  if (wsEnv) {
    const separator = wsEnv.includes("?") ? "&" : "?";
    return `${wsEnv}${separator}${params.toString()}`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws?${params.toString()}`;
}

function buildInitialContexts(): Record<ScenarioId, Record<string, string>> {
  const map = {} as Record<ScenarioId, Record<string, string>>;
  for (const s of VCOMPANY_SCENARIOS) {
    map[s.id] = { ...s.defaultContext };
  }
  return map;
}

/** Normalize Pipecat WebSocket error payloads and detect clean Code 1000 closes. */
function parseTransportError(err: unknown): { message: string; isNormalClose: boolean } {
  let rawMessage = "Connection error during V Company call.";
  if (typeof err === "string") {
    rawMessage = err;
  } else if (err && typeof err === "object") {
    const obj = err as { message?: unknown; data?: unknown };
    const dataObj =
      obj.data && typeof obj.data === "object"
        ? (obj.data as { message?: unknown; error?: unknown })
        : null;
    if (typeof dataObj?.message === "string" && dataObj.message.trim()) {
      rawMessage = dataObj.message.trim();
    } else if (typeof dataObj?.error === "string" && dataObj.error.trim()) {
      rawMessage = dataObj.error.trim();
    } else if (typeof obj.message === "string" && obj.message.trim()) {
      rawMessage = obj.message.trim();
    } else if (obj.data !== undefined) {
      rawMessage = JSON.stringify(obj.data);
    }
  }
  return {
    message: rawMessage,
    isNormalClose: /\bcode:\s*1000\b/i.test(rawMessage),
  };
}

export function VoiceStudio() {
  const [selectedScenario, setSelectedScenario] = useState<ScenarioId>("cod_verify");
  const [contextsByScenario, setContextsByScenario] =
    useState<Record<ScenarioId, Record<string, string>>>(buildInitialContexts);
  const [settings, setSettings] = useState<AgentSettings>({
    llmModel: "openai/gpt-oss-120b",
    reasoningEffort: "low",
    noiseFilter: true,
    maxDurationSecs: 60,
    customPrompts: {},
  });

  const [phase, setPhase] = useState<CallPhase>("idle");
  const [activeSpeaker, setActiveSpeaker] = useState<ActiveSpeaker>("idle");
  const [isMuted, setIsMuted] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [remainingSecs, setRemainingSecs] = useState(60);
  const [quota, setQuota] = useState<CallQuota | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [transcripts, setTranscripts] = useState<TranscriptEntry[]>([]);
  const [errorText, setErrorText] = useState<string | null>(null);

  const clientRef = useRef<PipecatClient | null>(null);
  const countdownRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const restoreGetUserMediaRef = useRef<(() => void) | null>(null);
  const phaseRef = useRef<CallPhase>("idle");
  const activeSpeakerRef = useRef<ActiveSpeaker>("idle");
  const isMutedRef = useRef<boolean>(false);
  const isStartingRef = useRef<boolean>(false);

  useEffect(() => {
    phaseRef.current = phase;
  }, [phase]);

  useEffect(() => {
    let cancelled = false;
    fetch(resolveApiUrl("/api/health"), { credentials: "include" })
      .then((res) => res.json())
      .then((data: HealthResponse) => {
        if (cancelled) return;
        if (typeof data.maxCallDurationSecs === "number") {
          setSettings((prev) => ({ ...prev, maxDurationSecs: data.maxCallDurationSecs }));
          setRemainingSecs(data.maxCallDurationSecs);
        }
        if (data.quota) {
          setQuota(data.quota);
        }
      })
      .catch(() => {
        // Keep silent until user initiates a call.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const stopCountdown = useCallback(() => {
    if (countdownRef.current) {
      clearInterval(countdownRef.current);
      countdownRef.current = null;
    }
  }, []);

  const restoreAudioConstraintsPatch = useCallback(() => {
    if (restoreGetUserMediaRef.current) {
      restoreGetUserMediaRef.current();
      restoreGetUserMediaRef.current = null;
    }
  }, []);

  // Enforce browser WebRTC noise suppression, AEC, and AGC strictly on user mic capture.
  const applyWebRtcMicPatch = useCallback(() => {
    if (restoreGetUserMediaRef.current) return;
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) return;

    const mediaDevices = navigator.mediaDevices;
    const originalGetUserMedia = mediaDevices.getUserMedia.bind(mediaDevices);

    mediaDevices.getUserMedia = (constraints?: MediaStreamConstraints) => {
      if (!constraints || !constraints.audio) {
        return originalGetUserMedia(constraints);
      }
      const existingAudio =
        typeof constraints.audio === "object" ? constraints.audio : {};
      const patched: MediaStreamConstraints = {
        ...constraints,
        audio: {
          ...existingAudio,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      };
      return originalGetUserMedia(patched);
    };

    restoreGetUserMediaRef.current = () => {
      mediaDevices.getUserMedia = originalGetUserMedia;
    };
  }, []);

  const startCountdown = useCallback(
    (limitSecs: number) => {
      stopCountdown();
      setRemainingSecs(limitSecs);
      const startedAt = Date.now();
      countdownRef.current = setInterval(() => {
        const elapsed = Math.floor((Date.now() - startedAt) / 1000);
        const left = Math.max(0, limitSecs - elapsed);
        setRemainingSecs(left);
        if (left <= 5 && left > 0 && phaseRef.current !== "wrapping_up") {
          setPhase("wrapping_up");
        }
        if (left === 0) {
          stopCountdown();
        }
      }, 500);
    },
    [stopCountdown]
  );

  const appendSystemNote = useCallback((text: string) => {
    setTranscripts((prev) => [
      ...prev,
      {
        id: `sys-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        speaker: "system",
        text,
        final: true,
        timestamp: new Date().toISOString(),
      },
    ]);
  }, []);

  const upsertUserEntry = useCallback((text: string, isFinal: boolean) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setTranscripts((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.speaker === "user" && !last.final) {
        return [
          ...prev.slice(0, -1),
          { ...last, text: trimmed, final: isFinal },
        ];
      }
      return [
        ...prev,
        {
          id: `usr-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          speaker: "user",
          text: trimmed,
          final: isFinal,
          timestamp: new Date().toISOString(),
        },
      ];
    });
  }, []);

  const upsertAnuEntry = useCallback((text: string, segmentId?: number) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setTranscripts((prev) => {
      if (typeof segmentId === "number") {
        const idx = prev.findIndex(
          (item) => item.speaker === "anu" && item.segmentId === segmentId
        );
        if (idx !== -1) {
          const updated = [...prev];
          updated[idx] = { ...updated[idx], text: trimmed, final: true };
          return updated;
        }
      }
      const last = prev[prev.length - 1];
      if (last && last.speaker === "anu" && last.text === trimmed) {
        return prev;
      }
      return [
        ...prev,
        {
          id: `anu-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          speaker: "anu",
          text: trimmed,
          final: true,
          segmentId,
          timestamp: new Date().toISOString(),
        },
      ];
    });
  }, []);

  const cleanupCall = useCallback(async () => {
    stopCountdown();
    restoreAudioConstraintsPatch();
    setAudioLevel(0);
    isMutedRef.current = false;
    setIsMuted(false);
    activeSpeakerRef.current = "idle";
    setActiveSpeaker("idle");
    const active = clientRef.current;
    clientRef.current = null;
    if (active) {
      try {
        await active.disconnect();
      } catch {
        // Ignore teardown errors when socket already closed.
      }
    }
  }, [restoreAudioConstraintsPatch, stopCountdown]);

  useEffect(() => {
    return () => {
      void cleanupCall();
    };
  }, [cleanupCall]);

  const isCallActive =
    phase === "connecting" ||
    phase === "listening" ||
    phase === "thinking" ||
    phase === "speaking" ||
    phase === "wrapping_up";

  const isLimitReached = quota !== null && quota.remaining <= 0;

  const handleStartCall = async () => {
    if (isCallActive || isStartingRef.current) return;
    if (isLimitReached) {
      setErrorText("Daily limit reached (3 calls/day without sign-in). Resets after midnight IST.");
      return;
    }

    isStartingRef.current = true;
    setIsStarting(true);
    setErrorText(null);
    setTranscripts([]);
    isMutedRef.current = false;
    setIsMuted(false);
    activeSpeakerRef.current = "idle";
    setActiveSpeaker("idle");
    phaseRef.current = "connecting";
    setPhase("connecting");
    setRemainingSecs(settings.maxDurationSecs);

    try {
      applyWebRtcMicPatch();

      const transport = new WebSocketTransport({
        serializer: new ProtobufFrameSerializer(),
        recorderSampleRate: 16000,
        playerSampleRate: 24000,
      });

      const client = new PipecatClient({
        transport,
        enableMic: true,
        enableCam: false,
        disconnectOnBotDisconnect: true,
        callbacks: {
          onBotReady: () => {
            phaseRef.current = "listening";
            setPhase("listening");
            activeSpeakerRef.current = "idle";
            setActiveSpeaker("idle");
            startCountdown(settings.maxDurationSecs);
          },
          onVadUserStartedSpeaking: () => {
            if (isMutedRef.current) return;
            activeSpeakerRef.current = "user";
            setActiveSpeaker("user");
            if (phaseRef.current !== "wrapping_up") {
              phaseRef.current = "listening";
              setPhase("listening");
            }
          },
          onUserStartedSpeaking: () => {
            if (isMutedRef.current) return;
            activeSpeakerRef.current = "user";
            setActiveSpeaker("user");
            if (phaseRef.current !== "wrapping_up") {
              phaseRef.current = "listening";
              setPhase("listening");
            }
          },
          onVadUserStoppedSpeaking: () => {
            if (activeSpeakerRef.current === "user") {
              activeSpeakerRef.current = "idle";
              setActiveSpeaker("idle");
              setAudioLevel(0);
            }
          },
          onUserStoppedSpeaking: () => {
            if (activeSpeakerRef.current === "user") {
              activeSpeakerRef.current = "idle";
              setActiveSpeaker("idle");
              setAudioLevel(0);
            }
          },
          onBotInterrupted: () => {
            if (activeSpeakerRef.current === "anu") {
              activeSpeakerRef.current = "idle";
              setActiveSpeaker("idle");
              setAudioLevel(0);
            }
            if (phaseRef.current !== "wrapping_up") {
              phaseRef.current = "listening";
              setPhase("listening");
            }
          },
          onBotLlmStarted: () => {
            if (activeSpeakerRef.current !== "user") {
              activeSpeakerRef.current = "idle";
              setActiveSpeaker("idle");
              setAudioLevel(0);
            }
            if (phaseRef.current !== "wrapping_up") {
              phaseRef.current = "thinking";
              setPhase("thinking");
            }
          },
          onBotStartedSpeaking: () => {
            activeSpeakerRef.current = "anu";
            setActiveSpeaker("anu");
            if (phaseRef.current !== "wrapping_up") {
              phaseRef.current = "speaking";
              setPhase("speaking");
            }
          },
          onBotStoppedSpeaking: () => {
            if (activeSpeakerRef.current === "anu") {
              activeSpeakerRef.current = "idle";
              setActiveSpeaker("idle");
              setAudioLevel(0);
            }
            if (phaseRef.current !== "wrapping_up" && phaseRef.current !== "ended") {
              phaseRef.current = "listening";
              setPhase("listening");
            }
          },
          onClientUserAudioLevel: (level: number) => {
            if (isMutedRef.current) return;
            // Drive level only when server VAD confirmed user speech so speaker bleed
            // while Anu talks cannot flip the orb to user-gold.
            if (activeSpeakerRef.current === "user") {
              setAudioLevel(level);
            }
          },
          onClientBotAudioLevel: (level: number) => {
            if (activeSpeakerRef.current === "anu") {
              setAudioLevel(level);
            }
          },
          onUserInput: (data) => {
            upsertUserEntry(data.text, data.final);
          },
          onBotOutput: (data) => {
            if (data.will_be_spoken !== false) {
              upsertAnuEntry(data.text, data.segment_id);
            }
          },
          onServerMessage: (msg: unknown) => {
            if (!msg || typeof msg !== "object") return;
            const payload = msg as {
              type?: string;
              remaining_seconds?: number;
              reason?: string;
              closing_line?: string;
            };
            if (payload.type === "call_warning") {
              setPhase("wrapping_up");
              appendSystemNote(
                `${payload.remaining_seconds ?? 15}s remaining — Anu is wrapping up this call.`
              );
            } else if (payload.type === "call_ended") {
              if (payload.closing_line) {
                upsertAnuEntry(payload.closing_line);
              }
              const reasonLabel =
                payload.reason === "time_limit"
                  ? "Call completed within the 1-minute session."
                  : `Anu ended the call (${payload.reason ?? "completed"}).`;
              appendSystemNote(reasonLabel);
              phaseRef.current = "ended";
              setPhase("ended");
              void cleanupCall();
            }
          },
          onDisconnected: () => {
            stopCountdown();
            restoreAudioConstraintsPatch();
            setAudioLevel(0);
            isMutedRef.current = false;
            setIsMuted(false);
            activeSpeakerRef.current = "idle";
            setActiveSpeaker("idle");
            clientRef.current = null;
            phaseRef.current = phaseRef.current === "error" ? "error" : "ended";
            setPhase((prev) => (prev === "error" ? "error" : "ended"));
          },
          onError: (err) => {
            const { message, isNormalClose } = parseTransportError(err);
            if (isNormalClose) {
              if (phaseRef.current !== "ended") {
                phaseRef.current = "ended";
                appendSystemNote("Call ended cleanly.");
                setPhase("ended");
              }
              void cleanupCall();
              return;
            }
            phaseRef.current = "error";
            setErrorText(message);
            setPhase("error");
          },
        },
      });

      clientRef.current = client;
      await client.initDevices();

      const ticketRes = await fetch(resolveApiUrl("/api/call-ticket"), {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
      });
      const ticketData = (await ticketRes.json().catch(() => null)) as {
        ticket?: string;
        detail?: string;
        quota?: CallQuota;
      } | null;
      if (ticketData?.quota) {
        setQuota(ticketData.quota);
      }
      if (!ticketRes.ok || !ticketData?.ticket) {
        const msg =
          ticketData?.detail ||
          (ticketRes.status === 429
            ? "Daily limit reached (3 calls/day without sign-in)."
            : "Could not authorize call session.");
        phaseRef.current = "error";
        setErrorText(msg);
        setPhase("error");
        await cleanupCall();
        return;
      }

      const scenarioContext = contextsByScenario[selectedScenario] ?? {};
      const customPrompt = settings.customPrompts[selectedScenario]?.trim();
      const params = new URLSearchParams({
        scenario: selectedScenario,
        llm_model: settings.llmModel,
        reasoning_effort: settings.reasoningEffort,
        noise_filter: String(settings.noiseFilter),
        max_duration_secs: String(settings.maxDurationSecs),
        context_b64: toBase64Url(JSON.stringify(scenarioContext)),
        ticket: ticketData.ticket,
      });
      if (customPrompt) {
        params.set("custom_prompt_b64", toBase64Url(customPrompt));
      }

      const wsUrl = resolveWsEndpoint(params);
      await client.connect({ wsUrl });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Could not start call with Anu.";
      setErrorText(msg);
      setPhase("error");
      await cleanupCall();
    } finally {
      isStartingRef.current = false;
      setIsStarting(false);
    }
  };

  const handleEndCall = async () => {
    phaseRef.current = "ended";
    activeSpeakerRef.current = "idle";
    setActiveSpeaker("idle");
    appendSystemNote("Call ended.");
    setPhase("ended");
    await cleanupCall();
  };

  const handleToggleMute = () => {
    if (!clientRef.current || !isCallActive) return;
    const nextMuted = !isMuted;
    clientRef.current.enableMic(!nextMuted);
    isMutedRef.current = nextMuted;
    setIsMuted(nextMuted);
    if (nextMuted && activeSpeakerRef.current === "user") {
      activeSpeakerRef.current = "idle";
      setActiveSpeaker("idle");
    }
  };

  const activeScenario = getScenarioConfig(selectedScenario);

  return (
    <div className="sanctuary-shell">
      <header className="sanctuary-header">
        <div className="brand-lockup">
          <h1 className="brand-title">Anu — Live Voice Agent</h1>
        </div>
      </header>

      <main className="studio-grid">
        <ScenarioSelector
          selectedScenario={selectedScenario}
          onSelectScenario={setSelectedScenario}
          contextValues={contextsByScenario[selectedScenario]}
          onContextChange={(key, value) =>
            setContextsByScenario((prev) => ({
              ...prev,
              [selectedScenario]: {
                ...prev[selectedScenario],
                [key]: value,
              },
            }))
          }
          disabled={isCallActive}
        />

        <section className="glass-panel stage-panel" aria-label="Live call controls and transcript">
          <div className="stage-topbar">
            <div>
              <h2 className="section-heading">{activeScenario.title}</h2>
              <p className="section-caption">
                Anu greets you first when the call connects
              </p>
            </div>
            <div className="stage-badges">
              {quota && (
                <div
                  className="timer-pill tabular"
                  data-warning={quota.remaining <= 0}
                  title="Free demo calls remaining today without sign-in"
                >
                  {quota.remaining}/{quota.limit} left today
                </div>
              )}
              <div
                className="timer-pill tabular"
                data-warning={remainingSecs <= 5 && isCallActive}
              >
                {formatClock(remainingSecs)}
              </div>
            </div>
          </div>

          <VoiceOrb phase={phase} activeSpeaker={activeSpeaker} audioLevel={audioLevel} />

          {errorText && (
            <div className="error-banner" role="alert">
              {errorText}
            </div>
          )}

          <div className="call-controls">
            {!isCallActive ? (
              <button
                type="button"
                className="btn-call-primary"
                onClick={handleStartCall}
                disabled={isStarting || isLimitReached}
              >
                <Phone size={16} aria-hidden="true" />
                {isLimitReached ? "Daily Limit Reached" : "Call Anu"}
              </button>
            ) : (
              <>
                <button
                  type="button"
                  className="btn-mute"
                  data-muted={isMuted}
                  onClick={handleToggleMute}
                >
                  {isMuted ? (
                    <>
                      <MicOff size={15} aria-hidden="true" />
                      Unmute
                    </>
                  ) : (
                    <>
                      <Mic size={15} aria-hidden="true" />
                      Mute Mic
                    </>
                  )}
                </button>

                <button
                  type="button"
                  className="btn-call-end"
                  onClick={handleEndCall}
                >
                  <PhoneOff size={16} aria-hidden="true" />
                  End Call
                </button>
              </>
            )}
          </div>

          <TranscriptFeed entries={transcripts} />
        </section>
      </main>

      <section className="glass-panel showcase-details" aria-label="About Anu and Creator">
        <div className="showcase-details-inner">
          <div className="showcase-main">
            <h2 className="section-heading">About Anu</h2>
            <p className="showcase-copy">
              Anu is a real-time AI voice assistant built with FastAPI and Pipecat WebSocket
              pipeline. Using STT and TTS, Groq (openai/gpt-oss-120b), SmartTurn v3 turn detection,
              and user-only RNNoise cancellation, she handles COD order verification, appointment
              reminders, and post-service feedback calls. To feel genuinely human and
              production-safe, she features natural vocal-tract breathing, subtle mid-speech coughs,
              everyday fillers and gentle drags, strict two-step identity guardrails, and end_call
              tool handling within a 60-second session cap.
            </p>
            <p className="showcase-stack">
              <span className="showcase-stack-label">Why I Built This:</span>{" "}
              Anu is a short live demo I built to showcase my work — I design and ship end-to-end
              systems for long AI calls with low latency, natural turn-taking, and a genuinely
              human feel. If you like my work, feel free to contact me anytime.
            </p>
          </div>

          <div className="creator-card" aria-label="Creator details">
            <h3 className="section-heading">Made by Varunesh V</h3>
            <div className="creator-links">
              <a
                href="mailto:varunesh.wrk@gmail.com"
                className="creator-link"
              >
                <Mail size={14} aria-hidden="true" />
                <span>varunesh.wrk@gmail.com</span>
              </a>
              <a
                href="https://www.linkedin.com/in/varunesh-v-450206323"
                target="_blank"
                rel="noopener noreferrer"
                className="creator-link"
              >
                <ArrowUpRight size={14} aria-hidden="true" />
                <span>linkedin.com/in/varunesh-v-450206323</span>
              </a>
              <a
                href="https://github.com/varunesh-v"
                target="_blank"
                rel="noopener noreferrer"
                className="creator-link"
              >
                <ArrowUpRight size={14} aria-hidden="true" />
                <span>https://github.com/varunesh-v</span>
              </a>
              <a
                href="https://huggingface.co/varuneshv"
                target="_blank"
                rel="noopener noreferrer"
                className="creator-link"
              >
                <ArrowUpRight size={14} aria-hidden="true" />
                <span>https://huggingface.co/varuneshv</span>
              </a>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
