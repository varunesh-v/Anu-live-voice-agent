export type ScenarioId = "cod_verify" | "appointment_reminder" | "post_service_feedback";

export type LlmModelId = "openai/gpt-oss-120b" | "openai/gpt-oss-20b";

export type ReasoningEffort = "low" | "medium" | "high";

export type CallPhase =
  | "idle"
  | "connecting"
  | "listening"
  | "thinking"
  | "speaking"
  | "wrapping_up"
  | "ended"
  | "error";

export interface TranscriptEntry {
  id: string;
  speaker: "user" | "anu" | "system";
  text: string;
  final: boolean;
  timestamp: string;
  segmentId?: number;
}

export interface AgentSettings {
  llmModel: LlmModelId;
  reasoningEffort: ReasoningEffort;
  noiseFilter: boolean;
  maxDurationSecs: number;
  customPrompts: Partial<Record<ScenarioId, string>>;
}

export interface CallQuota {
  limit: number;
  used: number;
  remaining: number;
  resetAt: string;
}

export interface HealthResponse {
  status: "ok" | "missing_keys";
  company: string;
  agent: string;
  keys: { sarvam: boolean; groq: boolean };
  maxCallDurationSecs: number;
  quota?: CallQuota;
}
