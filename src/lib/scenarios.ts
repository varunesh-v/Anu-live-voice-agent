import { ScenarioId } from "./types";

export const MAX_CUSTOM_PROMPT_CHARS = 1200;
export const MAX_ALPHA_CHARS = 10;
export const MAX_NUMBER_CHARS = 6;

export type FieldKind = "letters" | "numbers" | "date_select" | "time_select";
export type DateMode = "upcoming" | "past";

export interface ScenarioFieldMeta {
  key: string;
  label: string;
  kind: FieldKind;
  placeholder?: string;
  maxLength?: number;
  dateMode?: DateMode;
  wide?: boolean;
}

export interface ScenarioConfig {
  id: ScenarioId;
  title: string;
  shortLabel: string;
  description: string;
  badge: string;
  defaultContext: Record<string, string>;
  fields: ScenarioFieldMeta[];
  defaultPromptPreview: string;
}

export const UPCOMING_DATE_BASE: readonly string[] = ["Today", "Tomorrow"];
export const PAST_DATE_BASE: readonly string[] = ["Today", "Yesterday"];

export const TIME_SLOT_OPTIONS: readonly string[] = [
  "09:00 AM",
  "10:00 AM",
  "11:00 AM",
  "11:30 AM",
  "12:00 PM",
  "01:00 PM",
  "02:00 PM",
  "03:00 PM",
  "04:00 PM",
  "05:00 PM",
  "06:00 PM",
];

/** Build human-friendly relative + calendar date options for client-side selects. */
export function buildDateOptions(mode: DateMode): string[] {
  const base = mode === "upcoming" ? [...UPCOMING_DATE_BASE] : [...PAST_DATE_BASE];
  const formatter = new Intl.DateTimeFormat("en-IN", {
    weekday: "short",
    day: "numeric",
    month: "short",
  });
  const now = new Date();
  for (let offset = 2; offset <= 6; offset += 1) {
    const dt = new Date(now);
    dt.setDate(now.getDate() + (mode === "upcoming" ? offset : -offset));
    base.push(formatter.format(dt));
  }
  return base;
}

/** Enforce strict per-field character rules (letters only, numbers only, or select). */
export function sanitizeFieldInput(field: ScenarioFieldMeta, raw: string): string {
  if (field.kind === "letters") {
    return raw.replace(/[^A-Za-z ]/g, "").slice(0, field.maxLength ?? MAX_ALPHA_CHARS);
  }
  if (field.kind === "numbers") {
    return raw.replace(/[^0-9]/g, "").slice(0, field.maxLength ?? MAX_NUMBER_CHARS);
  }
  return raw;
}

export const VCOMPANY_SCENARIOS: ScenarioConfig[] = [
  {
    id: "cod_verify",
    title: "COD Order Verification",
    shortLabel: "COD Verify",
    description:
      "Confirm Cash-on-Delivery items, payable amount, and delivery slot before dispatch.",
    badge: "Order Desk",
    defaultContext: {
      customer_name: "Rohan",
      cod_amount: "3499",
      item_name: "Purifier",
      delivery_date: "Tomorrow",
      delivery_time: "11:00 AM",
    },
    fields: [
      {
        key: "customer_name",
        label: "Customer Name",
        kind: "letters",
        placeholder: "Rohan",
        maxLength: MAX_ALPHA_CHARS,
      },
      {
        key: "cod_amount",
        label: "COD Amount",
        kind: "numbers",
        placeholder: "3499",
        maxLength: MAX_NUMBER_CHARS,
      },
      {
        key: "item_name",
        label: "Item",
        kind: "letters",
        placeholder: "Purifier",
        maxLength: MAX_ALPHA_CHARS,
        wide: true,
      },
      {
        key: "delivery_date",
        label: "Delivery Date",
        kind: "date_select",
        dateMode: "upcoming",
      },
      {
        key: "delivery_time",
        label: "Delivery Time",
        kind: "time_select",
      },
    ],
    defaultPromptPreview:
      "Anu introduces herself as V Company's AI demo assistant, asks if she is speaking with the customer first (ending politely via end_call if not), and verifies COD details only after confirmation.",
  },
  {
    id: "appointment_reminder",
    title: "Appointment Reminder",
    shortLabel: "Reminder",
    description:
      "Remind customers of an upcoming V Company visit or demo and confirm or reschedule the slot.",
    badge: "Scheduling",
    defaultContext: {
      customer_name: "Priya Nair",
      appointment_type: "AC Service",
      appointment_date: "Tomorrow",
      appointment_time: "11:30 AM",
    },
    fields: [
      {
        key: "customer_name",
        label: "Customer Name",
        kind: "letters",
        placeholder: "Priya Nair",
        maxLength: MAX_ALPHA_CHARS,
      },
      {
        key: "appointment_type",
        label: "Service Type",
        kind: "letters",
        placeholder: "AC Service",
        maxLength: MAX_ALPHA_CHARS,
      },
      {
        key: "appointment_date",
        label: "Appointment Date",
        kind: "date_select",
        dateMode: "upcoming",
      },
      {
        key: "appointment_time",
        label: "Appointment Time",
        kind: "time_select",
      },
    ],
    defaultPromptPreview:
      "Anu introduces herself as V Company's AI demo assistant, confirms the customer's name first (ending politely via end_call if wrong person), then confirms the appointment slot within 60s.",
  },
  {
    id: "post_service_feedback",
    title: "Post-Service Feedback",
    shortLabel: "Feedback",
    description:
      "Follow up after a completed V Company visit or delivery to collect a 1–5 rating and quick feedback.",
    badge: "Care Desk",
    defaultContext: {
      customer_name: "Amit Verma",
      service_name: "AC Install",
      service_date: "Yesterday",
      service_time: "03:00 PM",
    },
    fields: [
      {
        key: "customer_name",
        label: "Customer Name",
        kind: "letters",
        placeholder: "Amit Verma",
        maxLength: MAX_ALPHA_CHARS,
      },
      {
        key: "service_name",
        label: "Service",
        kind: "letters",
        placeholder: "AC Install",
        maxLength: MAX_ALPHA_CHARS,
      },
      {
        key: "service_date",
        label: "Service Date",
        kind: "date_select",
        dateMode: "past",
      },
      {
        key: "service_time",
        label: "Service Time",
        kind: "time_select",
      },
    ],
    defaultPromptPreview:
      "Anu introduces herself as V Company's AI demo assistant, confirms the customer's name first (ending politely via end_call if wrong person), then collects a 1-to-5 rating within 60s.",
  },
];

export function getScenarioConfig(id: ScenarioId): ScenarioConfig {
  return VCOMPANY_SCENARIOS.find((item) => item.id === id) ?? VCOMPANY_SCENARIOS[0];
}
