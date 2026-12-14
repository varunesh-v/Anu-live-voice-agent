"use client";

import { KeyboardEvent, useMemo, useSyncExternalStore } from "react";

import {
  MAX_ALPHA_CHARS,
  MAX_NUMBER_CHARS,
  PAST_DATE_BASE,
  ScenarioFieldMeta,
  TIME_SLOT_OPTIONS,
  UPCOMING_DATE_BASE,
  VCOMPANY_SCENARIOS,
  buildDateOptions,
  getScenarioConfig,
  sanitizeFieldInput,
} from "@/lib/scenarios";
import { ScenarioId } from "@/lib/types";

interface ScenarioSelectorProps {
  selectedScenario: ScenarioId;
  onSelectScenario: (scenario: ScenarioId) => void;
  contextValues: Record<string, string>;
  onContextChange: (key: string, value: string) => void;
  disabled: boolean;
}

const CONTROL_KEYS = new Set([
  "Backspace",
  "Delete",
  "Tab",
  "Enter",
  "Escape",
  "ArrowLeft",
  "ArrowRight",
  "ArrowUp",
  "ArrowDown",
  "Home",
  "End",
]);

const subscribeNoop = () => () => {};
const getClientSnapshot = () => true;
const getServerSnapshot = () => false;

function handleMaskedKeyDown(
  event: KeyboardEvent<HTMLInputElement>,
  kind: "letters" | "numbers"
): void {
  if (event.ctrlKey || event.metaKey || event.altKey || CONTROL_KEYS.has(event.key)) {
    return;
  }
  if (event.key.length !== 1) {
    return;
  }
  const allowed =
    kind === "letters" ? /^[A-Za-z ]$/.test(event.key) : /^[0-9]$/.test(event.key);
  if (!allowed) {
    event.preventDefault();
  }
}

function getSelectOptions(
  field: ScenarioFieldMeta,
  upcomingDates: readonly string[],
  pastDates: readonly string[],
  currentValue: string
): readonly string[] {
  const base =
    field.kind === "time_select"
      ? TIME_SLOT_OPTIONS
      : field.dateMode === "past"
        ? pastDates
        : upcomingDates;

  if (!currentValue || base.includes(currentValue)) {
    return base;
  }
  return [currentValue, ...base];
}

export function ScenarioSelector({
  selectedScenario,
  onSelectScenario,
  contextValues,
  onContextChange,
  disabled,
}: ScenarioSelectorProps) {
  const activeConfig = getScenarioConfig(selectedScenario);
  const isClient = useSyncExternalStore(
    subscribeNoop,
    getClientSnapshot,
    getServerSnapshot
  );

  const upcomingDates = useMemo(
    () => (isClient ? buildDateOptions("upcoming") : UPCOMING_DATE_BASE),
    [isClient]
  );
  const pastDates = useMemo(
    () => (isClient ? buildDateOptions("past") : PAST_DATE_BASE),
    [isClient]
  );

  return (
    <aside className="glass-panel" data-dimmed={disabled}>
      <div className="panel-inner">
        <div>
          <h2 className="section-heading">Call Workflows</h2>
          <p className="section-caption">
            Choose a conversation and adjust details before calling Anu.
          </p>
        </div>

        <div className="scenario-list" role="radiogroup" aria-label="V Company workflows">
          {VCOMPANY_SCENARIOS.map((item) => {
            const isActive = item.id === selectedScenario;
            return (
              <button
                key={item.id}
                type="button"
                role="radio"
                aria-checked={isActive}
                data-active={isActive}
                disabled={disabled}
                className="scenario-card"
                onClick={() => onSelectScenario(item.id)}
              >
                <div className="scenario-top">
                  <span className="scenario-name">{item.title}</span>
                  <span className="scenario-badge">{item.badge}</span>
                </div>
                <span className="scenario-desc">{item.description}</span>
              </button>
            );
          })}
        </div>

        <div className="context-section">
          <div>
            <h3 className="section-heading">Call Details ({activeConfig.shortLabel})</h3>
            <p className="section-caption">Shared with Anu during the call.</p>
          </div>

          <div key={selectedScenario} className="context-grid">
            {activeConfig.fields.map((field) => {
              const isWide = Boolean(field.wide);
              const inputId = `ctx-${selectedScenario}-${field.key}`;
              const currentValue = contextValues[field.key] ?? "";
              const isSelect = field.kind === "date_select" || field.kind === "time_select";
              const maxLen =
                field.maxLength ??
                (field.kind === "numbers" ? MAX_NUMBER_CHARS : MAX_ALPHA_CHARS);
              const atLimit = !isSelect && currentValue.length >= maxLen;

              return (
                <div
                  key={field.key}
                  className={isWide ? "field-group field-group-wide" : "field-group"}
                >
                  <div className="field-label-row">
                    <label className="field-label" htmlFor={inputId}>
                      {field.label}
                    </label>
                    {!isSelect && atLimit && (
                      <span className="char-counter tabular" data-limit={atLimit}>
                        {currentValue.length}/{maxLen}
                      </span>
                    )}
                  </div>

                  {isSelect ? (
                    <select
                      id={inputId}
                      className="glass-select"
                      value={currentValue}
                      disabled={disabled}
                      onChange={(e) => onContextChange(field.key, e.target.value)}
                    >
                      {getSelectOptions(
                        field,
                        upcomingDates,
                        pastDates,
                        currentValue
                      ).map((option) => (
                        <option key={option} value={option}>
                          {option}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      id={inputId}
                      type="text"
                      inputMode={field.kind === "numbers" ? "numeric" : "text"}
                      pattern={field.kind === "numbers" ? "[0-9]*" : "[A-Za-z ]*"}
                      maxLength={maxLen}
                      className="glass-input"
                      value={currentValue}
                      placeholder={field.placeholder}
                      disabled={disabled}
                      onKeyDown={(e) =>
                        handleMaskedKeyDown(
                          e,
                          field.kind === "numbers" ? "numbers" : "letters"
                        )
                      }
                      onChange={(e) =>
                        onContextChange(field.key, sanitizeFieldInput(field, e.target.value))
                      }
                    />
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </aside>
  );
}
