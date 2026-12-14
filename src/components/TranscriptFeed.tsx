"use client";

import { useEffect, useRef } from "react";
import { TranscriptEntry } from "@/lib/types";

interface TranscriptFeedProps {
  entries: TranscriptEntry[];
}

export function TranscriptFeed({ entries }: TranscriptFeedProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [entries]);

  return (
    <div className="transcript-box">
      <div className="transcript-head">
        <h3 className="section-heading">Conversation</h3>
      </div>

      <div className="transcript-scroll" ref={scrollRef} aria-live="polite">
        {entries.length === 0 ? (
          <p className="transcript-empty">
            Press Call Anu to start. Anu will greet you right away.
          </p>
        ) : (
          entries.map((entry) => {
            if (entry.speaker === "system") {
              return (
                <div key={entry.id} className="bubble-row bubble-system">
                  {entry.text}
                </div>
              );
            }

            const isAnu = entry.speaker === "anu";
            return (
              <div
                key={entry.id}
                className={`bubble-row ${isAnu ? "bubble-anu" : "bubble-user"}`}
              >
                <span className="bubble-meta">{isAnu ? "Anu" : "You"}</span>
                <span>{entry.text}</span>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
