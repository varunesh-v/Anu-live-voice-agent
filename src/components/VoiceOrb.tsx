"use client";

import { useEffect, useRef } from "react";
import { CallPhase } from "@/lib/types";

export type ActiveSpeaker = "idle" | "anu" | "user";

interface VoiceOrbProps {
  phase: CallPhase;
  activeSpeaker: ActiveSpeaker;
  audioLevel: number;
}

const PHASE_COPY: Record<CallPhase, { label: string; sub: string }> = {
  idle: { label: "Ready", sub: "Tap for a gentle breeze, or press Call Anu" },
  connecting: { label: "Connecting", sub: "Preparing voice connection" },
  listening: { label: "Listening", sub: "Speak anytime — Anu is ready" },
  thinking: { label: "Thinking", sub: "Preparing response" },
  speaking: { label: "Anu Speaking", sub: "Speak anytime to interrupt" },
  wrapping_up: { label: "Wrapping Up", sub: "Call time limit approaching" },
  ended: { label: "Call Ended", sub: "Ready whenever you are" },
  error: { label: "Attention", sub: "See notice below" },
};

interface SphereFloret {
  ux: number;
  uy: number;
  uz: number;
  lengthJitter: number;
  phaseOffset: number;
  regrow: number;
}

interface FlyingPetal {
  x: number;
  y: number;
  vx: number;
  vy: number;
  angle: number;
  spin: number;
  scale: number;
  alpha: number;
  decay: number;
  wobblePhase: number;
  curveBias: number;
  goldMix: number;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function mixRgba(
  c1: readonly [number, number, number],
  c2: readonly [number, number, number],
  mix: number,
  alpha: number
): string {
  const r = Math.round(lerp(c1[0], c2[0], mix));
  const g = Math.round(lerp(c1[1], c2[1], mix));
  const b = Math.round(lerp(c1[2], c2[2], mix));
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
}

const WHITE_STALK: readonly [number, number, number] = [224, 228, 236];
const GOLD_STALK: readonly [number, number, number] = [226, 158, 64];

const WHITE_TIP: readonly [number, number, number] = [246, 247, 250];
const GOLD_TIP: readonly [number, number, number] = [252, 231, 178];

const WHITE_STEM_MID: readonly [number, number, number] = [208, 213, 222];
const GOLD_STEM_MID: readonly [number, number, number] = [217, 138, 43];

const WHITE_STEM_TOP: readonly [number, number, number] = [244, 245, 248];
const GOLD_STEM_TOP: readonly [number, number, number] = [245, 179, 73];

const WHITE_ACHENE: readonly [number, number, number] = [92, 90, 86];
const GOLD_ACHENE: readonly [number, number, number] = [148, 92, 24];

/** Distribute florets uniformly across a 3D sphere so petals fill the interior naturally. */
function createSphereFlorets(count: number): SphereFloret[] {
  const florets: SphereFloret[] = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i += 1) {
    const y = 1 - (i / Math.max(1, count - 1)) * 2;
    const radiusAtY = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    const ux = Math.cos(theta) * radiusAtY;
    const uz = Math.sin(theta) * radiusAtY;
    florets.push({
      ux,
      uy: y,
      uz,
      lengthJitter: 0.93 + ((i * 13) % 7) * 0.02,
      phaseOffset: (i * 0.73) % (Math.PI * 2),
      regrow: 1,
    });
  }
  return florets;
}

function drawSeedParachute(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  angle: number,
  stemLen: number,
  fanRadius: number,
  alpha: number,
  goldMix: number
) {
  if (alpha <= 0.015) return;

  const endX = x + Math.cos(angle) * stemLen;
  const endY = y + Math.sin(angle) * stemLen;

  ctx.strokeStyle = mixRgba(WHITE_STALK, GOLD_STALK, goldMix, alpha * 0.76);
  ctx.lineWidth = 0.82;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(endX, endY);
  ctx.stroke();

  ctx.fillStyle = mixRgba(WHITE_STEM_TOP, GOLD_STEM_TOP, goldMix, alpha * 0.9);
  ctx.beginPath();
  ctx.ellipse(x, y, 1.7, 0.82, angle, 0, Math.PI * 2);
  ctx.fill();

  const rayCount = 8;
  const spread = 1.2;
  ctx.strokeStyle = mixRgba(WHITE_TIP, GOLD_TIP, goldMix, alpha * 0.92);
  ctx.lineWidth = 0.6;
  ctx.beginPath();
  for (let r = 0; r < rayCount; r += 1) {
    const outAngle = angle + (r / (rayCount - 1) - 0.5) * spread;
    ctx.moveTo(endX, endY);
    ctx.lineTo(
      endX + Math.cos(outAngle) * fanRadius,
      endY + Math.sin(outAngle) * fanRadius
    );
  }
  ctx.stroke();
}

export function VoiceOrb({ phase, activeSpeaker, audioLevel }: VoiceOrbProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const phaseRef = useRef<CallPhase>(phase);
  const speakerRef = useRef<ActiveSpeaker>(activeSpeaker);
  const audioLevelRef = useRef<number>(audioLevel);
  const gustRef = useRef<{ active: boolean; x: number; y: number; burst: number }>({
    active: false,
    x: 0.5,
    y: 0.5,
    burst: 0,
  });
  const renderOnceRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    phaseRef.current = phase;
    renderOnceRef.current?.();
  }, [phase]);

  useEffect(() => {
    speakerRef.current = activeSpeaker;
    renderOnceRef.current?.();
  }, [activeSpeaker]);

  useEffect(() => {
    audioLevelRef.current = Math.min(1, Math.max(0, audioLevel));
  }, [audioLevel]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const mediaReduce =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let width = 640;
    let height = 290;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      width = Math.max(240, Math.floor(rect.width));
      height = Math.max(180, Math.floor(rect.height));
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(canvas);

    const florets = createSphereFlorets(106);
    const petals: FlyingPetal[] = [];

    const initialOffsets = [
      { dx: 0.04, dy: -0.06, a: -0.58, s: 0.9, op: 0.8, cb: 0.25 },
      { dx: 0.09, dy: -0.13, a: -0.78, s: 0.82, op: 0.66, cb: -0.18 },
      { dx: 0.13, dy: -0.04, a: -0.38, s: 0.78, op: 0.58, cb: 0.32 },
      { dx: 0.18, dy: -0.18, a: -0.66, s: 0.72, op: 0.42, cb: -0.22 },
    ];
    for (let i = 0; i < initialOffsets.length; i += 1) {
      const o = initialOffsets[i];
      petals.push({
        x: width * (0.46 + o.dx),
        y: height * (0.49 + o.dy),
        vx: 0.38 + i * 0.06,
        vy: -0.24 - (i % 3) * 0.07,
        angle: o.a,
        spin: (i % 2 === 0 ? 1 : -1) * 0.006,
        scale: o.s,
        alpha: o.op,
        decay: 0.0025,
        wobblePhase: i * 1.4,
        curveBias: o.cb,
        goldMix: 0,
      });
    }

    let rafId = 0;
    let smoothedEnergy = 0;
    let goldMix = speakerRef.current === "user" ? 1 : 0;
    let shimmerRing = 0;
    let spawnAccumulator = 0;
    let prevSpeaker: ActiveSpeaker = speakerRef.current;
    let lastNow = performance.now();
    const startTime = lastNow;

    const spawnPetal = (
      headX: number,
      headY: number,
      crownR: number,
      energy: number,
      petalGoldMix: number,
      fromClick = false
    ) => {
      if (petals.length > 36) {
        petals.shift();
      }
      const candidates = florets.filter((f) => f.regrow > 0.85 && f.uz > -0.2);
      const chosen =
        candidates.length > 0
          ? candidates[Math.floor(Math.random() * candidates.length)]
          : florets[Math.floor(Math.random() * florets.length)];

      chosen.regrow = 0.14;
      const launchAngle =
        -Math.PI * 0.28 + (Math.random() - 0.5) * Math.PI * 1.05;
      const startR = crownR * 0.82;
      const sx = headX + Math.cos(launchAngle) * startR;
      const sy = headY + Math.sin(launchAngle) * startR;

      const speedBoost = 0.68 + energy * 1.6 + (fromClick ? 0.8 : 0);
      petals.push({
        x: sx,
        y: sy,
        vx: (0.54 + Math.random() * 0.86) * speedBoost,
        vy: -(0.28 + Math.random() * 0.66) * speedBoost,
        angle: launchAngle,
        spin: (Math.random() - 0.5) * 0.02,
        scale: 0.74 + Math.random() * 0.24,
        alpha: 0.92,
        decay: 0.004 + Math.random() * 0.0028,
        wobblePhase: Math.random() * Math.PI * 2,
        curveBias: (Math.random() - 0.5) * 0.45,
        goldMix: petalGoldMix,
      });
    };

    const drawFrame = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
      lastNow = now;
      const t = (now - startTime) / 1000;

      const currentPhase = phaseRef.current;
      const currentSpeaker = speakerRef.current;
      const targetGold = currentSpeaker === "user" ? 1 : 0;
      const isAnuSpeaking = currentSpeaker === "anu";
      const isUserSpeaking = currentSpeaker === "user";
      const isSpeaking = isAnuSpeaking || isUserSpeaking;
      const rawLevel = audioLevelRef.current;

      if (currentSpeaker !== prevSpeaker) {
        if (currentSpeaker === "user" || currentSpeaker === "anu") {
          shimmerRing = 1;
          spawnAccumulator = 0.88;
        }
        prevSpeaker = currentSpeaker;
      }

      if (mediaReduce) {
        goldMix = targetGold;
      } else {
        const colorFactor = 1 - Math.exp(-dt * 8.2);
        goldMix += (targetGold - goldMix) * colorFactor;
        if (Math.abs(targetGold - goldMix) < 0.003) {
          goldMix = targetGold;
        }
      }

      if (shimmerRing > 0.005) {
        shimmerRing *= Math.exp(-dt * 4.2);
      } else {
        shimmerRing = 0;
      }

      let target = rawLevel;
      if (isAnuSpeaking) {
        target = Math.max(rawLevel * 1.35, 0.2 + 0.13 * Math.sin(t * 5.4));
      } else if (isUserSpeaking) {
        target = Math.max(rawLevel * 1.4, 0.18 + 0.11 * Math.sin(t * 6.0));
      } else if (currentPhase === "thinking" || currentPhase === "connecting") {
        target = 0.13 + 0.05 * Math.sin(t * 3.4);
      }

      const attack = target > smoothedEnergy ? 0.34 : 0.11;
      smoothedEnergy += (Math.min(1, target) - smoothedEnergy) * attack;

      const gust = gustRef.current;
      if (gust.burst > 0.01) {
        gust.burst *= 0.92;
      } else {
        gust.burst = 0;
      }

      ctx.clearRect(0, 0, width, height);

      const scaleUnit = Math.min(width, height);
      const headBaseX = width * 0.455;
      const headBaseY = height * 0.5;
      const crownR = Math.max(40, Math.min(68, scaleUnit * 0.235));

      const voiceSway = isSpeaking
        ? Math.sin(t * 4.2) * (3 + smoothedEnergy * 8.5)
        : Math.sin(t * 1.0) * 1.8;
      const gustSway = gust.burst * 11 + (gust.active ? (gust.x - 0.5) * 7 : 0);

      const headX = headBaseX + voiceSway + gustSway;
      const headY =
        headBaseY +
        Math.cos(t * 1.3) * 1.2 -
        (isSpeaking ? smoothedEnergy * 3.5 : 0);

      // Subtle blended nocturnal aura
      const haloGrad = ctx.createRadialGradient(
        headX,
        headY,
        crownR * 0.38,
        headX,
        headY,
        crownR * 1.5
      );
      const glowAlpha = (isSpeaking ? 0.085 + smoothedEnergy * 0.1 : 0.032) + shimmerRing * 0.08;
      haloGrad.addColorStop(
        0,
        mixRgba(WHITE_STEM_TOP, GOLD_STEM_MID, goldMix, glowAlpha * (1 + goldMix * 0.35))
      );
      haloGrad.addColorStop(1, "rgba(5, 5, 7, 0)");
      ctx.fillStyle = haloGrad;
      ctx.beginPath();
      ctx.arc(headX, headY, crownR * 1.5, 0, Math.PI * 2);
      ctx.fill();

      if (shimmerRing > 0.02) {
        const ringR = crownR * (0.35 + (1 - shimmerRing) * 1.15);
        ctx.strokeStyle = mixRgba(
          WHITE_TIP,
          GOLD_TIP,
          goldMix,
          shimmerRing * 0.34
        );
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(headX, headY, ringR, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Slender curved stem fading at bottom
      const stemRootX = headBaseX - 4;
      const stemRootY = height - 6;
      const ctrlX = (stemRootX + headX) * 0.5 - 4;
      const ctrlY = (stemRootY + headY) * 0.5;
      const stemGrad = ctx.createLinearGradient(stemRootX, stemRootY, headX, headY);
      stemGrad.addColorStop(0, mixRgba([160, 164, 174], [124, 68, 14], goldMix, 0));
      stemGrad.addColorStop(
        0.3,
        mixRgba([185, 190, 200], [182, 108, 28], goldMix, lerp(0.24, 0.55, goldMix))
      );
      stemGrad.addColorStop(
        0.72,
        mixRgba(WHITE_STEM_MID, GOLD_STEM_MID, goldMix, lerp(0.52, 0.86, goldMix))
      );
      stemGrad.addColorStop(
        1,
        mixRgba(WHITE_STEM_TOP, GOLD_STEM_TOP, goldMix, lerp(0.76, 0.96, goldMix))
      );

      ctx.strokeStyle = stemGrad;
      ctx.lineWidth = 3.2;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(stemRootX, stemRootY);
      ctx.quadraticCurveTo(ctrlX, ctrlY, headX, headY + 5);
      ctx.stroke();

      // 3D sphere rotation so interior petals shift subtly with voice & breeze
      const rotY = Math.sin(t * 0.55) * 0.14 + (gust.active ? (gust.x - 0.5) * 0.24 : 0);
      const rotX = Math.cos(t * 0.45) * 0.08 + (gust.active ? (gust.y - 0.5) * 0.16 : 0);
      const cosY = Math.cos(rotY);
      const sinY = Math.sin(rotY);
      const cosX = Math.cos(rotX);
      const sinX = Math.sin(rotX);

      const breathExpand = isSpeaking
        ? 1 + smoothedEnergy * 0.15
        : 1 + Math.sin(t * 1.5) * 0.016;

      const backStalks = new Path2D();
      const backFans = new Path2D();
      const frontStalks = new Path2D();
      const frontFans = new Path2D();
      const achenePath = new Path2D();

      const coreRadius = Math.max(4.5, crownR * 0.1);
      const acheneLen = Math.max(9.5, crownR * 0.22);

      for (let i = 0; i < florets.length; i += 1) {
        const f = florets[i];
        if (f.regrow < 1) {
          f.regrow = Math.min(1, f.regrow + 0.01);
        }

        // Rotate unit normal slightly in 3D
        const x1 = f.ux * cosY - f.uz * sinY;
        const z1 = f.ux * sinY + f.uz * cosY;
        const y2 = f.uy * cosX - z1 * sinX;
        const z2 = f.uy * sinX + z1 * cosX;

        const flutter =
          Math.sin(t * (isSpeaking ? 5.6 : 1.35) + f.phaseOffset) *
          (0.012 + smoothedEnergy * 0.045 + gust.burst * 0.035);
        const nx = x1 + flutter * (-y2);
        const ny = y2 + flutter * x1;

        const radial2D = Math.hypot(nx, ny);
        const len = crownR * f.lengthJitter * breathExpand * (0.45 + 0.55 * f.regrow);

        const startX = headX + nx * coreRadius;
        const startY = headY + ny * coreRadius;
        const acheneEndX = headX + nx * acheneLen;
        const acheneEndY = headY + ny * acheneLen;
        const tipX = headX + nx * len;
        const tipY = headY + ny * len;

        const isFront = z2 >= -0.08;
        const targetStalks = isFront ? frontStalks : backStalks;
        const targetFans = isFront ? frontFans : backFans;

        if (isFront && radial2D > 0.18) {
          achenePath.moveTo(startX, startY);
          achenePath.lineTo(acheneEndX, acheneEndY);
        }

        targetStalks.moveTo(isFront && radial2D > 0.18 ? acheneEndX : startX, isFront && radial2D > 0.18 ? acheneEndY : startY);
        targetStalks.lineTo(tipX, tipY);

        // 3D pappus umbrella: fans outward near rim, blooms radially in front-facing interior!
        const fanSize = Math.max(6.2, crownR * 0.155) * f.regrow * (0.85 + 0.15 * Math.max(0, z2));
        const baseAngle = Math.atan2(ny, nx);
        // As radial2D shrinks toward center (z2 near +1), spread widens smoothly from 1.25 rad to full 2*PI star
        const centerFactor = Math.max(0, 1 - radial2D * 1.15);
        const spread = lerp(1.22, Math.PI * 1.75, centerFactor);
        const rays = centerFactor > 0.45 ? 7 : 6;

        for (let r = 0; r < rays; r += 1) {
          const frac = r / (rays - 1) - 0.5;
          const outAngle = baseAngle + frac * spread;
          targetFans.moveTo(tipX, tipY);
          targetFans.lineTo(
            tipX + Math.cos(outAngle) * fanSize,
            tipY + Math.sin(outAngle) * fanSize
          );
        }
      }

      const energyBoost = 0.76 + smoothedEnergy * 0.24;

      // 1. Back hemisphere (soft depth)
      ctx.strokeStyle = mixRgba(
        WHITE_STALK,
        GOLD_STALK,
        goldMix,
        lerp(0.18, 0.24, goldMix) * energyBoost
      );
      ctx.lineWidth = 0.58;
      ctx.stroke(backStalks);

      ctx.strokeStyle = mixRgba(
        WHITE_TIP,
        GOLD_TIP,
        goldMix,
        lerp(0.32, 0.38, goldMix) * energyBoost
      );
      ctx.lineWidth = 0.52;
      ctx.stroke(backFans);

      // 2. Central receptacle & subtle dark/amber achene collar (like the real flower!)
      const receptacleGrad = ctx.createRadialGradient(
        headX - 1,
        headY - 1,
        0.5,
        headX,
        headY,
        coreRadius + 1.5
      );
      receptacleGrad.addColorStop(
        0,
        mixRgba([244, 245, 242], [255, 236, 179], goldMix, 0.94)
      );
      receptacleGrad.addColorStop(
        0.65,
        mixRgba([196, 198, 190], [228, 152, 50], goldMix, 0.85)
      );
      receptacleGrad.addColorStop(
        1,
        mixRgba([95, 92, 86], [120, 62, 12], goldMix, 0.9)
      );
      ctx.fillStyle = receptacleGrad;
      ctx.beginPath();
      ctx.arc(headX, headY, coreRadius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = mixRgba(WHITE_ACHENE, GOLD_ACHENE, goldMix, 0.85);
      ctx.lineWidth = 1.35;
      ctx.lineCap = "round";
      ctx.stroke(achenePath);

      // 3. Front hemisphere (crisp stalks & interior fluffy pappus umbrellas)
      ctx.strokeStyle = mixRgba(
        WHITE_STALK,
        GOLD_STALK,
        goldMix,
        lerp(0.46, 0.62, goldMix) * energyBoost
      );
      ctx.lineWidth = 0.68;
      ctx.stroke(frontStalks);

      ctx.strokeStyle = mixRgba(
        WHITE_TIP,
        GOLD_TIP,
        goldMix,
        lerp(0.76, 0.88, goldMix) * energyBoost
      );
      ctx.lineWidth = 0.58;
      ctx.stroke(frontFans);

      // Emit petals inheriting current smooth goldMix
      if (!mediaReduce) {
        if (isSpeaking) {
          spawnAccumulator += 0.15 + smoothedEnergy * 0.52;
        } else {
          spawnAccumulator += 0.011;
        }

        if (spawnAccumulator >= 1) {
          spawnAccumulator -= 1;
          spawnPetal(headX, headY, crownR, smoothedEnergy, goldMix, false);
        }
      }

      // Gently update & cross-blend existing airborne petals
      for (let p = petals.length - 1; p >= 0; p -= 1) {
        const petal = petals[p];
        if (!mediaReduce) {
          petal.wobblePhase += 0.045;
          petal.x += petal.vx + Math.sin(petal.wobblePhase) * 0.36;
          petal.y +=
            petal.vy + Math.cos(petal.wobblePhase * 0.85 + petal.curveBias) * 0.26;
          petal.vx *= 0.996;
          petal.vy -= 0.0036;
          petal.angle += petal.spin;
          petal.alpha -= petal.decay;
          petal.goldMix += (goldMix - petal.goldMix) * (1 - Math.exp(-dt * 2.2));
        }

        if (
          petal.alpha <= 0.015 ||
          petal.x > width + 40 ||
          petal.y < -40 ||
          petal.y > height + 40
        ) {
          petals.splice(p, 1);
          continue;
        }

        drawSeedParachute(
          ctx,
          petal.x,
          petal.y,
          petal.angle,
          15 * petal.scale,
          10 * petal.scale,
          petal.alpha,
          petal.goldMix
        );
      }

      if (!mediaReduce) {
        rafId = requestAnimationFrame(drawFrame);
      }
    };

    if (mediaReduce) {
      renderOnceRef.current = () => drawFrame(performance.now());
      drawFrame(performance.now());
    } else {
      renderOnceRef.current = null;
      rafId = requestAnimationFrame(drawFrame);
    }

    const handleBurst = () => {
      gustRef.current.burst = 1;
      const scaleUnit = Math.min(width, height);
      const crownR = Math.max(40, Math.min(68, scaleUnit * 0.235));
      for (let i = 0; i < 4; i += 1) {
        spawnPetal(width * 0.455, height * 0.5, crownR, 0.7, goldMix, true);
      }
    };

    canvas.addEventListener("click", handleBurst);

    return () => {
      cancelAnimationFrame(rafId);
      renderOnceRef.current = null;
      canvas.removeEventListener("click", handleBurst);
      observer.disconnect();
    };
  }, []);

  const copy =
    activeSpeaker === "user"
      ? { label: "You Speaking", sub: "Anu is listening — instant interrupt active" }
      : activeSpeaker === "anu"
        ? { label: "Anu Speaking", sub: "Speak anytime to interrupt" }
        : PHASE_COPY[phase];

  return (
    <div className="dandelion-stage">
      <div
        className="dandelion-canvas-wrap"
        onPointerMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          gustRef.current.x = (e.clientX - rect.left) / Math.max(1, rect.width);
          gustRef.current.y = (e.clientY - rect.top) / Math.max(1, rect.height);
          gustRef.current.active = true;
        }}
        onPointerLeave={() => {
          gustRef.current.active = false;
        }}
      >
        <canvas
          ref={canvasRef}
          className="dandelion-canvas"
          aria-label="Interactive voice-reactive dandelion"
        />
      </div>

      <div className="dandelion-status" aria-live="polite">
        <span
          className="dandelion-phase-title"
          data-speaker={activeSpeaker}
        >
          {copy.label}
        </span>
        <span className="dandelion-phase-sub">{copy.sub}</span>
      </div>
    </div>
  );
}
