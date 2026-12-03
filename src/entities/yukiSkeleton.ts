import * as THREE from 'three';
import { YukiMood } from '../chat/yukiChat';

export interface YukiSkeletonState {
  bones: Map<string, THREE.Bone>;
  boneRestRot: Map<string, THREE.Euler>;
  currentSpeed: number;
  isDashing: boolean;
  isAirborne: boolean;
  pitchAngle: number;
  bankAngle: number;
  happySquintTimer: number;
  inChatMode: boolean;
  chatActivity: 'idle' | 'thinking' | 'speaking' | 'listening';
  chatMood: YukiMood;
  hasEncounterPartner: boolean;
  swimPhase: number;
  smoothedSwimFreq: number;
  blinkTimer: number;
  blinkAmount: number;
}

/**
 * Procedural 15-bone skeletal animation for both Ocean Yuki and EVA Spacesuit Yuki:
 * traveling spine undulation, flipper sculling/tucking, chat head poses, and eye blinking.
 */
export function animateYukiSkeleton(s: YukiSkeletonState, dt: number, time: number): void {
  const speedNorm = THREE.MathUtils.clamp(s.currentSpeed / 11.0, 0.0, 1.6);
  const targetFreq = s.isDashing ? 9.8 : 3.2 + speedNorm * 4.2;
  s.smoothedSwimFreq = THREE.MathUtils.lerp(s.smoothedSwimFreq, targetFreq, 1.0 - Math.exp(-6.5 * dt));
  s.swimPhase += dt * s.smoothedSwimFreq;

  const amp = s.isAirborne ? 0.14 : 0.08 + speedNorm * 0.18;
  const ph = s.swimPhase;

  const setRot = (name: string, rx: number, ry: number, rz: number) => {
    const b = s.bones.get(name);
    const rest = s.boneRestRot.get(name);
    if (!b || !rest) return;
    b.rotation.set(rest.x + rx, rest.y + ry, rest.z + rz);
  };

  let headRx = -s.pitchAngle * 0.14 + (s.happySquintTimer > 0 ? -0.18 : 0);
  let headRy = -s.bankAngle * 0.42;
  let headRz = 0;
  let extraFlip = 0;

  if (s.inChatMode) {
    if (s.chatActivity === 'thinking') {
      headRz = 0.22 + Math.sin(time * 2.4) * 0.06;
      headRx = -0.10 + Math.sin(time * 1.9) * 0.04;
      headRy = Math.sin(time * 1.3) * 0.12;
    } else if (s.chatActivity === 'speaking') {
      headRx = Math.sin(time * 7.2) * 0.09 - 0.04;
      headRy = Math.sin(time * 2.8) * 0.14;
      headRz = Math.sin(time * 3.1) * 0.08;
      extraFlip = 0.26;
    } else if (s.chatActivity === 'listening') {
      headRz = -0.16 + Math.sin(time * 1.8) * 0.05;
      headRx = -0.05 + Math.sin(time * 1.4) * 0.03;
      headRy = Math.sin(time * 1.1) * 0.08;
    } else {
      headRx = Math.sin(time * 1.7) * 0.04 - 0.04;
      headRy = (s.hasEncounterPartner ? 0.0 : 0.14) + Math.sin(time * 1.1) * 0.06;
    }
    if (s.chatMood === 'curious') {
      headRz += 0.18;
    }
  }

  setRot('chest', Math.sin(ph) * 0.03 * speedNorm, Math.sin(ph - 0.3) * amp * 0.28, 0);
  setRot(
    'neck',
    -s.pitchAngle * 0.18 + Math.sin(time * 2.0) * 0.03,
    -s.bankAngle * 0.35 + Math.sin(ph - 0.1) * amp * 0.18 + headRy * 0.35,
    headRz * 0.35
  );
  setRot('head', headRx, headRy, headRz);

  setRot('spine1', Math.sin(ph - 0.9) * amp * 0.22, Math.sin(ph - 1.0) * amp * 0.72, 0);
  setRot('spine2', Math.sin(ph - 1.7) * amp * 0.28, Math.sin(ph - 1.8) * amp * 0.95, 0);
  setRot('tailBase', Math.sin(ph - 2.4) * amp * 0.25, Math.sin(ph - 2.5) * amp * 1.15, 0);

  const hindSweep = Math.sin(ph - 3.0) * (0.24 + speedNorm * 0.28);
  setRot('leftHindFlipper', 0.08 * Math.cos(ph - 2.6), hindSweep + 0.12, 0);
  setRot('rightHindFlipper', 0.08 * Math.cos(ph - 2.6), hindSweep - 0.12, 0);

  const dashTuck = s.isDashing ? 0.58 : 0.0;
  const flipRate = s.chatActivity === 'speaking' ? 1.8 : 0.85;
  const stroke =
    Math.sin(ph * flipRate) * (0.22 + speedNorm * 0.18 + extraFlip) * (1.0 - dashTuck * 0.6);
  const flap =
    Math.cos(ph * flipRate) * (0.14 + speedNorm * 0.14 + extraFlip * 0.8) * (1.0 - dashTuck * 0.5);
  setRot('leftFlipper1', flap * 0.4, -dashTuck - stroke * 0.65, -flap - s.bankAngle * 0.25);
  setRot('leftFlipper2', 0, -stroke * 0.45 - dashTuck * 0.2, -flap * 0.55);
  setRot('rightFlipper1', flap * 0.4, dashTuck + stroke * 0.65, flap - s.bankAngle * 0.25);
  setRot('rightFlipper2', 0, stroke * 0.45 + dashTuck * 0.2, flap * 0.55);

  s.blinkTimer -= dt;
  if (s.blinkTimer <= 0) {
    s.blinkTimer = 2.6 + Math.random() * 3.4;
    s.blinkAmount = 1.0;
  }
  if (s.blinkAmount > 0) {
    s.blinkAmount = Math.max(0, s.blinkAmount - dt * 5.8);
  }
  const blinkClose = Math.sin(s.blinkAmount * Math.PI);
  const happyClose = s.happySquintTimer > 0 ? 0.88 : 0.0;
  const lidRot = Math.max(blinkClose, happyClose) * 1.12;
  setRot('eyelidL', lidRot, 0, 0);
  setRot('eyelidR', lidRot, 0, 0);
}
