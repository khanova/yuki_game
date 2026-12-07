import * as THREE from 'three';
import {
  RelativisticPhysicsEngine,
  ObserverRelativityMetrics,
  C_LIGHT,
} from './relativityPhysics';

export type SpaceTargetId =
  | 'kerr'
  | 'stars'
  | 'bbh'
  | 'wormhole'
  | 'star-0'
  | 'star-1'
  | 'star-2'
  | 'zima-1'
  | 'zima-2';

export type AutopilotPhase = 'off' | 'aligning' | 'accelerating' | 'braking' | 'matching';

export interface SpaceNavTarget {
  id: SpaceTargetId;
  label: string;
  sublabel: string;
  color: string;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  safeStopDist: number;
  bodyRadius: number;
  isPrimary: boolean;
}

export interface SpaceNavHudState {
  lockedId: SpaceTargetId | null;
  label: string;
  sublabel: string;
  color: string;
  screenX: number; // Normalized [0, 1]
  screenY: number; // Normalized [0, 1]
  onScreen: boolean;
  inFront: boolean;
  edgeAngleRad: number; // Direction chevron when target is off-screen
  distance: number;
  safeStopDist: number;
  closingSpeed: number; // + approaching, - receding (u/s)
  closingBeta: number;
  autopilotActive: boolean;
  autopilotPhase: AutopilotPhase;
}

export interface AutopilotStepOutput {
  active: boolean;
  phase: AutopilotPhase;
  thrustVisual: number;
  arrived: boolean;
  arrivedLabel: string;
  /** World-space steer vector for Yuki's spacesuit orientation & camera tracking. */
  steerDir: THREE.Vector3;
}

const CYCLE_ORDER: SpaceTargetId[] = [
  'kerr',
  'stars',
  'star-0',
  'star-1',
  'star-2',
  'bbh',
  'zima-1',
  'zima-2',
  'wormhole',
];

const ZERO_VEC = new THREE.Vector3(0, 0, 0);

/**
 * Outer Wilds–inspired Relativistic Celestial Lock-On & Autopilot Controller!
 *
 * - Lock camera smoothly onto any celestial body (Kerr BH, individual 1PN EIH stars,
 *   3-Body barycenter, Merging Binary BHs, Zima Blue geodesic monoliths, or Return Wormhole),
 *   tracking its exact relativistically-aberrated direction even at 0.995c!
 * - Relativistic Autopilot: Align -> Photon-Drive Accelerate -> Exact Proper-Time Retro-Brake
 *   -> Live Orbital Velocity Match along the direct shortest path (pure Outer Wilds style!).
 */
export class SpaceNavigationController {
  public lockedTargetId: SpaceTargetId | null = null;
  public autopilotActive = false;
  public autopilotPhase: AutopilotPhase = 'off';
  private alignTimer = 0;

  // Scratch buffers for zero-GC per-frame autopilot & HUD updates
  private readonly tmpToTarget = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpSteer = new THREE.Vector3();
  private readonly tmpRelVel = new THREE.Vector3();
  private readonly tmpTargetU = new THREE.Vector3();
  private readonly tmpDesiredU = new THREE.Vector3();
  private readonly tmpErrU = new THREE.Vector3();
  private readonly tmpVelObs = new THREE.Vector3();
  private readonly tmpProj = new THREE.Vector3();
  private readonly tmpTargetPos = new THREE.Vector3();
  private readonly tmpTargetVel = new THREE.Vector3();

  private readonly targetCache: SpaceNavTarget[] = CYCLE_ORDER.map((id) => ({
    id,
    label: '',
    sublabel: '',
    color: '#9ee8ff',
    pos: new THREE.Vector3(),
    vel: new THREE.Vector3(),
    safeStopDist: 200,
    bodyRadius: 30,
    isPrimary: id === 'kerr' || id === 'stars' || id === 'bbh' || id === 'wormhole',
  }));

  public reset(): void {
    this.lockedTargetId = null;
    this.autopilotActive = false;
    this.autopilotPhase = 'off';
    this.alignTimer = 0;
  }

  public getTargets(physics: RelativisticPhysicsEngine): SpaceNavTarget[] {
    const out = this.targetCache;
    // 0: Kerr BH
    out[0].label = 'Kerr Black Hole';
    out[0].sublabel = `a* = ${physics.kerr.spinDimless.toFixed(2)}`;
    out[0].color = '#ffcf7d';
    out[0].pos.copy(physics.kerr.center);
    out[0].vel.copy(ZERO_VEC);
    out[0].safeStopDist = 360;
    out[0].bodyRadius = physics.kerr.diskOuterR;

    // 1: 3-Body Star System Barycenter
    out[1].label = '3-Body Star System';
    out[1].sublabel = '1PN EIH Stable';
    out[1].color = '#9ee8ff';
    out[1].pos.copy(physics.starsBarycenter);
    out[1].vel.copy(ZERO_VEC);
    out[1].safeStopDist = 1050;
    out[1].bodyRadius = 520;

    // 2..4: Individual 1PN EIH Stars (orbiting!)
    const starColors = ['#8cd8ff', '#ffe294', '#ff8e6b'];
    for (let i = 0; i < 3; i++) {
      const st = physics.stars[i];
      const slot = out[2 + i];
      slot.label = st.name.split(' (')[0];
      slot.sublabel = `${st.spectralClass} · ${Math.round(st.tempK)}K`;
      slot.color = starColors[i];
      slot.pos.copy(st.pos);
      slot.vel.copy(st.vel);
      slot.safeStopDist = st.radius + 170;
      slot.bodyRadius = st.radius;
    }

    // 5: Merging Binary Black Holes
    out[5].label = 'Merging Black Holes';
    out[5].sublabel = physics.bbh.phase.toUpperCase();
    out[5].color = '#c29eff';
    out[5].pos.copy(physics.bbh.center);
    out[5].vel.copy(ZERO_VEC);
    out[5].safeStopDist = 410;
    out[5].bodyRadius = 260;

    // 6: Zima Blue Tile #1 (Kerr geodesic)
    out[6].label = 'Zima Blue Tile #1';
    out[6].sublabel = 'Kerr Geodesic';
    out[6].color = '#2ec4ff';
    out[6].pos.copy(physics.zimaTiles[0].pos);
    out[6].vel.copy(physics.zimaTiles[0].vel);
    out[6].safeStopDist = 230;
    out[6].bodyRadius = physics.zimaTiles[0].halfSize;

    // 7: Zima Blue Tile #2 (BBH geodesic + Pool-Cleaning Robot!)
    out[7].label = 'Zima Blue Tile #2';
    out[7].sublabel = 'Cleaner Robot · τ';
    out[7].color = '#16b4f1';
    out[7].pos.copy(physics.zimaTiles[1].pos);
    out[7].vel.copy(physics.zimaTiles[1].vel);
    out[7].safeStopDist = 200;
    out[7].bodyRadius = physics.zimaTiles[1].halfSize;

    // 8: Return Morris-Thorne Wormhole
    out[8].label = 'Morris-Thorne Wormhole';
    out[8].sublabel = 'Return to Ocean';
    out[8].color = '#6df7d8';
    out[8].pos.copy(physics.wormhole.center);
    out[8].vel.copy(ZERO_VEC);
    out[8].safeStopDist = 24;
    out[8].bodyRadius = physics.wormhole.throatRadius;

    return out;
  }

  public getTargetById(
    id: SpaceTargetId | null,
    physics: RelativisticPhysicsEngine
  ): SpaceNavTarget | null {
    if (!id) return null;
    const all = this.getTargets(physics);
    for (const t of all) {
      if (t.id === id) return t;
    }
    return null;
  }

  public lockTarget(id: SpaceTargetId | null): void {
    if (this.lockedTargetId !== id) {
      this.lockedTargetId = id;
      this.autopilotActive = false;
      this.autopilotPhase = 'off';
      this.alignTimer = 0;
    }
  }

  public unlock(): void {
    this.lockedTargetId = null;
    this.autopilotActive = false;
    this.autopilotPhase = 'off';
    this.alignTimer = 0;
  }

  public cycleTarget(): SpaceTargetId {
    if (!this.lockedTargetId) {
      this.lockTarget(CYCLE_ORDER[0]);
      return CYCLE_ORDER[0];
    }
    const idx = CYCLE_ORDER.indexOf(this.lockedTargetId);
    const next = CYCLE_ORDER[(idx + 1) % CYCLE_ORDER.length];
    this.lockTarget(next);
    return next;
  }

  /**
   * Outer Wilds–style reticle lock: picks the celestial body closest to screen center
   * (within maxAngleDeg), or unlocks if already locked onto that same body.
   */
  public findNearestTargetToReticle(
    camera: THREE.PerspectiveCamera,
    physics: RelativisticPhysicsEngine,
    metrics: ObserverRelativityMetrics,
    maxScreenDist = 0.28
  ): SpaceNavTarget | null {
    const targets = this.getTargets(physics);
    this.tmpVelObs.copy(metrics.betaVec).multiplyScalar(C_LIGHT);
    let best: SpaceNavTarget | null = null;
    let bestScore = maxScreenDist;

    for (const t of targets) {
      const dopp = physics.computeExactDopplerFactor(
        camera.position,
        this.tmpVelObs,
        metrics.lapseAlpha,
        t.pos,
        t.vel,
        1.0
      );
      if (dopp.dist < 14) continue;
      this.tmpProj.copy(camera.position).addScaledVector(dopp.aberratedDir, 100.0).project(camera);
      if (this.tmpProj.z < -1.0 || this.tmpProj.z > 1.0) continue;
      const sx = (this.tmpProj.x + 1.0) * 0.5;
      const sy = (1.0 - this.tmpProj.y) * 0.5;
      const dScreen = Math.hypot(sx - 0.5, sy - 0.5);
      // Slight preference for individual stars/tiles when looking directly at them!
      const score = t.isPrimary ? dScreen * 1.04 : dScreen;
      if (score < bestScore) {
        bestScore = score;
        best = t;
      }
    }
    return best;
  }

  public disengageAutopilot(): boolean {
    if (!this.autopilotActive) return false;
    this.autopilotActive = false;
    this.autopilotPhase = 'off';
    this.alignTimer = 0;
    return true;
  }

  public toggleAutopilot(
    camera: THREE.PerspectiveCamera,
    physics: RelativisticPhysicsEngine,
    metrics: ObserverRelativityMetrics
  ): { engaged: boolean; targetLabel: string | null } {
    if (this.autopilotActive) {
      this.disengageAutopilot();
      return { engaged: false, targetLabel: this.getTargetById(this.lockedTargetId, physics)?.label ?? null };
    }
    // If nothing locked yet, auto-lock the nearest body to screen center (or Kerr BH as fallback)
    if (!this.lockedTargetId) {
      const near = this.findNearestTargetToReticle(camera, physics, metrics, 0.55);
      this.lockedTargetId = near ? near.id : 'kerr';
    }
    const target = this.getTargetById(this.lockedTargetId, physics);
    if (!target) return { engaged: false, targetLabel: null };
    this.autopilotActive = true;
    this.autopilotPhase = 'aligning';
    this.alignTimer = 0;
    return { engaged: true, targetLabel: target.label };
  }

  /**
   * Compute desired camera (yaw, pitch) tracking the locked celestial body's EXACT
   * relativistically-aberrated direction so the target stays centered even at 0.995c!
   */
  public computeLockedCameraAngles(
    camPos: THREE.Vector3,
    yukiVel: THREE.Vector3,
    obsAlpha: number,
    physics: RelativisticPhysicsEngine
  ): { yaw: number; pitch: number } | null {
    const target = this.getTargetById(this.lockedTargetId, physics);
    if (!target) return null;
    const dopp = physics.computeExactDopplerFactor(
      camPos,
      yukiVel,
      obsAlpha,
      target.pos,
      target.vel,
      1.0
    );
    const d = dopp.aberratedDir;
    const horiz = Math.max(Math.hypot(d.x, d.z), 0.001);
    const yaw = Math.atan2(-d.x, -d.z);
    // Slight +0.055 pitch offset puts Yuki cleanly in the lower-third while centering the target!
    const pitch = THREE.MathUtils.clamp(-Math.atan2(d.y, horiz) + 0.055, -1.12, 1.12);
    return { yaw, pitch };
  }

  /**
   * Step the Relativistic 4-Velocity Autopilot in Yuki's proper time `dtProper`:
   *   1. Align -> 2. Photon-Drive Accelerate -> 3. Exact Proper-Time Retro-Brake -> 4. Velocity Match!
   * Follows the direct shortest path straight toward the locked celestial body (true Outer Wilds style!).
   */
  public stepAutopilot(
    dtProper: number,
    yukiPos: THREE.Vector3,
    yukiVel: THREE.Vector3,
    fourVelSpatial: THREE.Vector3,
    obsAlpha: number,
    gravAccel: THREE.Vector3,
    physics: RelativisticPhysicsEngine
  ): AutopilotStepOutput {
    const idleOut: AutopilotStepOutput = {
      active: false,
      phase: 'off',
      thrustVisual: 0,
      arrived: false,
      arrivedLabel: '',
      steerDir: this.tmpSteer.set(0, 0, -1),
    };

    if (!this.autopilotActive || !this.lockedTargetId) return idleOut;
    const target = this.getTargetById(this.lockedTargetId, physics);
    if (!target) {
      this.disengageAutopilot();
      return idleOut;
    }

    this.tmpTargetPos.copy(target.pos);
    this.tmpTargetVel.copy(target.vel);

    this.tmpToTarget.copy(this.tmpTargetPos).sub(yukiPos);
    const dist = Math.max(this.tmpToTarget.length(), 1e-4);
    this.tmpDir.copy(this.tmpToTarget).divideScalar(dist);
    const remDist = dist - target.safeStopDist;

    // Compute target's spatial 4-velocity u_target = gamma_t * (v_t / c)
    this.tmpTargetU.copy(this.tmpTargetVel).divideScalar(C_LIGHT);
    const bt2 = Math.min(0.85, this.tmpTargetU.lengthSq());
    const gt = 1.0 / Math.sqrt(Math.max(0.15, 1.0 - bt2));
    this.tmpTargetU.multiplyScalar(gt);

    this.tmpRelVel.copy(yukiVel).sub(this.tmpTargetVel);
    const relSpeed = this.tmpRelVel.length();

    // Check arrival right at the stand-off shell with matched orbital velocity,
    // then completely discard autopilot & release camera lock so the player is free!
    const arriveTol = Math.max(22.0, target.safeStopDist * 0.09);
    if (Math.abs(remDist) <= arriveTol && relSpeed <= 8.0) {
      fourVelSpatial.copy(this.tmpTargetU);
      const label = target.label;
      this.unlock();
      return {
        active: false,
        phase: 'off',
        thrustVisual: 0.12,
        arrived: true,
        arrivedLabel: label,
        steerDir: this.tmpSteer.copy(this.tmpDir),
      };
    }

    // Direct shortest path straight toward the locked celestial body (classic Outer Wilds autopilot!)
    this.tmpSteer.copy(this.tmpDir);

    // Exact relativistic proper-time kinematics: dx / dtau = (C_LIGHT * effInvAlpha) * u
    const gamma = Math.sqrt(1.0 + fourVelSpatial.lengthSq());
    const rawRate = Math.min(gamma / Math.max(0.05, obsAlpha), 36.0);
    const effInvAlpha = rawRate / Math.max(1.0, gamma);
    const properScale = C_LIGHT * effInvAlpha;

    // Proper-time deceleration & acceleration rates (du / dtau)
    const aBrakeU = 2.65;
    const uRelNow = this.tmpErrU.copy(fourVelSpatial).sub(this.tmpTargetU).length();
    const uClosing = this.tmpErrU.dot(this.tmpDir);

    // Exact safe approach 4-velocity profile from remDist (zero overshoot, zero slow creep at arrival!)
    const stopDeadzone = arriveTol * 0.65;
    let uDesiredMag = 0;
    if (remDist > stopDeadzone) {
      const dNorm = (remDist - stopDeadzone * 0.45) / properScale;
      const uSafe = Math.sqrt(Math.max(0, 2.0 * (0.68 * aBrakeU) * dNorm));
      const uLinear = dNorm * 2.8;
      uDesiredMag = Math.min(7.5, Math.min(uSafe, uLinear));
    } else if (remDist < -stopDeadzone) {
      // Gently back out if Yuki started well inside the safe stand-off shell
      const backNorm = (-remDist - stopDeadzone * 0.45) / properScale;
      uDesiredMag = -Math.min(0.55, backNorm * 2.0);
    }

    // Phase state machine: Align -> Accelerate -> Retro-Brake -> Velocity Match
    this.alignTimer += dtProper;
    const dBrake = (uClosing > 0) ? (properScale * uClosing * uClosing) / (2.0 * 0.72 * aBrakeU) : 0;

    if (this.alignTimer < 0.32 && remDist > 80) {
      this.autopilotPhase = 'aligning';
    } else if (Math.abs(remDist) < Math.max(55, target.safeStopDist * 0.22)) {
      this.autopilotPhase = 'matching';
    } else if (uClosing > Math.max(0.08, uDesiredMag * 0.94) || (remDist > 0 && remDist <= dBrake * 1.15)) {
      this.autopilotPhase = 'braking';
    } else {
      this.autopilotPhase = 'accelerating';
    }

    // Target 4-velocity command (damp lateral drift during aligning, then track desired trajectory!)
    if (this.autopilotPhase === 'aligning') {
      this.tmpDesiredU.copy(this.tmpTargetU).addScaledVector(this.tmpSteer, Math.min(uDesiredMag, 0.35));
    } else {
      this.tmpDesiredU.copy(this.tmpTargetU).addScaledVector(this.tmpSteer, uDesiredMag);
    }

    // Integrate genuine GR gravity & cancel it cleanly with autopilot thrusters so trajectory stays steady
    fourVelSpatial.addScaledVector(gravAccel, dtProper / C_LIGHT);
    this.tmpErrU.copy(this.tmpDesiredU).sub(fourVelSpatial);

    const errMag = this.tmpErrU.length();
    const maxRate =
      this.autopilotPhase === 'accelerating'
        ? 1.55 + uRelNow * 0.58
        : this.autopilotPhase === 'braking'
          ? aBrakeU + errMag * 0.45
          : 2.35;

    const maxStep = maxRate * dtProper;
    if (errMag > maxStep && errMag > 1e-6) {
      fourVelSpatial.addScaledVector(this.tmpErrU, maxStep / errMag);
    } else {
      fourVelSpatial.copy(this.tmpDesiredU);
    }

    // Safety ceiling strictly below c (maxU = 8.5 => 0.993c!)
    if (fourVelSpatial.length() > 8.5) {
      fourVelSpatial.setLength(8.5);
    }

    const thrustVisual =
      this.autopilotPhase === 'accelerating'
        ? 1.18
        : this.autopilotPhase === 'braking'
          ? 0.96
          : this.autopilotPhase === 'matching'
            ? 0.58
            : 0.42;

    return {
      active: true,
      phase: this.autopilotPhase,
      thrustVisual,
      arrived: false,
      arrivedLabel: '',
      steerDir: this.tmpSteer,
    };
  }

  /**
   * Build live HUD telemetry for the Outer Wilds diamond lock-on reticle & autopilot bar.
   */
  public computeHudState(
    camera: THREE.PerspectiveCamera,
    yukiPos: THREE.Vector3,
    yukiVel: THREE.Vector3,
    physics: RelativisticPhysicsEngine,
    metrics: ObserverRelativityMetrics
  ): SpaceNavHudState {
    const target = this.getTargetById(this.lockedTargetId, physics);
    if (!target) {
      return {
        lockedId: null,
        label: '',
        sublabel: '',
        color: '#8ef4ff',
        screenX: 0.5,
        screenY: 0.5,
        onScreen: false,
        inFront: false,
        edgeAngleRad: 0,
        distance: 0,
        safeStopDist: 0,
        closingSpeed: 0,
        closingBeta: 0,
        autopilotActive: false,
        autopilotPhase: 'off',
      };
    }

    const dopp = physics.computeExactDopplerFactor(
      camera.position,
      yukiVel,
      metrics.lapseAlpha,
      target.pos,
      target.vel,
      1.0
    );

    this.tmpProj.copy(camera.position).addScaledVector(dopp.aberratedDir, 100.0).project(camera);
    const inFront = this.tmpProj.z >= -1.0 && this.tmpProj.z <= 1.0;
    let sx = (this.tmpProj.x + 1.0) * 0.5;
    let sy = (1.0 - this.tmpProj.y) * 0.5;

    if (!inFront) {
      // Mirror behind-camera vector cleanly onto screen perimeter so the directional chevron points right!
      sx = 1.0 - sx;
      sy = 1.0 - sy;
    }

    const onScreen = inFront && sx >= 0.04 && sx <= 0.96 && sy >= 0.06 && sy <= 0.92;
    const dx = sx - 0.5;
    const dy = sy - 0.5;
    const edgeAngleRad = Math.atan2(dy, dx);

    if (!onScreen) {
      const maxAxis = Math.max(Math.abs(dx) / 0.44, Math.abs(dy) / 0.41, 1e-4);
      sx = 0.5 + dx / maxAxis;
      sy = 0.5 + dy / maxAxis;
    }

    this.tmpToTarget.copy(target.pos).sub(yukiPos);
    const dist = Math.max(this.tmpToTarget.length(), 1e-4);
    this.tmpDir.copy(this.tmpToTarget).divideScalar(dist);
    this.tmpRelVel.copy(yukiVel).sub(target.vel);
    const closingSpeed = this.tmpRelVel.dot(this.tmpDir);

    return {
      lockedId: target.id,
      label: target.label,
      sublabel: target.sublabel,
      color: target.color,
      screenX: sx,
      screenY: sy,
      onScreen,
      inFront,
      edgeAngleRad,
      distance: dist,
      safeStopDist: target.safeStopDist,
      closingSpeed,
      closingBeta: closingSpeed / C_LIGHT,
      autopilotActive: this.autopilotActive,
      autopilotPhase: this.autopilotPhase,
    };
  }
}
