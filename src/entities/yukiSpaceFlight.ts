import * as THREE from 'three';
import {
  RelativisticPhysicsEngine,
  ObserverRelativityMetrics,
  C_LIGHT,
} from '../space/relativityPhysics';
import { SpaceNavigationController, AutopilotPhase } from '../space/spaceNavigation';

export interface YukiSpaceFlightContext {
  group: THREE.Group;
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  forward: THREE.Vector3;
  fourVelSpatial: THREE.Vector3;
  camYaw: number;
  camPitch: number;
  camDistance: number;
  camPosSmooth: THREE.Vector3;
  camTargetSmooth: THREE.Vector3;
  yawAngle: number;
  pitchAngle: number;
  bankAngle: number;
  barrelRollTimer: number;
  currentSpeed: number;
  isDashing: boolean;
  geodesicFreeFall: boolean;
  spaceThrustLevel: number;
  inChatMode: boolean;
  activeControl: boolean;
  keys: Set<string>;
  rightMouseDown: boolean;
  thrusterGlowMat: THREE.MeshStandardMaterial | null;
  animateSkeleton: (dt: number, time: number) => void;
}

// Reusable scratch vectors for zero-GC relativistic flight integration
const tmpCamFwd = new THREE.Vector3();
const tmpCamRight = new THREE.Vector3();
const tmpCamUp = new THREE.Vector3();
const tmpWishDir = new THREE.Vector3();
const tmpAssistAccel = new THREE.Vector3();
const tmpFwdH = new THREE.Vector3();
const tmpRightH = new THREE.Vector3();
const tmpDesiredTarget = new THREE.Vector3();
const tmpDesiredPos = new THREE.Vector3();
const tmpOffset = new THREE.Vector3();
const tmpPrevPos = new THREE.Vector3();
const tmpDeltaPos = new THREE.Vector3();

/**
 * Exact Special + General Relativistic 4-Velocity Flight Controller for Yuki in Space!
 *
 * Integrates spatial 4-velocity u = gamma * beta (guaranteeing |v| < c strictly,
 * reaching up to 0.995c / gamma ~ 10 under Photon-Drive boost!), advances both
 * Yuki's proper time dtau and universal coordinate time dt_coord = dtau * (gamma / alpha),
 * applies genuine GR gravity & Kerr Lense-Thirring frame-dragging, and animates Spacesuit Yuki!
 */
export interface YukiSpaceFlightResult {
  metrics: ObserverRelativityMetrics;
  dtCoord: number;
  autopilotDisengagedByInput: boolean;
  autopilotArrivedLabel: string | null;
}

export function stepYukiSpaceFlight(
  ctx: YukiSpaceFlightContext,
  dtProper: number,
  camera: THREE.PerspectiveCamera,
  physics: RelativisticPhysicsEngine,
  nav?: SpaceNavigationController
): YukiSpaceFlightResult {
  // Current 3-velocity v = c * u / gamma
  let gamma = Math.sqrt(1.0 + ctx.fourVelSpatial.lengthSq());
  ctx.velocity.copy(ctx.fourVelSpatial).multiplyScalar(C_LIGHT / gamma);

  const field = physics.evalGravitationalField(ctx.position, ctx.velocity);

  // Gather relativistic ion-drive / photon-drive controls
  let moveFwd = 0;
  let moveRight = 0;
  let moveUp = 0;
  let photonBoost = false;
  let wantBrake = false;

  if (ctx.inChatMode) {
    ctx.fourVelSpatial.multiplyScalar(Math.exp(-3.6 * dtProper));
    ctx.spaceThrustLevel = THREE.MathUtils.lerp(ctx.spaceThrustLevel, 0.08, 1.0 - Math.exp(-5.0 * dtProper));
  } else if (ctx.activeControl) {
    if (ctx.keys.has('KeyW') || ctx.keys.has('ArrowUp')) moveFwd += 1;
    if (ctx.keys.has('KeyS') || ctx.keys.has('ArrowDown')) moveFwd -= 1;
    if (ctx.keys.has('KeyD') || ctx.keys.has('ArrowRight')) moveRight += 1;
    if (ctx.keys.has('KeyA') || ctx.keys.has('ArrowLeft')) moveRight -= 1;
    if (ctx.keys.has('Space') || ctx.keys.has('KeyQ')) moveUp += 1;
    if (ctx.keys.has('KeyC') || ctx.keys.has('ControlLeft') || ctx.keys.has('ControlRight')) moveUp -= 1;
    photonBoost = ctx.keys.has('ShiftLeft') || ctx.keys.has('ShiftRight') || ctx.rightMouseDown;
    wantBrake = ctx.keys.has('KeyX') || ctx.keys.has('KeyB');
  }

  // Outer Wilds–style Celestial Camera Lock-On: smoothly track the locked body's exact aberrated direction!
  if (nav && nav.lockedTargetId && !ctx.inChatMode) {
    const lockedAngles = nav.computeLockedCameraAngles(camera.position, ctx.velocity, field.lapseAlpha, physics);
    if (lockedAngles) {
      let dYaw = lockedAngles.yaw - ctx.camYaw;
      while (dYaw > Math.PI) dYaw -= Math.PI * 2;
      while (dYaw < -Math.PI) dYaw += Math.PI * 2;
      const slew = 1.0 - Math.exp(-(nav.autopilotActive ? 11.5 : 10.5) * dtProper);
      ctx.camYaw += dYaw * slew;
      ctx.camPitch = THREE.MathUtils.lerp(ctx.camPitch, lockedAngles.pitch, slew);
    }
  }

  tmpCamFwd
    .set(
      -Math.sin(ctx.camYaw) * Math.cos(ctx.camPitch),
      -Math.sin(ctx.camPitch),
      -Math.cos(ctx.camYaw) * Math.cos(ctx.camPitch)
    )
    .normalize();
  tmpCamRight.set(Math.cos(ctx.camYaw), 0, -Math.sin(ctx.camYaw)).normalize();
  tmpCamUp.crossVectors(tmpCamRight, tmpCamFwd).normalize();

  tmpWishDir
    .set(0, 0, 0)
    .addScaledVector(tmpCamFwd, moveFwd)
    .addScaledVector(tmpCamRight, moveRight)
    .addScaledVector(tmpCamUp, moveUp);
  const hasInput = tmpWishDir.lengthSq() > 0.0001;
  if (hasInput) tmpWishDir.normalize();

  // Manual thrust/brake immediately overrides Autopilot for crisp Outer Wilds flight feel!
  let autopilotDisengagedByInput = false;
  let autopilotArrivedLabel: string | null = null;
  let autopilotActiveNow = false;
  let autopilotPhase: AutopilotPhase = 'off';
  let autopilotSteerDir: THREE.Vector3 | null = null;

  if (nav && nav.autopilotActive && !ctx.inChatMode) {
    if (hasInput || wantBrake) {
      nav.disengageAutopilot();
      autopilotDisengagedByInput = true;
    } else {
      const ap = nav.stepAutopilot(
        dtProper,
        ctx.position,
        ctx.velocity,
        ctx.fourVelSpatial,
        field.lapseAlpha,
        field.gravAccel,
        physics
      );
      if (ap.arrived) {
        autopilotArrivedLabel = ap.arrivedLabel;
      } else if (ap.active) {
        autopilotActiveNow = true;
        autopilotPhase = ap.phase;
        autopilotSteerDir = ap.steerDir;
        ctx.spaceThrustLevel = THREE.MathUtils.lerp(
          ctx.spaceThrustLevel,
          ap.thrustVisual,
          1.0 - Math.exp(-7.5 * dtProper)
        );
      }
    }
  }

  // Max |u| = 10.0 => beta_max = 10 / sqrt(101) = 0.99504c (gamma = 10.05!)
  const maxU = 10.0;
  const uMag = ctx.fourVelSpatial.length();

  if (!ctx.inChatMode && !autopilotActiveNow) {
    if (wantBrake) {
      ctx.fourVelSpatial.multiplyScalar(Math.exp(-4.8 * dtProper));
      ctx.spaceThrustLevel = THREE.MathUtils.lerp(ctx.spaceThrustLevel, 0.85, 1.0 - Math.exp(-8.0 * dtProper));
    } else if (hasInput) {
      const properAccel = photonBoost ? 1.25 + uMag * 0.78 : 0.52;
      ctx.fourVelSpatial.addScaledVector(tmpWishDir, properAccel * dtProper);
      const softCap = photonBoost ? maxU : Math.max(0.46, uMag);
      if (ctx.fourVelSpatial.length() > softCap) {
        ctx.fourVelSpatial.setLength(softCap);
      }
      ctx.spaceThrustLevel = THREE.MathUtils.lerp(
        ctx.spaceThrustLevel,
        photonBoost ? 1.25 : 0.72,
        1.0 - Math.exp(-7.0 * dtProper)
      );
    } else {
      if (!ctx.geodesicFreeFall) {
        ctx.fourVelSpatial.multiplyScalar(Math.exp(-0.95 * dtProper));
      }
      ctx.spaceThrustLevel = THREE.MathUtils.lerp(ctx.spaceThrustLevel, 0.10, 1.0 - Math.exp(-5.0 * dtProper));
    }

    // Apply General Relativistic gravity + Kerr Lense-Thirring frame-dragging to 4-velocity!
    if (ctx.geodesicFreeFall) {
      ctx.fourVelSpatial.addScaledVector(field.gravAccel, (1.0 / C_LIGHT) * dtProper);
    } else if (hasInput) {
      tmpAssistAccel.copy(field.gravAccel);
      const maxAssistPull = C_LIGHT * 0.22;
      if (tmpAssistAccel.length() > maxAssistPull) {
        tmpAssistAccel.setLength(maxAssistPull);
      }
      ctx.fourVelSpatial.addScaledVector(tmpAssistAccel, (0.28 / C_LIGHT) * dtProper);
    } else {
      ctx.fourVelSpatial.multiplyScalar(Math.exp(-2.4 * dtProper));
    }

    if (ctx.fourVelSpatial.length() > maxU) {
      ctx.fourVelSpatial.setLength(maxU);
    }
  }

  // Exact Lorentz factor gamma, 3-velocity v, and combined SR + GR time dilation dt_coord / dtau!
  gamma = Math.sqrt(1.0 + ctx.fourVelSpatial.lengthSq());
  ctx.velocity.copy(ctx.fourVelSpatial).multiplyScalar(C_LIGHT / gamma);
  const beta = ctx.fourVelSpatial.length() / gamma;
  ctx.currentSpeed = ctx.velocity.length();
  ctx.isDashing = (photonBoost && hasInput) || (autopilotActiveNow && autopilotPhase === 'accelerating' && beta > 0.45);

  const rawRate = gamma / Math.max(0.05, field.lapseAlpha);
  const dtCoord = dtProper * Math.min(rawRate, 36.0);

  physics.properTime += dtProper;
  physics.stepCosmos(dtCoord);

  tmpPrevPos.copy(ctx.position);
  ctx.position.addScaledVector(ctx.velocity, dtCoord);

  // Keep Yuki clear of the 3 giant stars' glowing photospheres (gentle radiative bounce!)
  for (const st of physics.stars) {
    const dx = ctx.position.x - st.pos.x;
    const dy = ctx.position.y - st.pos.y;
    const dz = ctx.position.z - st.pos.z;
    const dist = Math.hypot(dx, dy, dz);
    const minR = st.radius + 8.0;
    if (dist < minR && dist > 1e-4) {
      const push = minR / dist;
      ctx.position.set(st.pos.x + dx * push, st.pos.y + dy * push, st.pos.z + dz * push);
      ctx.fourVelSpatial.multiplyScalar(0.5);
    }
  }

  // Expansive Outer Wilds-scale cosmic sector boundary (radius 18,000u)
  const sectorDist = ctx.position.length();
  if (sectorDist > 18000) {
    ctx.position.multiplyScalar(18000 / sectorDist);
  }

  // Co-move smoothed camera rig with Yuki's relativistic frame so Yuki never lags behind at 0.995c!
  tmpDeltaPos.copy(ctx.position).sub(tmpPrevPos);
  ctx.camPosSmooth.add(tmpDeltaPos);
  ctx.camTargetSmooth.add(tmpDeltaPos);

  // Smooth zero-G spacesuit orientation aligning Yuki's nose with autopilot target, thrust, or velocity!
  const steerVec = autopilotSteerDir ?? (hasInput ? tmpWishDir : ctx.velocity);
  if (!ctx.inChatMode && steerVec.lengthSq() > 0.04) {
    const targetYaw = Math.atan2(steerVec.x, steerVec.z);
    let dyaw = targetYaw - ctx.yawAngle;
    while (dyaw > Math.PI) dyaw -= Math.PI * 2;
    while (dyaw < -Math.PI) dyaw += Math.PI * 2;
    ctx.yawAngle += dyaw * (1.0 - Math.exp(-5.4 * dtProper));

    const targetBank = THREE.MathUtils.clamp(-dyaw * 1.05, -0.62, 0.62);
    ctx.bankAngle = THREE.MathUtils.lerp(ctx.bankAngle, targetBank, 1.0 - Math.exp(-5.5 * dtProper));

    const horiz = Math.hypot(steerVec.x, steerVec.z);
    const targetPitch = -Math.atan2(steerVec.y, Math.max(horiz, 0.35));
    ctx.pitchAngle = THREE.MathUtils.lerp(
      ctx.pitchAngle,
      THREE.MathUtils.clamp(targetPitch, -1.15, 1.15),
      1.0 - Math.exp(-5.2 * dtProper)
    );
  } else {
    ctx.bankAngle = THREE.MathUtils.lerp(ctx.bankAngle, 0, 1.0 - Math.exp(-3.0 * dtProper));
    ctx.pitchAngle = THREE.MathUtils.lerp(ctx.pitchAngle, -0.04, 1.0 - Math.exp(-3.0 * dtProper));
  }

  const rollSpin =
    ctx.barrelRollTimer > 0
      ? Math.sin((1.0 - ctx.barrelRollTimer / 0.75) * Math.PI * 0.5) * Math.PI * 2
      : 0;

  ctx.group.position.copy(ctx.position);
  ctx.group.rotation.set(ctx.pitchAngle, ctx.yawAngle, ctx.bankAngle + rollSpin, 'YXZ');
  ctx.forward.set(0, 0, 1).applyEuler(ctx.group.rotation).normalize();

  if (ctx.thrusterGlowMat) {
    ctx.thrusterGlowMat.emissiveIntensity = 1.4 + ctx.spaceThrustLevel * 2.2 + beta * 3.0;
    if (autopilotActiveNow && autopilotPhase === 'braking') {
      // Warm amber retro-burn glow while autopilot retro-brakes!
      ctx.thrusterGlowMat.emissive.setHSL(0.09, 0.96, 0.60);
    } else {
      ctx.thrusterGlowMat.emissive.setHSL(0.54 + beta * 0.16, 0.92, 0.62);
    }
  }

  ctx.animateSkeleton(dtProper, physics.properTime);
  updateYukiSpaceCamera(ctx, dtProper, camera, beta);

  const metrics = physics.computeObserverMetrics(ctx.position, ctx.velocity);
  return { metrics, dtCoord, autopilotDisengagedByInput, autopilotArrivedLabel };
}

function updateYukiSpaceCamera(
  ctx: YukiSpaceFlightContext,
  dt: number,
  camera: THREE.PerspectiveCamera,
  beta: number
): void {
  if (ctx.inChatMode) {
    tmpFwdH.set(Math.sin(ctx.yawAngle), 0, Math.cos(ctx.yawAngle)).normalize();
    tmpRightH.set(Math.cos(ctx.yawAngle), 0, -Math.sin(ctx.yawAngle)).normalize();
    tmpDesiredTarget.copy(ctx.position).addScaledVector(tmpFwdH, 0.55);
    tmpDesiredTarget.y -= 0.18;
    tmpDesiredPos
      .copy(ctx.position)
      .addScaledVector(tmpFwdH, 2.75)
      .addScaledVector(tmpRightH, 0.78);
    tmpDesiredPos.y += 0.34;
  } else {
    tmpDesiredTarget.copy(ctx.position);
    tmpDesiredTarget.y += 0.45;
    tmpDesiredTarget.addScaledVector(ctx.forward, 1.2);
    tmpOffset
      .set(
        Math.sin(ctx.camYaw) * Math.cos(ctx.camPitch),
        Math.sin(ctx.camPitch),
        Math.cos(ctx.camYaw) * Math.cos(ctx.camPitch)
      )
      .multiplyScalar(ctx.camDistance);
    tmpDesiredPos.copy(tmpDesiredTarget).add(tmpOffset);
  }

  const posRate = ctx.inChatMode ? 5.5 : 9.0;
  const tgtRate = ctx.inChatMode ? 6.5 : 11.0;
  ctx.camPosSmooth.lerp(tmpDesiredPos, 1.0 - Math.exp(-posRate * dt));
  ctx.camTargetSmooth.lerp(tmpDesiredTarget, 1.0 - Math.exp(-tgtRate * dt));

  camera.position.copy(ctx.camPosSmooth);
  camera.lookAt(ctx.camTargetSmooth);

  const targetFov = ctx.inChatMode ? 46 : 58 + beta * 8.0;
  if (Math.abs(camera.fov - targetFov) > 0.05) {
    camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1.0 - Math.exp(-5.0 * dt));
    camera.updateProjectionMatrix();
  }
}
