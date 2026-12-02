import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { stylizeModelBotW } from '../shaders/toonMaterial';
import { getSeabedHeight, ReefObstacle } from '../world/environment';
import { getWaveHeight } from '../world/oceanSurface';
import { SparkCave, SPARK_CAVE_X, SPARK_CAVE_Z } from '../world/sparkCave';
import { WormholeCave, WORMHOLE_CAVE_X, WORMHOLE_CAVE_Z } from '../world/wormholeCave';
import { OceanParticles } from '../world/particles';
import { YukiMood } from '../chat/yukiChat';

export interface NpcSealProfile {
  id: string;
  name: string;
  title: string;
  modelPath: string;
  startPos: THREE.Vector3;
  interactRadius: number;
}

export const OTTO_SEEHUND_PROFILE: NpcSealProfile = {
  id: 'otto_seehund',
  name: 'Otto',
  title: 'Seehund',
  modelPath: '/models/seehund_seal.glb',
  startPos: new THREE.Vector3(-5.2, -3.1, 2.0),
  interactRadius: 6.5,
};

export type SealConversationActivity = 'idle' | 'listening' | 'speaking';

/**
 * Autonomous wandering NPC seal (starting with Otto der Seehund!) that navigates the
 * ocean sanctuary along an organic randomized route, reacts warmly when Yuki swims close,
 * and smoothly aligns face-to-face with Yuki during two-seal relay dialogues.
 */
export class NpcSeal {
  public readonly profile: NpcSealProfile;
  public readonly group = new THREE.Group();
  public readonly position = new THREE.Vector3();
  public readonly velocity = new THREE.Vector3(1.2, 0, 1.5);
  public readonly forward = new THREE.Vector3(0, 0, 1);

  public inConversation = false;

  private bones = new Map<string, THREE.Bone>();
  private boneRestRot = new Map<string, THREE.Euler>();

  private yawAngle = 0.6;
  private pitchAngle = 0;
  private bankAngle = 0;
  private swimPhase = 1.4;
  private blinkTimer = 3.1;
  private blinkAmount = 0;
  private happySquintTimer = 0;
  private bubbleTimer = 0;

  // Randomized open-water roaming state
  private waypoint = new THREE.Vector3(10, -2.4, -20);
  private waypointTimer = 0;
  private wanderSeed = 42.7;

  // Conversation framing state
  private convAnchor = new THREE.Vector3();
  private convTargetYaw = 0;
  private convActivity: SealConversationActivity = 'idle';
  private convMood: YukiMood = 'neutral';

  constructor(profile: NpcSealProfile) {
    this.profile = profile;
    this.position.copy(profile.startPos);
    this.group.position.copy(this.position);
    this.group.rotation.order = 'YXZ';
    this.pickNextWaypoint();
  }

  public async load(loader: GLTFLoader): Promise<void> {
    const gltf = await loader.loadAsync(this.profile.modelPath);
    const root = gltf.scene;
    stylizeModelBotW(root, {
      outlineThickness: 0.014,
      inkColor: '#1f2836',
      rimStrength: 0.72,
      causticsScale: 0.65,
    });

    root.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const b = obj as THREE.Bone;
        this.bones.set(b.name, b);
        this.boneRestRot.set(b.name, b.rotation.clone());
      }
    });

    this.group.add(root);
    this.group.rotation.y = this.yawAngle;
  }

  public distanceTo(pos: THREE.Vector3): number {
    return this.position.distanceTo(pos);
  }

  public isInteractableFrom(pos: THREE.Vector3): boolean {
    return this.distanceTo(pos) <= this.profile.interactRadius;
  }

  /**
   * Compute a cozy, wave-clear face-to-face meeting configuration for BOTH Yuki and Otto!
   * Returns target positions & yaw angles so both seals glide smoothly into a clean two-shot.
   */
  public computeMeetingPose(yukiPos: THREE.Vector3): {
    yukiTargetPos: THREE.Vector3;
    yukiTargetYaw: number;
    npcTargetPos: THREE.Vector3;
    npcTargetYaw: number;
  } {
    const mid = yukiPos.clone().add(this.position).multiplyScalar(0.5);
    const dx = this.position.x - yukiPos.x;
    const dz = this.position.z - yukiPos.z;
    let sep = Math.hypot(dx, dz);
    let dirX = sep > 0.05 ? dx / sep : 1;
    let dirZ = sep > 0.05 ? dz / sep : 0;

    // Comfortable face-to-face seal chat spacing (~2.95m nose-center to nose-center)
    const halfDist = 1.48;
    const yukiX = mid.x - dirX * halfDist;
    const yukiZ = mid.z - dirZ * halfDist;
    const npcX = mid.x + dirX * halfDist;
    const npcZ = mid.z + dirZ * halfDist;

    // Pick a clean shared depth safely below surface waves AND comfortably above seabed/kelp!
    const yukiFloor = getSeabedHeight(yukiX, yukiZ) + 1.85;
    const npcFloor = getSeabedHeight(npcX, npcZ) + 1.85;
    const minSafeY = Math.max(yukiFloor, npcFloor);

    let sharedY = mid.y;
    // Avoid waterline slicing either seal's face when starting chat near y = 0
    if (sharedY > -1.75) {
      sharedY = Math.max(minSafeY, -1.85);
    } else {
      sharedY = Math.max(minSafeY, sharedY);
    }
    // Keep safely below surface unless seabed itself is ultra-shallow
    sharedY = Math.min(sharedY, -1.30);
    if (sharedY < minSafeY) sharedY = minSafeY;

    const yukiTargetPos = new THREE.Vector3(yukiX, sharedY, yukiZ);
    const npcTargetPos = new THREE.Vector3(npcX, sharedY, npcZ);
    // Seal models face +Z in local space, so yaw = atan2(dx, dz) faces along (dx, dz)!
    const yukiTargetYaw = Math.atan2(dirX, dirZ);
    const npcTargetYaw = Math.atan2(-dirX, -dirZ);

    return { yukiTargetPos, yukiTargetYaw, npcTargetPos, npcTargetYaw };
  }

  public enterConversation(anchorPos: THREE.Vector3, targetYaw: number): void {
    this.inConversation = true;
    this.convAnchor.copy(anchorPos);
    this.convTargetYaw = targetYaw;
    this.convActivity = 'idle';
    this.convMood = 'happy';
    this.happySquintTimer = 0.55;
  }

  public exitConversation(): void {
    this.inConversation = false;
    this.convActivity = 'idle';
    this.convMood = 'neutral';
    this.pickNextWaypoint();
  }

  public setConversationActivity(activity: SealConversationActivity, mood: YukiMood = 'neutral'): void {
    this.convActivity = activity;
    if (mood !== this.convMood) {
      this.convMood = mood;
      if (mood === 'happy' || mood === 'excited') {
        this.happySquintTimer = 0.85;
      }
    }
  }

  /**
   * Diegetic seal-call reply! When Yuki barks (F), Otto hears it across the sanctuary,
   * emits a warm golden sonar reply ring toward Yuki, and gently curves over to visit!
   */
  public onYukiBark(barkPos: THREE.Vector3, particles: OceanParticles): void {
    if (this.inConversation) return;
    this.happySquintTimer = 0.65;
    const toYuki = barkPos.clone().sub(this.position);
    const dir = toYuki.lengthSq() > 0.01 ? toYuki.normalize() : this.forward.clone();
    particles.spawnSonarRing(this.position.clone().addScaledVector(dir, 1.0), dir, '#ffd978');

    // Gently steer Otto's next wandering waypoint toward Yuki's neighborhood so he swims over!
    const offsetAng = Math.random() * Math.PI * 2;
    const wx = barkPos.x + Math.cos(offsetAng) * 5.0;
    const wz = barkPos.z + Math.sin(offsetAng) * 5.0;
    const floorY = getSeabedHeight(wx, wz);
    if (floorY < -2.4) {
      const wy = Math.min(-1.2, Math.max(floorY + 1.8, barkPos.y));
      this.waypoint.set(wx, wy, wz);
      this.waypointTimer = 14.0;
    }
  }

  private pickNextWaypoint(): void {
    // Pick an organic open-water destination across the lagoon & wider island channels (r = 10..92m)
    for (let attempt = 0; attempt < 30; attempt++) {
      const ang = Math.random() * Math.PI * 2;
      const rad = 10 + Math.sqrt(Math.random()) * 82;
      const wx = Math.cos(ang) * rad;
      const wz = Math.sin(ang) * rad;
      const floorY = getSeabedHeight(wx, wz);
      if (floorY > -4.6) continue; // Stay clear of islands & ultra-shallow sandbars!
      if (Math.hypot(wx - SPARK_CAVE_X, wz - SPARK_CAVE_Z) < 27.5) continue; // Stay outside Spark Cave!
      if (Math.hypot(wx - WORMHOLE_CAVE_X, wz - WORMHOLE_CAVE_Z) < 26.5) continue; // Stay outside Wormhole Cave!
      if (Math.hypot(wx - this.position.x, wz - this.position.z) < 22) continue;

      const minDepth = Math.max(floorY + 2.2, -7.8);
      const maxDepth = -0.95;
      const wy = minDepth + Math.random() * Math.max(0.5, maxDepth - minDepth);
      this.waypoint.set(wx, wy, wz);
      this.waypointTimer = 13 + Math.random() * 14;
      return;
    }
    this.waypoint.set(6, -2.5, -14);
    this.waypointTimer = 12;
  }

  public update(
    dt: number,
    time: number,
    yukiPos: THREE.Vector3,
    particles: OceanParticles,
    obstacles: ReefObstacle[],
    sparkCave?: SparkCave,
    wormholeCave?: WormholeCave
  ): void {
    this.happySquintTimer = Math.max(0, this.happySquintTimer - dt);

    if (this.inConversation) {
      // Smoothly glide to conversation anchor & face Yuki!
      const bobY = Math.sin(time * 2.1 + 0.8) * 0.08;
      const desired = this.convAnchor.clone();
      desired.y += bobY;
      this.position.lerp(desired, 1.0 - Math.exp(-3.8 * dt));
      this.velocity.multiplyScalar(Math.exp(-5.0 * dt));

      let dyaw = this.convTargetYaw - this.yawAngle;
      while (dyaw > Math.PI) dyaw -= Math.PI * 2;
      while (dyaw < -Math.PI) dyaw += Math.PI * 2;
      this.yawAngle += dyaw * (1.0 - Math.exp(-4.8 * dt));
      this.bankAngle = THREE.MathUtils.lerp(this.bankAngle, 0, 1.0 - Math.exp(-5.0 * dt));
      this.pitchAngle = THREE.MathUtils.lerp(this.pitchAngle, -0.04, 1.0 - Math.exp(-5.0 * dt));

      this.group.position.copy(this.position);
      this.group.rotation.set(this.pitchAngle, this.yawAngle, this.bankAngle, 'YXZ');
      this.forward.set(0, 0, 1).applyEuler(this.group.rotation).normalize();
      this.animateSkeleton(dt, time, 0.4);
      return;
    }

    // Autonomous organic roaming!
    this.waypointTimer -= dt;
    const toWp = this.waypoint.clone().sub(this.position);
    const distWp = toWp.length();
    if (distWp < 4.5 || this.waypointTimer <= 0) {
      this.pickNextWaypoint();
    }

    // Desired cruise direction + gentle organic sinusoidal curving so his route feels natural
    const dir = toWp.lengthSq() > 0.01 ? toWp.normalize() : new THREE.Vector3(0, 0, 1);
    const perpX = -dir.z;
    const perpZ = dir.x;
    const wanderCurve = Math.sin(time * 0.42 + this.wanderSeed) * 0.34 + Math.cos(time * 0.19) * 0.18;
    dir.x += perpX * wanderCurve;
    dir.z += perpZ * wanderCurve;
    dir.y += Math.sin(time * 0.55 + this.wanderSeed) * 0.12;
    dir.normalize();

    // Gently slow down & become easy to approach when Yuki swims close!
    const distToYuki = this.position.distanceTo(yukiPos);
    const nearYuki = distToYuki < 11.5;
    const cruiseSpeed = nearYuki ? THREE.MathUtils.lerp(1.15, 3.2, Math.max(0, (distToYuki - 3.5) / 8.0)) : 3.45;
    const desiredVel = dir.multiplyScalar(cruiseSpeed);

    // Avoid shallow beaches & islands proactively by steering away from rising terrain ahead
    const lookX = this.position.x + dir.x * 6.5;
    const lookZ = this.position.z + dir.z * 6.5;
    const aheadFloor = getSeabedHeight(lookX, lookZ);
    if (aheadFloor > -2.8) {
      this.pickNextWaypoint();
      // Gently steer back toward open lagoon center
      const toCenter = new THREE.Vector3(-this.position.x, 0, -this.position.z).normalize();
      desiredVel.lerp(toCenter.multiplyScalar(3.2), 0.75);
    }

    // Softly keep inside wide playable sanctuary cruising radius
    const horizR = Math.hypot(this.position.x, this.position.z);
    if (horizR > 102) {
      const inward = new THREE.Vector3(-this.position.x, 0, -this.position.z).normalize();
      desiredVel.addScaledVector(inward, (horizR - 102) * 0.35);
    }

    this.velocity.lerp(desiredVel, 1.0 - Math.exp(-1.9 * dt));
    this.position.addScaledVector(this.velocity, dt);

    // Keep smoothly underwater & clear of seabed / coral obstacles
    const waveY = getWaveHeight(this.position.x, this.position.z, time);
    const maxY = waveY - 0.55;
    if (this.position.y > maxY) {
      this.position.y = THREE.MathUtils.lerp(this.position.y, maxY, 1.0 - Math.exp(-4.0 * dt));
      if (this.velocity.y > 0) this.velocity.y *= 0.4;
    }
    const minY = getSeabedHeight(this.position.x, this.position.z) + 1.25;
    if (this.position.y < minY) {
      this.position.y = minY;
      if (this.velocity.y < 0) this.velocity.y *= -0.2;
    }

    // Smooth obstacle push-out (corals, boulders, and gentle personal space from Yuki)
    const selfRad = 0.95;
    for (let i = 0; i < obstacles.length; i++) {
      const ob = obstacles[i];
      const ox = this.position.x - ob.pos.x;
      const oy = this.position.y - ob.pos.y;
      const oz = this.position.z - ob.pos.z;
      const minD = ob.radius + selfRad;
      const d2 = ox * ox + oy * oy + oz * oz;
      if (d2 < minD * minD && d2 > 1e-5) {
        const d = Math.sqrt(d2);
        const pen = minD - d;
        this.position.x += (ox / d) * pen;
        this.position.y += Math.max(0, oy / d) * pen;
        this.position.z += (oz / d) * pen;
      }
    }

    if (sparkCave) {
      sparkCave.resolveNpcCollision(this.position);
    }
    if (wormholeCave) {
      wormholeCave.resolveNpcCollision(this.position);
    }

    // Don't overlap Yuki's round body!
    const ydx = this.position.x - yukiPos.x;
    const ydy = this.position.y - yukiPos.y;
    const ydz = this.position.z - yukiPos.z;
    const yd2 = ydx * ydx + ydy * ydy + ydz * ydz;
    const minYukiSep = 2.35;
    if (yd2 < minYukiSep * minYukiSep && yd2 > 1e-4) {
      const yd = Math.sqrt(yd2);
      const push = (minYukiSep - yd) * 0.6;
      this.position.x += (ydx / yd) * push;
      this.position.z += (ydz / yd) * push;
    }

    // Smooth orientation along swim velocity
    const speed = this.velocity.length();
    const horizSpeed = Math.hypot(this.velocity.x, this.velocity.z);
    if (speed > 0.25) {
      const targetYaw = Math.atan2(this.velocity.x, this.velocity.z);
      let dyaw = targetYaw - this.yawAngle;
      while (dyaw > Math.PI) dyaw -= Math.PI * 2;
      while (dyaw < -Math.PI) dyaw += Math.PI * 2;
      this.yawAngle += dyaw * (1.0 - Math.exp(-3.4 * dt));

      const targetBank = THREE.MathUtils.clamp(-dyaw * 0.9, -0.45, 0.45);
      this.bankAngle = THREE.MathUtils.lerp(this.bankAngle, targetBank, 1.0 - Math.exp(-4.5 * dt));

      const targetPitch = -Math.atan2(this.velocity.y, Math.max(horizSpeed, 0.8));
      this.pitchAngle = THREE.MathUtils.lerp(
        this.pitchAngle,
        THREE.MathUtils.clamp(targetPitch, -0.55, 0.55),
        1.0 - Math.exp(-4.5 * dt)
      );
    }

    this.group.position.copy(this.position);
    this.group.rotation.set(this.pitchAngle, this.yawAngle, this.bankAngle, 'YXZ');
    this.forward.set(0, 0, 1).applyEuler(this.group.rotation).normalize();

    // Subtle trailing swim bubbles
    this.bubbleTimer -= dt;
    if (speed > 1.3 && this.bubbleTimer <= 0) {
      this.bubbleTimer = 0.24 + Math.random() * 0.14;
      const tailPos = this.position.clone().addScaledVector(this.forward, -1.15);
      particles.spawnBubble(
        tailPos,
        new THREE.Vector3((Math.random() - 0.5) * 0.25, 0.95, (Math.random() - 0.5) * 0.25),
        0.055 + Math.random() * 0.045,
        1.8 + Math.random() * 0.7
      );
    }

    this.animateSkeleton(dt, time, speed, nearYuki);
  }

  private animateSkeleton(dt: number, time: number, speed: number, nearYuki = false): void {
    const speedNorm = THREE.MathUtils.clamp(speed / 5.0, 0.0, 1.3);
    const freq = this.inConversation ? 2.6 : 2.8 + speedNorm * 3.0;
    this.swimPhase += dt * freq;

    const amp = this.inConversation ? 0.06 : 0.08 + speedNorm * 0.16;
    const ph = this.swimPhase;

    const setRot = (name: string, rx: number, ry: number, rz: number) => {
      const b = this.bones.get(name);
      const rest = this.boneRestRot.get(name);
      if (!b || !rest) return;
      b.rotation.set(rest.x + rx, rest.y + ry, rest.z + rz);
    };

    let headRx = -this.pitchAngle * 0.14 + (this.happySquintTimer > 0 ? -0.15 : 0);
    let headRy = -this.bankAngle * 0.38;
    let headRz = 0;
    let extraFlip = nearYuki ? 0.18 : 0.0;

    if (this.inConversation) {
      if (this.convActivity === 'speaking') {
        // Enthusiastic animated German Seehund talking nods & friendly flipper gestures!
        headRx = Math.sin(time * 6.8) * 0.10 - 0.04;
        headRy = Math.sin(time * 2.6) * 0.16;
        headRz = Math.sin(time * 3.0) * 0.09;
        extraFlip = 0.28;
      } else if (this.convActivity === 'listening') {
        // Attentive head-tilt listening closely to Yuki's English!
        headRz = 0.20 + Math.sin(time * 1.8) * 0.05;
        headRx = -0.06 + Math.sin(time * 1.4) * 0.04;
        headRy = Math.sin(time * 1.1) * 0.08;
      } else {
        headRx = Math.sin(time * 1.6) * 0.04 - 0.03;
        headRy = Math.sin(time * 1.0) * 0.08;
      }
      if (this.convMood === 'curious') headRz += 0.14;
    }

    setRot('chest', Math.sin(ph) * 0.025 * speedNorm, Math.sin(ph - 0.3) * amp * 0.25, 0);
    setRot('neck', -this.pitchAngle * 0.16 + Math.sin(time * 1.8) * 0.03, -this.bankAngle * 0.3 + headRy * 0.35, headRz * 0.35);
    setRot('head', headRx, headRy, headRz);

    setRot('spine1', Math.sin(ph - 0.9) * amp * 0.20, Math.sin(ph - 1.0) * amp * 0.68, 0);
    setRot('spine2', Math.sin(ph - 1.7) * amp * 0.25, Math.sin(ph - 1.8) * amp * 0.90, 0);
    setRot('tailBase', Math.sin(ph - 2.4) * amp * 0.22, Math.sin(ph - 2.5) * amp * 1.08, 0);

    const hindSweep = Math.sin(ph - 3.0) * (0.20 + speedNorm * 0.26);
    setRot('leftHindFlipper', 0.07 * Math.cos(ph - 2.6), hindSweep + 0.10, 0);
    setRot('rightHindFlipper', 0.07 * Math.cos(ph - 2.6), hindSweep - 0.10, 0);

    const stroke = Math.sin(ph * (this.convActivity === 'speaking' ? 1.85 : 0.85)) * (0.20 + speedNorm * 0.16 + extraFlip);
    const flap = Math.cos(ph * (this.convActivity === 'speaking' ? 1.85 : 0.85)) * (0.14 + speedNorm * 0.12 + extraFlip * 0.75);
    setRot('leftFlipper1', flap * 0.4, -stroke * 0.65, -flap - this.bankAngle * 0.22);
    setRot('leftFlipper2', 0, -stroke * 0.45, -flap * 0.55);
    setRot('rightFlipper1', flap * 0.4, stroke * 0.65, flap - this.bankAngle * 0.22);
    setRot('rightFlipper2', 0, stroke * 0.45, flap * 0.55);

    this.blinkTimer -= dt;
    if (this.blinkTimer <= 0) {
      this.blinkTimer = 2.4 + Math.random() * 3.8;
      this.blinkAmount = 1.0;
    }
    if (this.blinkAmount > 0) {
      this.blinkAmount = Math.max(0, this.blinkAmount - dt * 5.6);
    }
    const blinkClose = Math.sin(this.blinkAmount * Math.PI);
    const happyClose = this.happySquintTimer > 0 ? 0.82 : 0.0;
    const lidRot = Math.max(blinkClose, happyClose) * 1.08;
    setRot('eyelidL', lidRot, 0, 0);
    setRot('eyelidR', lidRot, 0, 0);
  }
}
