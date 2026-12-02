import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { stylizeModelBotW } from '../shaders/toonMaterial';
import { getWaveHeight } from '../world/oceanSurface';
import { getSeabedHeight, BubbleGeyser, ReefObstacle } from '../world/environment';
import { OceanBorders } from '../world/oceanBorders';
import { SparkCave } from '../world/sparkCave';
import { WormholeCave } from '../world/wormholeCave';
import { OceanParticles } from '../world/particles';
import { YukiMood } from '../chat/yukiChat';
import { RelativisticPhysicsEngine, ObserverRelativityMetrics, C_LIGHT } from '../space/relativityPhysics';

export interface YukiCallbacks {
  onBark: (pos: THREE.Vector3) => void;
  onSplashBreach: (pos: THREE.Vector3) => void;
  onSplashDive: (pos: THREE.Vector3) => void;
  onDashStart: () => void;
}

export class YukiController {
  public readonly group = new THREE.Group();
  public readonly position = new THREE.Vector3(0, -4.4, 12);
  public readonly velocity = new THREE.Vector3(0, 0, -2);
  public readonly forward = new THREE.Vector3(0, 0, -1);

  public stamina = 1.0;
  public staminaExhausted = false;
  public isDashing = false;
  public isAirborne = false;
  public currentSpeed = 0;

  // Camera orbit spherical state
  public camYaw = 0.0; // Looking toward -Z initially
  public camPitch = 0.16; // Gently looking down at Yuki and the sunlit reef ahead!
  public camDistance = 7.4;
  public invertY = false;
  public sensitivity = 1.0;

  private readonly camPosSmooth = new THREE.Vector3(0, -2.5, 16);
  private readonly camTargetSmooth = new THREE.Vector3(0, -4.0, 6);

  private modelRoot: THREE.Object3D | null = null;
  private spaceModelRoot: THREE.Object3D | null = null;
  private oceanBones = new Map<string, THREE.Bone>();
  private oceanBoneRestRot = new Map<string, THREE.Euler>();
  private spaceBones = new Map<string, THREE.Bone>();
  private spaceBoneRestRot = new Map<string, THREE.Euler>();
  private bones = new Map<string, THREE.Bone>();
  private boneRestRot = new Map<string, THREE.Euler>();

  // Relativistic Space Mode state (exact 4-velocity u = gamma * beta so |v| < c strictly!)
  public inSpaceMode = false;
  public geodesicFreeFall = false;
  public spaceThrustLevel = 0;
  public readonly fourVelSpatial = new THREE.Vector3(0, 0, 0); // u = gamma * (v / c)
  private thrusterGlowMat: THREE.MeshStandardMaterial | null = null;

  private keys = new Set<string>();
  private rightMouseDown = false;
  private leftMouseDown = false;
  private lastMouseX = 0;
  private lastMouseY = 0;
  private pointerLocked = false;
  private activeControl = false;

  // Animation & playful state timers
  private swimPhase = 0;
  private smoothedSwimFreq = 3.5;
  private bankAngle = 0;
  private pitchAngle = 0;
  private yawAngle = Math.PI; // Facing -Z (since Yuki model faces +Z!)
  private barrelRollTimer = 0;
  private blinkTimer = 2.6;
  private blinkAmount = 0;
  private happySquintTimer = 0;
  private barkCooldown = 0;
  private bubbleTimer = 0;
  private dashAudioCooldown = 0;
  private wasUnderWater = true;

  // Cinematic portrait chat & two-seal encounter mode state!
  public inChatMode = false;
  private chatActivity: 'idle' | 'thinking' | 'speaking' | 'listening' = 'idle';
  private chatMood: YukiMood = 'neutral';
  private savedOrbit = { yaw: 0, pitch: 0.16, dist: 7.4 };
  private encounterPartnerPos: THREE.Vector3 | null = null;
  private encounterAnchorPos: THREE.Vector3 | null = null;
  private encounterTargetYaw: number | null = null;
  private encounterCamSide = 1;
  private fixedChatCamPos: THREE.Vector3 | null = null;
  private fixedChatCamTarget: THREE.Vector3 | null = null;
  private recentEvent = '';
  private recentEventTimer = 0;

  private callbacks: YukiCallbacks;

  constructor(callbacks: YukiCallbacks) {
    this.callbacks = callbacks;
    this.group.position.copy(this.position);
    this.bindInputListeners();
  }

  public setControlActive(active: boolean): void {
    this.activeControl = active;
    if (!active) {
      this.keys.clear();
      this.rightMouseDown = false;
      this.leftMouseDown = false;
    }
  }

  public isPointerLocked(): boolean {
    return this.pointerLocked;
  }

  public async load(loader: GLTFLoader): Promise<void> {
    const [oceanGltf, spaceGltf] = await Promise.all([
      loader.loadAsync('/models/yuki_seal.glb'),
      loader.loadAsync('/models/yuki_spacesuit.glb'),
    ]);

    // 1. Ocean Sanctuary Model (BotW anime cel-shaded Yuki!)
    this.modelRoot = oceanGltf.scene;
    stylizeModelBotW(this.modelRoot, {
      outlineThickness: 0.014,
      inkColor: '#1a3052',
      rimStrength: 0.78,
      causticsScale: 0.65,
    });

    this.modelRoot.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const b = obj as THREE.Bone;
        this.oceanBones.set(b.name, b);
        this.oceanBoneRestRot.set(b.name, b.rotation.clone());
      }
    });
    this.group.add(this.modelRoot);

    // 2. Relativistic Space Level Model (Yuki inside her pressurized EVA Spacesuit!)
    this.spaceModelRoot = spaceGltf.scene;
    this.spaceModelRoot.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const b = obj as THREE.Bone;
        this.spaceBones.set(b.name, b);
        this.spaceBoneRestRot.set(b.name, b.rotation.clone());
      } else if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.frustumCulled = false;
        mesh.castShadow = false;
        mesh.receiveShadow = false;
        const m = mesh.material as THREE.MeshStandardMaterial;
        if (m) {
          if (m.map) m.map.colorSpace = THREE.SRGBColorSpace;
          m.fog = false;
          if (m.name === 'helmet_glass') {
            // Crystal-clear refractive-look EVA bubble visor so Yuki's round face & blinking eyes shine clearly!
            mesh.material = new THREE.MeshPhysicalMaterial({
              name: 'helmet_glass',
              color: new THREE.Color('#c8ecff'),
              emissive: new THREE.Color('#2c6294'),
              emissiveIntensity: 0.16,
              roughness: 0.06,
              metalness: 0.08,
              transparent: true,
              opacity: 0.24,
              depthWrite: false,
              clearcoat: 1.0,
              clearcoatRoughness: 0.05,
              side: THREE.FrontSide,
            });
            mesh.renderOrder = 6;
          } else if (m.name === 'suit_thruster_glow') {
            m.emissive = new THREE.Color('#42d4ff');
            m.emissiveIntensity = 2.1;
            this.thrusterGlowMat = m;
          } else if (m.name === 'yuki_coat') {
            // Subtle warm helmet-interior glow so Yuki's cute face is always clearly illuminated in deep space!
            m.emissive = new THREE.Color('#3b465c');
            m.emissiveIntensity = 0.34;
          } else if (m.name === 'suit_gold') {
            m.emissive = new THREE.Color('#422e0e');
            m.emissiveIntensity = 0.22;
          }
        }
      }
    });
    this.spaceModelRoot.visible = false;
    this.group.add(this.spaceModelRoot);

    this.bones = this.oceanBones;
    this.boneRestRot = this.oceanBoneRestRot;

    this.group.rotation.order = 'YXZ';
    this.group.rotation.y = this.yawAngle;
  }

  /**
   * Seamlessly switch Yuki between Ocean Sanctuary swimming mode and Relativistic Space EVA Spacesuit mode!
   */
  public setSpaceMode(inSpace: boolean, spawnPos?: THREE.Vector3, spawnYaw?: number): void {
    this.inSpaceMode = inSpace;
    this.isDashing = false;
    this.isAirborne = false;
    this.geodesicFreeFall = false;
    this.spaceThrustLevel = 0;
    this.fourVelSpatial.set(0, 0, 0);
    this.velocity.set(0, 0, 0);
    this.currentSpeed = 0;

    if (this.modelRoot) this.modelRoot.visible = !inSpace;
    if (this.spaceModelRoot) this.spaceModelRoot.visible = inSpace;
    this.bones = inSpace ? this.spaceBones : this.oceanBones;
    this.boneRestRot = inSpace ? this.spaceBoneRestRot : this.oceanBoneRestRot;

    if (spawnPos) {
      this.position.copy(spawnPos);
      this.group.position.copy(spawnPos);
    }
    if (spawnYaw !== undefined) {
      this.yawAngle = spawnYaw;
      this.camYaw = spawnYaw - Math.PI;
      this.camPitch = inSpace ? 0.14 : 0.16;
    }
    this.bankAngle = 0;
    this.pitchAngle = 0;
    this.group.rotation.set(0, this.yawAngle, 0, 'YXZ');
    this.forward.set(0, 0, 1).applyEuler(this.group.rotation).normalize();

    // Snap camera smoothly behind Yuki immediately on portal transition
    const offset = new THREE.Vector3(
      Math.sin(this.camYaw) * Math.cos(this.camPitch),
      Math.sin(this.camPitch),
      Math.cos(this.camYaw) * Math.cos(this.camPitch)
    ).multiplyScalar(this.camDistance);
    this.camTargetSmooth.copy(this.position).add(new THREE.Vector3(0, 0.55, 0)).addScaledVector(this.forward, 1.35);
    this.camPosSmooth.copy(this.camTargetSmooth).add(offset);
  }

  private bindInputListeners(): void {
    window.addEventListener('keydown', (e) => {
      if (!this.activeControl) return;
      const code = e.code;
      this.keys.add(code);
      if (code === 'Space' || code === 'ArrowUp' || code === 'ArrowDown' || code === 'ArrowLeft' || code === 'ArrowRight') {
        e.preventDefault();
      }
      if (code === 'KeyF' && this.barkCooldown <= 0) {
        this.triggerBark();
      }
      if (code === 'KeyR' && this.barrelRollTimer <= 0) {
        this.barrelRollTimer = 0.75;
      }
      if (code === 'KeyG' && this.inSpaceMode) {
        this.geodesicFreeFall = !this.geodesicFreeFall;
      }
    });

    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.code);
    });

    window.addEventListener('blur', () => {
      this.keys.clear();
      this.rightMouseDown = false;
      this.leftMouseDown = false;
    });

    document.addEventListener('pointerlockchange', () => {
      this.pointerLocked = document.pointerLockElement !== null;
    });

    window.addEventListener('mousedown', (e) => {
      if (!this.activeControl) return;
      if ((e.target as HTMLElement)?.closest('#hud-root')) return;
      if (e.button === 0) {
        this.leftMouseDown = true;
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
        document.body.classList.add('orbit-dragging');
      } else if (e.button === 2) {
        this.rightMouseDown = true;
      }
    });

    window.addEventListener('mouseup', (e) => {
      if (e.button === 0) {
        this.leftMouseDown = false;
        document.body.classList.remove('orbit-dragging');
      }
      if (e.button === 2) this.rightMouseDown = false;
    });

    window.addEventListener('contextmenu', (e) => {
      if (this.activeControl) e.preventDefault();
    });

    window.addEventListener('mousemove', (e) => {
      if (!this.activeControl) return;
      let dx = 0;
      let dy = 0;
      if (this.pointerLocked) {
        dx = e.movementX;
        dy = e.movementY;
      } else if (this.leftMouseDown) {
        dx = e.clientX - this.lastMouseX;
        dy = e.clientY - this.lastMouseY;
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
      } else {
        return;
      }
      const sens = 0.0028 * this.sensitivity;
      this.camYaw -= dx * sens;
      const ySign = this.invertY ? -1 : 1;
      this.camPitch = THREE.MathUtils.clamp(this.camPitch + dy * sens * ySign, -0.88, 1.15);
    });

    window.addEventListener(
      'wheel',
      (e) => {
        if (!this.activeControl) return;
        this.camDistance = THREE.MathUtils.clamp(this.camDistance + e.deltaY * 0.004, 4.2, 13.5);
      },
      { passive: true }
    );
  }

  public triggerBark(): void {
    this.barkCooldown = 0.65;
    this.happySquintTimer = 0.52;
    this.recordEvent(
      this.inSpaceMode
        ? 'You just gave a cheerful seal bark inside your pressurized spacesuit helmet and broadcast a light-speed radio pulse across curved spacetime!'
        : 'You just gave a cheerful seal bark that echoed through the water!'
    );
    this.callbacks.onBark(this.position.clone());
  }

  public recordEvent(desc: string): void {
    this.recentEvent = desc;
    this.recentEventTimer = 22.0;
  }

  public getRecentEvent(): string | undefined {
    return this.recentEventTimer > 0 && this.recentEvent ? this.recentEvent : undefined;
  }

  public enterChatMode(): void {
    if (this.inChatMode) return;
    this.inChatMode = true;
    this.encounterPartnerPos = null;
    this.encounterAnchorPos = null;
    this.encounterTargetYaw = null;
    this.fixedChatCamPos = null;
    this.fixedChatCamTarget = null;
    this.chatActivity = 'idle';
    this.chatMood = 'neutral';
    // Save player's exact third-person orbit so closing chat returns right back!
    this.savedOrbit = {
      yaw: this.camYaw,
      pitch: this.camPitch,
      dist: this.camDistance,
    };
    this.keys.clear();
    this.rightMouseDown = false;
    this.leftMouseDown = false;
    if (document.pointerLockElement) {
      document.exitPointerLock();
    }
    this.happySquintTimer = 0.38;
  }

  /**
   * Enter a two-seal face-to-face encounter (e.g. Yuki talking to Otto der Seehund!),
   * gliding Yuki to her meeting spot and smoothly framing BOTH seals together on screen.
   */
  public enterSealEncounter(
    yukiAnchorPos: THREE.Vector3,
    yukiTargetYaw: number,
    partnerLivePos: THREE.Vector3,
    currentCamPos: THREE.Vector3
  ): void {
    this.enterChatMode();
    this.encounterAnchorPos = yukiAnchorPos.clone();
    this.encounterTargetYaw = yukiTargetYaw;
    this.encounterPartnerPos = partnerLivePos;

    // Pick whichever side of the Yuki <-> Partner axis has open deeper water (never backing into an uphill cliff!)
    const ax = partnerLivePos.x - yukiAnchorPos.x;
    const az = partnerLivePos.z - yukiAnchorPos.z;
    const aLen = Math.max(Math.hypot(ax, az), 0.001);
    const nx = -az / aLen;
    const nz = ax / aLen;
    const midX = (partnerLivePos.x + yukiAnchorPos.x) * 0.5;
    const midZ = (partnerLivePos.z + yukiAnchorPos.z) * 0.5;

    const testDist = 5.4;
    const floorPlus = getSeabedHeight(midX + nx * testDist, midZ + nz * testDist);
    const floorMinus = getSeabedHeight(midX - nx * testDist, midZ - nz * testDist);
    const clearPlus = yukiAnchorPos.y - floorPlus;
    const clearMinus = yukiAnchorPos.y - floorMinus;

    if (clearPlus < 1.3 && clearMinus > clearPlus + 0.5) {
      this.encounterCamSide = -1;
    } else if (clearMinus < 1.3 && clearPlus > clearMinus + 0.5) {
      this.encounterCamSide = 1;
    } else {
      const camRelX = currentCamPos.x - midX;
      const camRelZ = currentCamPos.z - midZ;
      this.encounterCamSide = nx * camRelX + nz * camRelZ >= 0 ? 1 : -1;
    }
  }

  /**
   * Enter a fixed-framing object chat (e.g. Yuki floating at the cave pool surface chatting
   * with the dry NVIDIA DGX Spark perched atop its stone pedestal!).
   */
  public enterObjectChat(
    yukiAnchorPos: THREE.Vector3,
    yukiTargetYaw: number,
    camPos: THREE.Vector3,
    camTarget: THREE.Vector3
  ): void {
    this.enterChatMode();
    this.encounterAnchorPos = yukiAnchorPos.clone();
    this.encounterTargetYaw = yukiTargetYaw;
    this.fixedChatCamPos = camPos.clone();
    this.fixedChatCamTarget = camTarget.clone();
  }

  public exitChatMode(): void {
    if (!this.inChatMode) return;
    this.inChatMode = false;
    this.encounterPartnerPos = null;
    this.encounterAnchorPos = null;
    this.encounterTargetYaw = null;
    this.fixedChatCamPos = null;
    this.fixedChatCamTarget = null;
    this.chatActivity = 'idle';
    this.chatMood = 'neutral';
    this.camYaw = this.savedOrbit.yaw;
    this.camPitch = this.savedOrbit.pitch;
    this.camDistance = this.savedOrbit.dist;
  }

  public setChatActivity(activity: 'idle' | 'thinking' | 'speaking' | 'listening', mood: YukiMood = 'neutral'): void {
    this.chatActivity = activity;
    if (mood !== this.chatMood) {
      this.chatMood = mood;
      if (mood === 'happy' || mood === 'excited') {
        this.happySquintTimer = 0.85;
      }
      if (mood === 'playful' && this.barrelRollTimer <= 0) {
        this.barrelRollTimer = 0.75;
      }
    }
  }

  public update(
    dt: number,
    time: number,
    camera: THREE.PerspectiveCamera,
    particles: OceanParticles,
    geysers: BubbleGeyser[],
    obstacles: ReefObstacle[] = [],
    borders?: OceanBorders,
    sparkCave?: SparkCave,
    wormholeCave?: WormholeCave
  ): void {
    this.barkCooldown = Math.max(0, this.barkCooldown - dt);
    this.dashAudioCooldown = Math.max(0, this.dashAudioCooldown - dt);
    this.happySquintTimer = Math.max(0, this.happySquintTimer - dt);
    this.recentEventTimer = Math.max(0, this.recentEventTimer - dt);
    if (this.barrelRollTimer > 0) {
      this.barrelRollTimer = Math.max(0, this.barrelRollTimer - dt);
    }

    const waveY = getWaveHeight(this.position.x, this.position.z, time);
    const seabedY = getSeabedHeight(this.position.x, this.position.z);
    const underWater = this.position.y <= waveY + 0.12;

    // Detect ocean surface crossing for exhilarating splashes!
    if (this.wasUnderWater && !underWater && this.velocity.y > 1.8) {
      particles.spawnSplashBurst(this.position, Math.min(1.6, 0.75 + this.velocity.y * 0.12));
      this.recordEvent('You just leaped right out of the turquoise waves in an exhilarating breach!');
      this.callbacks.onSplashBreach(this.position.clone());
    } else if (!this.wasUnderWater && underWater && this.velocity.y < -1.8) {
      particles.spawnSplashBurst(this.position, Math.min(1.8, 0.8 + Math.abs(this.velocity.y) * 0.11));
      this.recordEvent('You just plunged back underwater with a big splash!');
      this.callbacks.onSplashDive(this.position.clone());
    }
    this.wasUnderWater = underWater;
    this.isAirborne = !underWater;

    // Gather movement input (or gentle idle scenic swimming / calm hover while chatting!)
    let moveFwd = 0;
    let moveRight = 0;
    let moveUp = 0;
    let wantDash = false;

    if (this.inChatMode) {
      // Gently hover calmly in place (or glide to meet another seal face-to-face!)
      this.isDashing = false;
      this.velocity.multiplyScalar(Math.exp(-5.0 * dt));

      if (this.encounterAnchorPos && this.encounterTargetYaw !== null) {
        const desiredPos = this.encounterAnchorPos.clone();
        desiredPos.y += Math.sin(time * 2.0) * 0.08;
        this.position.lerp(desiredPos, 1.0 - Math.exp(-3.8 * dt));

        let dyaw = this.encounterTargetYaw - this.yawAngle;
        while (dyaw > Math.PI) dyaw -= Math.PI * 2;
        while (dyaw < -Math.PI) dyaw += Math.PI * 2;
        this.yawAngle += dyaw * (1.0 - Math.exp(-5.0 * dt));
      } else {
        if (!underWater) {
          // Settle gently back onto the surface waves if chat started mid-breach!
          this.velocity.y -= 11.0 * dt;
        } else {
          // Avoid the waterline slicing right across Yuki's portrait face when starting chat near y = 0!
          if (this.position.y > -1.75 && this.position.y < 0.35) {
            this.velocity.y += (-1.85 - this.position.y) * 3.2 * dt;
          } else {
            this.velocity.y += Math.sin(time * 2.0) * 0.18 * dt;
          }
        }
        this.position.addScaledVector(this.velocity, dt);
      }

      const safeFloor = getSeabedHeight(this.position.x, this.position.z) + 1.05;
      if (this.position.y < safeFloor) this.position.y = safeFloor;

      // Level Yuki horizontally & softly tilt nose slightly up when gazing at the dry DGX Spark!
      this.bankAngle = THREE.MathUtils.lerp(this.bankAngle, 0, 1.0 - Math.exp(-5.0 * dt));
      const desiredPitch = this.fixedChatCamPos ? -0.22 : -0.05;
      this.pitchAngle = THREE.MathUtils.lerp(this.pitchAngle, desiredPitch, 1.0 - Math.exp(-5.0 * dt));
      const rollSpin = this.barrelRollTimer > 0 ? Math.sin((1.0 - this.barrelRollTimer / 0.75) * Math.PI * 0.5) * Math.PI * 2 : 0;

      this.currentSpeed = this.velocity.length();
      this.group.position.copy(this.position);
      this.group.rotation.set(this.pitchAngle, this.yawAngle, this.bankAngle + rollSpin, 'YXZ');
      this.forward.set(0, 0, 1).applyEuler(this.group.rotation).normalize();

      this.animateSkeleton(dt, time);
      this.updateCamera(dt, camera, sparkCave, wormholeCave);
      return;
    }

    if (this.activeControl) {
      if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) moveFwd += 1;
      if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) moveFwd -= 1;
      if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) moveRight += 1;
      if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) moveRight -= 1;
      if (this.keys.has('Space') || this.keys.has('KeyQ')) moveUp += 1;
      if (this.keys.has('KeyC') || this.keys.has('ControlLeft') || this.keys.has('ControlRight')) moveUp -= 1;
      wantDash = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') || this.rightMouseDown;
    } else {
      // Gentle scenic figure-eight showcase orbit on title screen!
      this.camYaw = Math.sin(time * 0.16) * 0.35;
      this.camPitch = 0.14 + Math.sin(time * 0.25) * 0.04;
      moveFwd = 0.42;
      moveRight = Math.sin(time * 0.4) * 0.22;
      moveUp = Math.sin(time * 0.55) * 0.15;
    }

    // Stamina & Hydro-Dash logic with clean exhaustion hysteresis (zero shaking when holding Shift at 0 stamina!)
    const hasMove = Math.abs(moveFwd) + Math.abs(moveRight) + Math.abs(moveUp) > 0.05;
    if (this.staminaExhausted) {
      // Stay smoothly at normal cruise speed until either the player releases Shift after 25% recovery, or stamina refills!
      if ((!wantDash && this.stamina >= 0.25) || this.stamina >= 0.98) {
        this.staminaExhausted = false;
      }
    }

    const canDash = wantDash && !this.staminaExhausted && this.stamina > 0.005 && underWater && hasMove;
    if (canDash) {
      if (!this.isDashing && this.dashAudioCooldown <= 0) {
        this.callbacks.onDashStart();
        this.dashAudioCooldown = 0.55;
      }
      this.isDashing = true;
      this.stamina = Math.max(0, this.stamina - dt * 0.32);
      if (this.stamina <= 0.005) {
        this.stamina = 0;
        this.isDashing = false;
        this.staminaExhausted = true;
      }
    } else {
      this.isDashing = false;
      this.stamina = Math.min(1, this.stamina + dt * (underWater ? 0.26 : 0.42));
    }

    // Camera-relative 3D swimming direction!
    const camFwd = new THREE.Vector3(
      -Math.sin(this.camYaw) * Math.cos(this.camPitch),
      -Math.sin(this.camPitch),
      -Math.cos(this.camYaw) * Math.cos(this.camPitch)
    ).normalize();
    const camRight = new THREE.Vector3(Math.cos(this.camYaw), 0, -Math.sin(this.camYaw)).normalize();

    const wishDir = new THREE.Vector3();
    wishDir.addScaledVector(camFwd, moveFwd);
    wishDir.addScaledVector(camRight, moveRight);
    wishDir.y += moveUp * 0.92;
    if (wishDir.lengthSq() > 0.0001) {
      wishDir.normalize();
    }

    if (underWater) {
      const targetSpeed = this.isDashing ? 16.5 : hasMove ? 9.4 : 0.0;
      const targetVel = wishDir.clone().multiplyScalar(targetSpeed);

      // Thermal bubble geyser exhilarating updraft boost!
      for (const g of geysers) {
        const dx = this.position.x - g.pos.x;
        const dz = this.position.z - g.pos.z;
        if (dx * dx + dz * dz < g.radius * g.radius && this.position.y > g.pos.y - 0.5) {
          targetVel.y += 14.5;
        }
      }

      // Surface breach jump boost when pressing Space right near the waves!
      if (this.activeControl && this.keys.has('Space') && this.position.y > waveY - 1.6) {
        targetVel.y = Math.max(targetVel.y, this.isDashing ? 14.8 : 11.4);
      }

      // Smooth responsive aquatic acceleration & natural water drag
      const accel = hasMove ? (this.isDashing ? 5.6 : 4.2) : 2.3;
      this.velocity.lerp(targetVel, 1.0 - Math.exp(-accel * dt));

      // Gentle buoyant idle bobbing when resting
      if (!hasMove) {
        this.velocity.y += Math.sin(time * 2.1) * 0.35 * dt;
      }
    } else {
      // Airborne parabolic arc during joyful ocean breach!
      this.velocity.y -= 17.5 * dt;
      // Gentle mid-air directional steering
      this.velocity.x += wishDir.x * 2.8 * dt;
      this.velocity.z += wishDir.z * 2.8 * dt;
    }

    // Integrate position & let natural swirling ocean jet-stream currents guide Yuki smoothly back
    // along the sanctuary reef perimeter (zero invisible walls!)
    this.position.addScaledVector(this.velocity, dt);
    if (borders) {
      const cur = borders.applyBoundaryCurrent(this.position, this.velocity, dt, particles);
      if (cur.inCurrent && cur.strength > 0.35 && this.recentEventTimer <= 18) {
        this.recordEvent('You are riding the swirling outer ocean current along the sea-stack reef rim!');
      }
    }

    // Gentle seabed & sandy island beach glide collision!
    // If Yuki slides onto a sloping island beach above waterline, smoothly slide back down into the waves!
    const groundY = getSeabedHeight(this.position.x, this.position.z);
    const minY = groundY + 0.85;
    if (this.position.y < minY) {
      this.position.y = minY;
      if (this.velocity.y < 0) this.velocity.y *= -0.15;
      if (groundY > -0.35) {
        // Compute downhill beach gradient so Yuki playfully belly-slides back toward the water!
        const eps = 0.6;
        const gx = getSeabedHeight(this.position.x + eps, this.position.z) - getSeabedHeight(this.position.x - eps, this.position.z);
        const gz = getSeabedHeight(this.position.x, this.position.z + eps) - getSeabedHeight(this.position.x, this.position.z - eps);
        const gl = Math.hypot(gx, gz);
        if (gl > 1e-4) {
          this.velocity.x -= (gx / gl) * 11.5 * dt;
          this.velocity.z -= (gz / gl) * 11.5 * dt;
        }
      }
    }

    // Smooth slide-around collision with coral formations & reef boulders!
    const yukiRad = 0.88;
    for (let i = 0; i < obstacles.length; i++) {
      const ob = obstacles[i];
      const dx = this.position.x - ob.pos.x;
      const dy = this.position.y - ob.pos.y;
      const dz = this.position.z - ob.pos.z;
      const minD = ob.radius + yukiRad;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < minD * minD && d2 > 1e-5) {
        const d = Math.sqrt(d2);
        const pen = minD - d;
        const nx = dx / d;
        const ny = Math.max(0.2, dy / d);
        const nz = dz / d;
        const nl = Math.hypot(nx, ny, nz);
        this.position.x += (nx / nl) * pen;
        this.position.y += (ny / nl) * pen;
        this.position.z += (nz / nl) * pen;
      }
    }

    // Keep Yuki smoothly guided around/inside BOTH the Secret Spark Grotto AND the Relativity Wormhole Cave!
    if (sparkCave) {
      sparkCave.resolveYukiCollision(this.position, this.velocity);
    }
    if (wormholeCave) {
      wormholeCave.resolveYukiCollision(this.position, this.velocity);
    }

    this.currentSpeed = this.velocity.length();

    // Smooth orientation aligning Yuki's +Z nose along velocity!
    const horizSpeed = Math.hypot(this.velocity.x, this.velocity.z);
    if (this.currentSpeed > 0.45) {
      const targetYaw = Math.atan2(this.velocity.x, this.velocity.z);
      // Shortest angular diff
      let dyaw = targetYaw - this.yawAngle;
      while (dyaw > Math.PI) dyaw -= Math.PI * 2;
      while (dyaw < -Math.PI) dyaw += Math.PI * 2;
      const turnRate = this.isAirborne ? 3.5 : 6.2;
      this.yawAngle += dyaw * (1.0 - Math.exp(-turnRate * dt));

      // Expressive banking roll into turns!
      const targetBank = THREE.MathUtils.clamp(-dyaw * 1.15, -0.68, 0.68);
      this.bankAngle = THREE.MathUtils.lerp(this.bankAngle, targetBank, 1.0 - Math.exp(-6.5 * dt));

      // Smooth pitch along vertical swimming climb/dive!
      const targetPitch = -Math.atan2(this.velocity.y, Math.max(horizSpeed, 0.7));
      const clampedPitch = THREE.MathUtils.clamp(targetPitch, -1.18, 1.18);
      this.pitchAngle = THREE.MathUtils.lerp(this.pitchAngle, clampedPitch, 1.0 - Math.exp(-6.2 * dt));
    } else {
      // Gently level out horizontally when resting
      this.bankAngle = THREE.MathUtils.lerp(this.bankAngle, 0, 1.0 - Math.exp(-3.5 * dt));
      this.pitchAngle = THREE.MathUtils.lerp(this.pitchAngle, -0.05, 1.0 - Math.exp(-3.5 * dt));
    }

    // Playful barrel roll spin!
    const rollSpin = this.barrelRollTimer > 0 ? Math.sin((1.0 - this.barrelRollTimer / 0.75) * Math.PI * 0.5) * Math.PI * 2 : 0;

    this.group.position.copy(this.position);
    this.group.rotation.set(this.pitchAngle, this.yawAngle, this.bankAngle + rollSpin, 'YXZ');

    // Update forward vector
    this.forward.set(0, 0, 1).applyEuler(this.group.rotation).normalize();

    // Emit sparkling trailing bubbles from flippers & hind tail!
    if (underWater && this.currentSpeed > 1.8) {
      this.bubbleTimer -= dt;
      const rate = this.isDashing ? 0.022 : 0.085;
      if (this.bubbleTimer <= 0) {
        this.bubbleTimer = rate;
        const tailPos = this.position.clone().addScaledVector(this.forward, -1.05);
        tailPos.x += (Math.random() - 0.5) * 0.45;
        tailPos.y += (Math.random() - 0.5) * 0.35;
        particles.spawnBubble(
          tailPos,
          this.velocity.clone().multiplyScalar(-0.15).add(new THREE.Vector3(0, 0.9, 0)),
          this.isDashing ? 0.08 + Math.random() * 0.1 : 0.05 + Math.random() * 0.06,
          1.9 + Math.random() * 0.8
        );
      }
    }

    // Animate Yuki's 15-bone skeletal rig!
    this.animateSkeleton(dt, time);

    // Update smooth third-person spring orbit camera + dynamic dash FOV kick!
    this.updateCamera(dt, camera, sparkCave, wormholeCave);
  }

  /**
   * Exact Special + General Relativistic 4-Velocity Flight Controller for Yuki in Space!
   *
   * Integrates spatial 4-velocity u = gamma * beta (guaranteeing |v| < c strictly,
   * reaching up to 0.995c / gamma ~ 10 under Photon-Drive boost!), advances both
   * Yuki's proper time dtau and universal coordinate time dt_coord = dtau * (gamma / alpha),
   * applies genuine GR gravity & Kerr Lense-Thirring frame-dragging, and animates Spacesuit Yuki!
   */
  public updateSpace(
    dtProper: number,
    camera: THREE.PerspectiveCamera,
    physics: RelativisticPhysicsEngine
  ): { metrics: ObserverRelativityMetrics; dtCoord: number } {
    this.barkCooldown = Math.max(0, this.barkCooldown - dtProper);
    this.happySquintTimer = Math.max(0, this.happySquintTimer - dtProper);
    this.recentEventTimer = Math.max(0, this.recentEventTimer - dtProper);
    if (this.barrelRollTimer > 0) {
      this.barrelRollTimer = Math.max(0, this.barrelRollTimer - dtProper);
    }

    // Current 3-velocity v = c * u / gamma
    let gamma = Math.sqrt(1.0 + this.fourVelSpatial.lengthSq());
    this.velocity.copy(this.fourVelSpatial).multiplyScalar(C_LIGHT / gamma);

    const field = physics.evalGravitationalField(this.position, this.velocity);

    // Gather relativistic ion-drive / photon-drive controls
    let moveFwd = 0;
    let moveRight = 0;
    let moveUp = 0;
    let photonBoost = false;
    let wantBrake = false;

    if (this.inChatMode) {
      // Gently hold position in space while chatting with Yuki inside her spacesuit!
      this.fourVelSpatial.multiplyScalar(Math.exp(-3.6 * dtProper));
      this.spaceThrustLevel = THREE.MathUtils.lerp(this.spaceThrustLevel, 0.08, 1.0 - Math.exp(-5.0 * dtProper));
    } else if (this.activeControl) {
      if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) moveFwd += 1;
      if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) moveFwd -= 1;
      if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) moveRight += 1;
      if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) moveRight -= 1;
      if (this.keys.has('Space') || this.keys.has('KeyQ')) moveUp += 1;
      if (this.keys.has('KeyC') || this.keys.has('ControlLeft') || this.keys.has('ControlRight')) moveUp -= 1;
      photonBoost = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') || this.rightMouseDown;
      wantBrake = this.keys.has('KeyX') || this.keys.has('KeyB');
    }

    const camFwd = new THREE.Vector3(
      -Math.sin(this.camYaw) * Math.cos(this.camPitch),
      -Math.sin(this.camPitch),
      -Math.cos(this.camYaw) * Math.cos(this.camPitch)
    ).normalize();
    const camRight = new THREE.Vector3(Math.cos(this.camYaw), 0, -Math.sin(this.camYaw)).normalize();
    const camUp = new THREE.Vector3().crossVectors(camRight, camFwd).normalize();

    const wishDir = new THREE.Vector3();
    wishDir.addScaledVector(camFwd, moveFwd);
    wishDir.addScaledVector(camRight, moveRight);
    wishDir.addScaledVector(camUp, moveUp);
    const hasInput = wishDir.lengthSq() > 0.0001;
    if (hasInput) wishDir.normalize();

    // Update spatial 4-velocity u = gamma * beta via exact relativistic proper acceleration du/dtau = a_proper / c!
    // Max |u| = 10.0 => beta_max = 10 / sqrt(101) = 0.99504c (gamma = 10.05!)
    const maxU = 10.0;
    const uMag = this.fourVelSpatial.length();

    if (!this.inChatMode) {
      if (wantBrake) {
        this.fourVelSpatial.multiplyScalar(Math.exp(-4.8 * dtProper));
        this.spaceThrustLevel = THREE.MathUtils.lerp(this.spaceThrustLevel, 0.85, 1.0 - Math.exp(-8.0 * dtProper));
      } else if (hasInput) {
        // Photon-Drive Boost (Shift) scales thrust up exponentially with gamma so reaching 0.995c feels exhilarating!
        const properAccel = photonBoost ? 1.15 + uMag * 0.72 : 0.72;
        this.fourVelSpatial.addScaledVector(wishDir, properAccel * dtProper);
        // Gentle non-boost cruise cap (~0.42c) unless Shift Photon-Drive is engaged (which pushes all the way to 0.995c!)
        const softCap = photonBoost ? maxU : Math.max(0.46, uMag);
        if (this.fourVelSpatial.length() > softCap) {
          this.fourVelSpatial.setLength(softCap);
        }
        this.spaceThrustLevel = THREE.MathUtils.lerp(
          this.spaceThrustLevel,
          photonBoost ? 1.25 : 0.72,
          1.0 - Math.exp(-7.0 * dtProper)
        );
      } else {
        if (!this.geodesicFreeFall) {
          // Smooth inertial damper when releasing keys in Assist mode (still keeps relativistic cruising smooth!)
          this.fourVelSpatial.multiplyScalar(Math.exp(-0.95 * dtProper));
        }
        this.spaceThrustLevel = THREE.MathUtils.lerp(this.spaceThrustLevel, 0.10, 1.0 - Math.exp(-5.0 * dtProper));
      }

      // Apply General Relativistic gravity + Kerr Lense-Thirring frame-dragging to 4-velocity!
      // In Pure GR Geodesic mode (G): 100% unmodified GR acceleration!
      // In Inertial Assist mode: spacesuit station-keeping auto-counters steep radial infall pull near horizons
      // when hovering hands-off so Yuki can safely hover right inside Kerr's ergosphere (GR 1/alpha = 3x-6x)
      // to witness strong Gravitational Time Dilation & Blueshift!
      if (this.geodesicFreeFall) {
        this.fourVelSpatial.addScaledVector(field.gravAccel, (1.0 / C_LIGHT) * dtProper);
      } else if (hasInput) {
        const assistAccel = field.gravAccel.clone();
        const maxAssistPull = C_LIGHT * 0.22;
        if (assistAccel.length() > maxAssistPull) {
          assistAccel.setLength(maxAssistPull);
        }
        this.fourVelSpatial.addScaledVector(assistAccel, (0.28 / C_LIGHT) * dtProper);
      } else {
        // Active station-keeping damper holds hover cleanly inside strong gravity wells!
        this.fourVelSpatial.multiplyScalar(Math.exp(-2.4 * dtProper));
      }

      // Strictly enforce Einstein speed limit |v| < c (|u| <= maxU -> beta <= 0.99504c)!
      if (this.fourVelSpatial.length() > maxU) {
        this.fourVelSpatial.setLength(maxU);
      }
    }

    // Recompute exact Lorentz factor gamma, 3-velocity v, and combined SR + GR time dilation dt_coord / dtau!
    gamma = Math.sqrt(1.0 + this.fourVelSpatial.lengthSq());
    this.velocity.copy(this.fourVelSpatial).multiplyScalar(C_LIGHT / gamma);
    const beta = this.fourVelSpatial.length() / gamma;
    this.currentSpeed = this.velocity.length();
    this.isDashing = photonBoost && hasInput;

    // Exact combined Special & General Relativistic Time Dilation: dt_coord = dtau * (gamma / alpha)!
    // Up to 36x combined SR + GR dilation while preserving sub-stepped RK4 stability!
    const rawRate = gamma / Math.max(0.05, field.lapseAlpha);
    const dtCoord = dtProper * Math.min(rawRate, 36.0);

    physics.properTime += dtProper;
    physics.stepCosmos(dtCoord);

    // Exact relativistic worldline displacement: dx = v * dt_coord = (gamma * v / alpha) * dtau!
    // Respects Lorentz length contraction & time dilation identically (dx / dt_coord === v)!
    this.position.addScaledVector(this.velocity, dtCoord);

    // Keep Yuki clear of the 3 stars' glowing photospheres (gentle radiative bounce!)
    for (const st of physics.stars) {
      const dx = this.position.x - st.pos.x;
      const dy = this.position.y - st.pos.y;
      const dz = this.position.z - st.pos.z;
      const dist = Math.hypot(dx, dy, dz);
      const minR = st.radius + 2.4;
      if (dist < minR && dist > 1e-4) {
        const push = minR / dist;
        this.position.set(st.pos.x + dx * push, st.pos.y + dy * push, st.pos.z + dz * push);
        this.fourVelSpatial.multiplyScalar(0.5);
      }
    }

    // Generous cosmic sector boundary (radius 2200u) giving full room for Lorentz-contracted 0.99c cruising!
    const sectorDist = this.position.length();
    if (sectorDist > 2200) {
      this.position.multiplyScalar(2200 / sectorDist);
    }

    // Smooth zero-G spacesuit orientation aligning Yuki's nose with thrust/velocity!
    const steerVec = hasInput ? wishDir : this.velocity;
    if (!this.inChatMode && steerVec.lengthSq() > 0.04) {
      const targetYaw = Math.atan2(steerVec.x, steerVec.z);
      let dyaw = targetYaw - this.yawAngle;
      while (dyaw > Math.PI) dyaw -= Math.PI * 2;
      while (dyaw < -Math.PI) dyaw += Math.PI * 2;
      this.yawAngle += dyaw * (1.0 - Math.exp(-5.4 * dtProper));

      const targetBank = THREE.MathUtils.clamp(-dyaw * 1.05, -0.62, 0.62);
      this.bankAngle = THREE.MathUtils.lerp(this.bankAngle, targetBank, 1.0 - Math.exp(-5.5 * dtProper));

      const horiz = Math.hypot(steerVec.x, steerVec.z);
      const targetPitch = -Math.atan2(steerVec.y, Math.max(horiz, 0.35));
      this.pitchAngle = THREE.MathUtils.lerp(
        this.pitchAngle,
        THREE.MathUtils.clamp(targetPitch, -1.15, 1.15),
        1.0 - Math.exp(-5.2 * dtProper)
      );
    } else {
      this.bankAngle = THREE.MathUtils.lerp(this.bankAngle, 0, 1.0 - Math.exp(-3.0 * dtProper));
      this.pitchAngle = THREE.MathUtils.lerp(this.pitchAngle, -0.04, 1.0 - Math.exp(-3.0 * dtProper));
    }

    const rollSpin =
      this.barrelRollTimer > 0
        ? Math.sin((1.0 - this.barrelRollTimer / 0.75) * Math.PI * 0.5) * Math.PI * 2
        : 0;

    this.group.position.copy(this.position);
    this.group.rotation.set(this.pitchAngle, this.yawAngle, this.bankAngle + rollSpin, 'YXZ');
    this.forward.set(0, 0, 1).applyEuler(this.group.rotation).normalize();

    // Pulse spacesuit Cherenkov thruster emissive glow with thrust & relativistic speed!
    if (this.thrusterGlowMat) {
      this.thrusterGlowMat.emissiveIntensity = 1.4 + this.spaceThrustLevel * 2.2 + beta * 3.0;
      this.thrusterGlowMat.emissive.setHSL(0.54 + beta * 0.16, 0.92, 0.62);
    }

    // Animate Spacesuit Yuki's 15-bone rig (gentle zero-G floating & flipper attitude steering!)
    this.animateSkeleton(dtProper, physics.properTime);

    // Space third-person orbit camera (no seabed clamp, smooth dynamic FOV kick at near-c!)
    this.updateSpaceCamera(dtProper, camera, beta);

    const metrics = physics.computeObserverMetrics(this.position, this.velocity);
    return { metrics, dtCoord };
  }

  private updateSpaceCamera(dt: number, camera: THREE.PerspectiveCamera, beta: number): void {
    let desiredTarget: THREE.Vector3;
    let desiredPos: THREE.Vector3;

    if (this.inChatMode) {
      const fwdH = new THREE.Vector3(Math.sin(this.yawAngle), 0, Math.cos(this.yawAngle)).normalize();
      const rightH = new THREE.Vector3(Math.cos(this.yawAngle), 0, -Math.sin(this.yawAngle)).normalize();
      desiredTarget = this.position.clone().addScaledVector(fwdH, 0.55).add(new THREE.Vector3(0, -0.18, 0));
      desiredPos = this.position
        .clone()
        .addScaledVector(fwdH, 2.75)
        .addScaledVector(rightH, 0.78)
        .add(new THREE.Vector3(0, 0.34, 0));
    } else {
      desiredTarget = this.position.clone().add(new THREE.Vector3(0, 0.45, 0));
      desiredTarget.addScaledVector(this.forward, 1.2);
      const offset = new THREE.Vector3(
        Math.sin(this.camYaw) * Math.cos(this.camPitch),
        Math.sin(this.camPitch),
        Math.cos(this.camYaw) * Math.cos(this.camPitch)
      ).multiplyScalar(this.camDistance);
      desiredPos = desiredTarget.clone().add(offset);
    }

    const posRate = this.inChatMode ? 5.5 : 9.0;
    const tgtRate = this.inChatMode ? 6.5 : 11.0;
    this.camPosSmooth.lerp(desiredPos, 1.0 - Math.exp(-posRate * dt));
    this.camTargetSmooth.lerp(desiredTarget, 1.0 - Math.exp(-tgtRate * dt));

    camera.position.copy(this.camPosSmooth);
    camera.lookAt(this.camTargetSmooth);

    // Keep base FOV crisp (58° -> 66° slightly wider at relativistic speeds; real aberration happens in the ray-tracer!)
    const targetFov = this.inChatMode ? 46 : 58 + beta * 8.0;
    if (Math.abs(camera.fov - targetFov) > 0.05) {
      camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1.0 - Math.exp(-5.0 * dt));
      camera.updateProjectionMatrix();
    }
  }

  private animateSkeleton(dt: number, time: number): void {
    const speedNorm = THREE.MathUtils.clamp(this.currentSpeed / 11.0, 0.0, 1.6);
    const targetFreq = this.isDashing ? 9.8 : 3.2 + speedNorm * 4.2;
    this.smoothedSwimFreq = THREE.MathUtils.lerp(this.smoothedSwimFreq, targetFreq, 1.0 - Math.exp(-6.5 * dt));
    this.swimPhase += dt * this.smoothedSwimFreq;

    const amp = this.isAirborne ? 0.14 : 0.08 + speedNorm * 0.18;
    const ph = this.swimPhase;

    const setRot = (name: string, rx: number, ry: number, rz: number) => {
      const b = this.bones.get(name);
      const rest = this.boneRestRot.get(name);
      if (!b || !rest) return;
      b.rotation.set(rest.x + rx, rest.y + ry, rest.z + rz);
    };

    // Authentic traveling lateral & gentle dorsal seal undulation down the spine!
    let headRx = -this.pitchAngle * 0.14 + (this.happySquintTimer > 0 ? -0.18 : 0);
    let headRy = -this.bankAngle * 0.42;
    let headRz = 0;
    let extraFlip = 0;

    if (this.inChatMode) {
      // Attentive cute portrait/two-seal animations while pondering, listening, or chatting!
      if (this.chatActivity === 'thinking') {
        headRz = 0.22 + Math.sin(time * 2.4) * 0.06; // adorable inquisitive head tilt!
        headRx = -0.10 + Math.sin(time * 1.9) * 0.04;
        headRy = Math.sin(time * 1.3) * 0.12;
      } else if (this.chatActivity === 'speaking') {
        headRx = Math.sin(time * 7.2) * 0.09 - 0.04; // cheerful talking bob/nod
        headRy = Math.sin(time * 2.8) * 0.14;
        headRz = Math.sin(time * 3.1) * 0.08;
        extraFlip = 0.26; // enthusiastic front-flipper wiggles!
      } else if (this.chatActivity === 'listening') {
        headRz = -0.16 + Math.sin(time * 1.8) * 0.05; // attentive curious tilt listening to Otto!
        headRx = -0.05 + Math.sin(time * 1.4) * 0.03;
        headRy = Math.sin(time * 1.1) * 0.08;
      } else {
        headRx = Math.sin(time * 1.7) * 0.04 - 0.04;
        headRy = (this.encounterPartnerPos ? 0.0 : 0.14) + Math.sin(time * 1.1) * 0.06;
      }
      if (this.chatMood === 'curious') {
        headRz += 0.18;
      }
    }

    setRot('chest', Math.sin(ph) * 0.03 * speedNorm, Math.sin(ph - 0.3) * amp * 0.28, 0);
    setRot('neck', -this.pitchAngle * 0.18 + Math.sin(time * 2.0) * 0.03, -this.bankAngle * 0.35 + Math.sin(ph - 0.1) * amp * 0.18 + headRy * 0.35, headRz * 0.35);
    setRot('head', headRx, headRy, headRz);

    setRot('spine1', Math.sin(ph - 0.9) * amp * 0.22, Math.sin(ph - 1.0) * amp * 0.72, 0);
    setRot('spine2', Math.sin(ph - 1.7) * amp * 0.28, Math.sin(ph - 1.8) * amp * 0.95, 0);
    setRot('tailBase', Math.sin(ph - 2.4) * amp * 0.25, Math.sin(ph - 2.5) * amp * 1.15, 0);

    // Hind flippers sculling gracefully side-to-side with subtle phase lag!
    const hindSweep = Math.sin(ph - 3.0) * (0.24 + speedNorm * 0.28);
    setRot('leftHindFlipper', 0.08 * Math.cos(ph - 2.6), hindSweep + 0.12, 0);
    setRot('rightHindFlipper', 0.08 * Math.cos(ph - 2.6), hindSweep - 0.12, 0);

    // Front flippers: graceful paddling strokes when cruising, sleekly swept back during Hydro-Dash,
    // or cheerful wiggling while chatting!
    const dashTuck = this.isDashing ? 0.58 : 0.0;
    const stroke = Math.sin(ph * (this.chatActivity === 'speaking' ? 1.8 : 0.85)) * (0.22 + speedNorm * 0.18 + extraFlip) * (1.0 - dashTuck * 0.6);
    const flap = Math.cos(ph * (this.chatActivity === 'speaking' ? 1.8 : 0.85)) * (0.14 + speedNorm * 0.14 + extraFlip * 0.8) * (1.0 - dashTuck * 0.5);
    setRot('leftFlipper1', flap * 0.4, -dashTuck - stroke * 0.65, -flap - this.bankAngle * 0.25);
    setRot('leftFlipper2', 0, -stroke * 0.45 - dashTuck * 0.2, -flap * 0.55);
    setRot('rightFlipper1', flap * 0.4, dashTuck + stroke * 0.65, flap - this.bankAngle * 0.25);
    setRot('rightFlipper2', 0, stroke * 0.45 + dashTuck * 0.2, flap * 0.55);

    // Adorable natural periodic eye blinking + happy squints when barking!
    this.blinkTimer -= dt;
    if (this.blinkTimer <= 0) {
      this.blinkTimer = 2.6 + Math.random() * 3.4;
      this.blinkAmount = 1.0;
    }
    if (this.blinkAmount > 0) {
      this.blinkAmount = Math.max(0, this.blinkAmount - dt * 5.8);
    }
    const blinkClose = Math.sin(this.blinkAmount * Math.PI);
    const happyClose = this.happySquintTimer > 0 ? 0.88 : 0.0;
    const lidRot = Math.max(blinkClose, happyClose) * 1.12;
    setRot('eyelidL', lidRot, 0, 0);
    setRot('eyelidR', lidRot, 0, 0);
  }

  private updateCamera(
    dt: number,
    camera: THREE.PerspectiveCamera,
    sparkCave?: SparkCave,
    wormholeCave?: WormholeCave
  ): void {
    let desiredTarget: THREE.Vector3;
    let desiredPos: THREE.Vector3;

    if (this.inChatMode && this.fixedChatCamPos && this.fixedChatCamTarget) {
      // Fixed cinematic grotto framing (e.g. above-water cave view of BOTH Yuki & dry DGX Spark!)
      desiredPos = this.fixedChatCamPos.clone();
      desiredTarget = this.fixedChatCamTarget.clone();
    } else if (this.inChatMode && this.encounterPartnerPos) {
      // Cinematic Two-Seal Encounter Camera: frames BOTH Yuki and the other seal cleanly side-by-side
      // in the upper-center of the viewport right above the dialogue panel!
      const partner = this.encounterPartnerPos;
      const mid = this.position.clone().add(partner).multiplyScalar(0.5);
      const axis = new THREE.Vector3(partner.x - this.position.x, 0, partner.z - this.position.z);
      if (axis.lengthSq() < 1e-4) axis.set(1, 0, 0);
      axis.normalize();

      const side = new THREE.Vector3(-axis.z * this.encounterCamSide, 0, axis.x * this.encounterCamSide);
      const sep = this.position.distanceTo(partner);
      // Scale distance cleanly for viewport aspect so both whole seals stay well inside the frame!
      const aspectBoost = camera.aspect < 1.35 ? 1.35 / Math.max(camera.aspect, 0.75) : 1.0;
      const camDist = Math.max(4.8, Math.min(6.4, sep * 1.72)) * aspectBoost;

      desiredPos = mid.clone().addScaledVector(side, camDist).add(new THREE.Vector3(0, 0.22, 0));
      // Keep camera cleanly submerged below surface waves so waterline never bisects the two-shot!
      if (desiredPos.y > -0.72 && desiredPos.y < 0.35) {
        desiredPos.y = -0.78;
      }
      // If sloped terrain raises the camera slightly, lift target proportionally so seals NEVER fly off the top edge!
      const floorClamp = getSeabedHeight(desiredPos.x, desiredPos.z) + 0.95;
      const extraLift = Math.max(0, floorClamp - desiredPos.y);
      if (extraLift > 0) {
        desiredPos.y = floorClamp;
      }
      desiredTarget = mid.clone().add(new THREE.Vector3(0, -0.42 + extraLift * 0.35, 0));
    } else if (this.inChatMode) {
      // Smooth front-3/4 cinematic close-up portrait of Yuki's round adorable face!
      // Frame Yuki slightly in the upper center of the screen so the bottom dialogue box never covers her face!
      const fwdH = new THREE.Vector3(Math.sin(this.yawAngle), 0, Math.cos(this.yawAngle)).normalize();
      const rightH = new THREE.Vector3(Math.cos(this.yawAngle), 0, -Math.sin(this.yawAngle)).normalize();

      desiredTarget = this.position
        .clone()
        .addScaledVector(fwdH, 0.55)
        .add(new THREE.Vector3(0, -0.22, 0));

      desiredPos = this.position
        .clone()
        .addScaledVector(fwdH, 2.65)
        .addScaledVector(rightH, 0.78)
        .add(new THREE.Vector3(0, 0.36, 0));
    } else {
      desiredTarget = this.position.clone().add(new THREE.Vector3(0, 0.55, 0));
      desiredTarget.addScaledVector(this.forward, 1.35);

      const offset = new THREE.Vector3(
        Math.sin(this.camYaw) * Math.cos(this.camPitch),
        Math.sin(this.camPitch),
        Math.cos(this.camYaw) * Math.cos(this.camPitch)
      ).multiplyScalar(this.camDistance);

      desiredPos = desiredTarget.clone().add(offset);
    }

    // Keep third-person orbit camera comfortably inside cave walls when swimming inside either grotto!
    if (sparkCave && !this.fixedChatCamPos) {
      sparkCave.clampCamera(this.position, desiredPos);
    }
    if (wormholeCave && !this.fixedChatCamPos) {
      wormholeCave.clampCamera(this.position, desiredPos);
    }

    // Prevent camera from ever clipping beneath the ocean floor or sandy island beach!
    const floorY = getSeabedHeight(desiredPos.x, desiredPos.z) + 0.95;
    if (desiredPos.y < floorY) {
      desiredPos.y = floorY;
    }

    const posRate = this.inChatMode ? 5.2 : 7.5;
    const tgtRate = this.inChatMode ? 6.5 : 9.5;
    this.camPosSmooth.lerp(desiredPos, 1.0 - Math.exp(-posRate * dt));
    this.camTargetSmooth.lerp(desiredTarget, 1.0 - Math.exp(-tgtRate * dt));

    camera.position.copy(this.camPosSmooth);
    camera.lookAt(this.camTargetSmooth);

    // Cozy framing focal lens during solo portrait (46°), object chat (48°), or two-seal encounter (49°)!
    const targetFov = this.inChatMode
      ? this.fixedChatCamPos
        ? 48
        : this.encounterPartnerPos
          ? 49
          : 46
      : this.isDashing
        ? 68
        : this.isAirborne
          ? 63
          : 56;
    if (Math.abs(camera.fov - targetFov) > 0.05) {
      camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, 1.0 - Math.exp(-5.5 * dt));
      camera.updateProjectionMatrix();
    }
  }
}
