import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import { SharedOceanUniforms, stylizeModelBotW, upgradeToBotWToon } from '../shaders/toonMaterial';
import { getSeabedHeight, ReefObstacle } from '../world/environment';
import { getWaveHeight } from '../world/oceanSurface';
import { OceanParticles } from '../world/particles';
import { SPARK_CAVE_X, SPARK_CAVE_Z } from '../world/sparkCave';

function pushOutsideSparkCave(pos: THREE.Vector3, vel?: THREE.Vector3, minR = 28.5): void {
  const dx = pos.x - SPARK_CAVE_X;
  const dz = pos.z - SPARK_CAVE_Z;
  const r2 = dx * dx + dz * dz;
  if (r2 < minR * minR) {
    const r = Math.sqrt(r2);
    const nx = r > 1e-4 ? dx / r : 1.0;
    const nz = r > 1e-4 ? dz / r : 0.0;
    pos.x = SPARK_CAVE_X + nx * minR;
    pos.z = SPARK_CAVE_Z + nz * minR;
    if (vel) {
      const vn = vel.x * nx + vel.z * nz;
      if (vn < 0) {
        vel.x -= nx * vn * 1.4;
        vel.z -= nz * vn * 1.4;
      }
    }
  }
}

interface RiggedActor {
  root: THREE.Object3D;
  bones: Map<string, THREE.Bone>;
  restRot: Map<string, THREE.Euler>;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  phase: number;
  orbitAngle: number;
  orbitRadius: number;
  orbitSpeed: number;
  center: THREE.Vector3;
  baseDepth: number;
  breachTimer?: number;
  breachPhase?: number;
  wasUnder?: boolean;
  escortTimer?: number;
  inkCooldown?: number;
  jetTimer?: number;
  jetDir?: THREE.Vector3;
}

interface BoidFish {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  home: THREE.Vector3;
  radius: number;
  speed: number;
  scale: number;
  phase: number;
}

interface FishSchool {
  instBody: THREE.InstancedMesh;
  instEyes: THREE.InstancedMesh | null;
  fishes: BoidFish[];
  isBaitball: boolean;
}

export interface MarineCallbacks {
  onDolphinChirp: () => void;
  onDolphinSplash: (pos: THREE.Vector3) => void;
}

function collectBones(root: THREE.Object3D): { bones: Map<string, THREE.Bone>; restRot: Map<string, THREE.Euler> } {
  const bones = new Map<string, THREE.Bone>();
  const restRot = new Map<string, THREE.Euler>();
  root.traverse((o) => {
    if ((o as THREE.Bone).isBone) {
      const b = o as THREE.Bone;
      bones.set(b.name, b);
      restRot.set(b.name, b.rotation.clone());
    }
  });
  return { bones, restRot };
}

function setBoneRot(actor: RiggedActor, name: string, rx: number, ry: number, rz: number): void {
  const b = actor.bones.get(name);
  const r = actor.restRot.get(name);
  if (b && r) {
    b.rotation.set(r.x + rx, r.y + ry, r.z + rz);
  }
}

export class MarineLifeManager {
  public readonly group = new THREE.Group();

  private dolphins: RiggedActor[] = [];
  private octopuses: RiggedActor[] = [];
  private turtles: RiggedActor[] = [];
  private mantas: RiggedActor[] = [];
  private jellyfishes: Array<{ mesh: THREE.Object3D; basePos: THREE.Vector3; phase: number; speed: number }> = [];
  private fishSchools: FishSchool[] = [];
  private seabirds: Array<{
    group: THREE.Group;
    wingL: THREE.Mesh;
    wingR: THREE.Mesh;
    cx: number;
    cz: number;
    ang: number;
    rad: number;
    y: number;
    spd: number;
  }> = [];

  private callbacks: MarineCallbacks;
  private dummy = new THREE.Object3D();
  private lookMat = new THREE.Matrix4();
  private upVec = new THREE.Vector3(0, 1, 0);
  private tmpTarget = new THREE.Vector3();
  private chirpCooldown = 0;

  constructor(callbacks: MarineCallbacks) {
    this.callbacks = callbacks;
    this.buildSeabirds();
  }

  public async loadAll(loader: GLTFLoader): Promise<void> {
    const [
      dolphinGltf,
      octopusGltf,
      turtleGltf,
      mantaGltf,
      jellyGltf,
      clownGltf,
      tangGltf,
      butterflyGltf,
      sardineGltf,
    ] = await Promise.all([
      loader.loadAsync('/models/dolphin.glb'),
      loader.loadAsync('/models/octopus.glb'),
      loader.loadAsync('/models/sea_turtle.glb'),
      loader.loadAsync('/models/manta_ray.glb'),
      loader.loadAsync('/models/jellyfish.glb'),
      loader.loadAsync('/models/fish_clown.glb'),
      loader.loadAsync('/models/fish_tang.glb'),
      loader.loadAsync('/models/fish_butterfly.glb'),
      loader.loadAsync('/models/fish_sardine.glb'),
    ]);

    this.spawnDolphins(dolphinGltf.scene);
    this.spawnOctopuses(octopusGltf.scene);
    this.spawnTurtles(turtleGltf.scene);
    this.spawnMantas(mantaGltf.scene);
    this.spawnJellyfish(jellyGltf.scene);

    // Clownfish across sunlit coral gardens, island coves & outer shallow reefs (non-uniform reef pockets!)
    this.spawnFishSchool(
      clownGltf.scene,
      84,
      [
        new THREE.Vector3(-14, -5.2, -12),
        new THREE.Vector3(14, -5.6, -36),
        new THREE.Vector3(-28, -4.8, -22),
        new THREE.Vector3(76, -6.4, -48),
        new THREE.Vector3(-48, -6.2, -76),
        new THREE.Vector3(46, -8.5, 78),
        new THREE.Vector3(-74, -6.8, -46),
        new THREE.Vector3(86, -7.2, -4),
        new THREE.Vector3(-12, -8.4, 92),
      ],
      14,
      3.2,
      0.5,
      0.055,
      false
    );

    // Regal Blue Tangs around reefs, Sea Torii shallows, volcanic sea-mount & outer channels!
    this.spawnFishSchool(
      tangGltf.scene,
      96,
      [
        new THREE.Vector3(18, -3.6, -18),
        new THREE.Vector3(-64, -7.8, 4),
        new THREE.Vector3(72, -7.0, -16),
        new THREE.Vector3(20, -6.8, -90),
        new THREE.Vector3(-88, -8.2, -28),
        new THREE.Vector3(-82, -11.5, 58),
        new THREE.Vector3(48, -10.0, 88),
        new THREE.Vector3(94, -12.0, 38),
        new THREE.Vector3(-4, -8.2, 48),
      ],
      17,
      4.6,
      0.58,
      0.068,
      false
    );

    // Golden Moorish Idols around arches, Sunken Japanese Shrine & outer deep coral shelves!
    this.spawnFishSchool(
      butterflyGltf.scene,
      88,
      [
        new THREE.Vector3(-2, -6.2, -18),
        new THREE.Vector3(56, -17.5, 32),
        new THREE.Vector3(86, -8.5, -54),
        new THREE.Vector3(-54, -7.8, -92),
        new THREE.Vector3(-96, -11.0, 12),
        new THREE.Vector3(-28, -11.5, 88),
        new THREE.Vector3(92, -14.5, 68),
        new THREE.Vector3(12, -9.2, 22),
      ],
      16,
      3.8,
      0.54,
      0.062,
      false
    );

    // 3 Separate Shimmering Silver Sardine Baitballs roaming distinct regions of the ocean!
    this.spawnFishSchool(
      sardineGltf.scene,
      156,
      [
        new THREE.Vector3(-16, -5.2, -8),   // Central-west sunlit lagoon baitball
        new THREE.Vector3(74, -6.8, -20),   // Eastern open turquoise channel baitball
        new THREE.Vector3(-16, -8.5, 86),   // Northern Sakura / Canyon swell baitball
      ],
      18,
      6.4,
      0.38,
      0.052,
      true
    );
  }

  private spawnDolphins(template: THREE.Object3D): void {
    // 4 distinct dolphin pods cruising across inner channels AND outer blue swells!
    const configs = [
      // Pod 1: Central-east lagoon & Sea Torii channel
      { ang: 0.2, rad: 22, depth: -3.2, center: new THREE.Vector3(0, 0, 4), spd: 0.24 },
      { ang: 0.42, rad: 25, depth: -3.8, center: new THREE.Vector3(0, 0, 4), spd: 0.24 },
      { ang: 0.62, rad: 20, depth: -4.2, center: new THREE.Vector3(0, 0, 4), spd: 0.24 },
      // Pod 2: Southern sunlit blue water beyond Shrine Island & Sandbar
      { ang: 1.1, rad: 26, depth: -3.6, center: new THREE.Vector3(14, 0, -90), spd: 0.22 },
      { ang: 1.32, rad: 29, depth: -4.2, center: new THREE.Vector3(14, 0, -90), spd: 0.22 },
      { ang: 1.54, rad: 24, depth: -3.8, center: new THREE.Vector3(14, 0, -90), spd: 0.22 },
      // Pod 3: Western outer channel past Minami Atoll & Sea-Mount
      { ang: 2.8, rad: 28, depth: -4.0, center: new THREE.Vector3(-90, 0, -16), spd: -0.21 },
      { ang: 3.04, rad: 31, depth: -4.6, center: new THREE.Vector3(-90, 0, -16), spd: -0.21 },
      { ang: 3.26, rad: 25, depth: -3.6, center: new THREE.Vector3(-90, 0, -16), spd: -0.21 },
      // Pod 4: Northeastern deep swell between Sakura Island & Sunken Shrine
      { ang: 4.4, rad: 26, depth: -4.4, center: new THREE.Vector3(68, 0, 76), spd: 0.22 },
      { ang: 4.65, rad: 30, depth: -3.8, center: new THREE.Vector3(68, 0, 76), spd: 0.22 },
    ];

    configs.forEach((cfg, idx) => {
      const clone = SkeletonUtils.clone(template);
      stylizeModelBotW(clone, { outlineThickness: 0.016, rimStrength: 0.72, causticsScale: 0.72 });
      const { bones, restRot } = collectBones(clone);
      const pos = new THREE.Vector3(
        cfg.center.x + Math.cos(cfg.ang) * cfg.rad,
        cfg.depth,
        cfg.center.z + Math.sin(cfg.ang) * cfg.rad
      );
      clone.position.copy(pos);
      clone.scale.setScalar(1.02 + (idx % 3) * 0.08);
      this.group.add(clone);

      this.dolphins.push({
        root: clone,
        bones,
        restRot,
        pos,
        vel: new THREE.Vector3(0, 0, -6),
        phase: idx * 1.1,
        orbitAngle: cfg.ang,
        orbitRadius: cfg.rad,
        orbitSpeed: cfg.spd,
        center: cfg.center,
        baseDepth: cfg.depth,
        breachTimer: 4.5 + idx * 3.8,
        breachPhase: 0,
        wasUnder: true,
        escortTimer: 0,
      });
    });
  }

  private spawnOctopuses(template: THREE.Object3D): void {
    // Spread across inner coral gardens, outer island reefs, Sunken Shrine (-21m), and Sea-Mount!
    const spots = [
      { x: -12, z: -12, rad: 5.5, tint: '#f26a5e' }, // Central coral garden
      { x: 10, z: -42, rad: 5.8, tint: '#f08c55' },  // Southern coral shelf
      { x: -16, z: -90, rad: 6.4, tint: '#e4695c' }, // Sandbar outer reef
      { x: 74, z: -48, rad: 6.2, tint: '#f07d52' },  // Shrine Island outer east reef
      { x: 88, z: -8, rad: 6.8, tint: '#d95d84' },   // Eastern reef terrace
      { x: 54, z: 29, rad: 6.5, tint: '#b868e0' },   // Sunken Japanese Shrine guardian
      { x: 64, z: 38, rad: 6.0, tint: '#eb6c52' },   // Sunken Shrine twin
      { x: 42, z: 82, rad: 6.4, tint: '#df6b8e' },   // Sakura northeast reef
      { x: -18, z: 86, rad: 6.5, tint: '#c96ae0' },  // Sakura northwest drop-off
      { x: -66, z: 4, rad: 6.0, tint: '#e85d75' },   // Volcanic Sea-Mount crown
      { x: -80, z: -44, rad: 6.2, tint: '#ee7b50' }, // Southwest Atoll outer reef
    ];

    spots.forEach((s, idx) => {
      const clone = SkeletonUtils.clone(template);
      stylizeModelBotW(clone, {
        outlineThickness: 0.014,
        tintColor: s.tint,
        rimStrength: 0.68,
        causticsScale: 0.65,
      });
      const { bones, restRot } = collectBones(clone);
      const y = Math.min(-2.4, getSeabedHeight(s.x, s.z) + 2.4);
      const pos = new THREE.Vector3(s.x, y, s.z);
      clone.position.copy(pos);
      clone.scale.setScalar(0.95 + (idx % 3) * 0.14);
      this.group.add(clone);

      this.octopuses.push({
        root: clone,
        bones,
        restRot,
        pos,
        vel: new THREE.Vector3(1, 0, 0),
        phase: idx * 1.7,
        orbitAngle: idx * 1.3,
        orbitRadius: s.rad,
        orbitSpeed: 0.22 + (idx % 2) * 0.07,
        center: new THREE.Vector3(s.x, 0, s.z),
        baseDepth: 2.3 + (idx % 3) * 0.65,
        inkCooldown: 0,
        jetTimer: 0,
        jetDir: new THREE.Vector3(),
      });
    });
  }

  private spawnTurtles(template: THREE.Object3D): void {
    const spots = [
      { cx: -6, cz: -10, rad: 18, depth: -4.6, spd: 0.13 },    // Central sunlit reef
      { cx: 24, cz: -14, rad: 15, depth: -3.8, spd: -0.12 },   // Floating Sea Torii shallows
      { cx: -36, cz: -86, rad: 22, depth: -5.4, spd: 0.11 },   // Mini Sandbar lagoon
      { cx: 78, cz: -56, rad: 24, depth: -7.2, spd: -0.10 },   // Southeast reef channel
      { cx: 92, cz: 6, rad: 24, depth: -9.8, spd: 0.10 },      // Eastern deep drop-off
      { cx: 58, cz: 32, rad: 18, depth: -15.5, spd: -0.11 },   // Sunken Shrine visitor
      { cx: -6, cz: 94, rad: 24, depth: -8.6, spd: 0.10 },     // Sakura northern shallows
      { cx: -86, cz: 62, rad: 24, depth: -12.0, spd: -0.10 },  // Northwest trench rim
      { cx: -84, cz: -46, rad: 22, depth: -6.8, spd: 0.11 },   // Western Atoll outer channel
      { cx: -12, cz: 48, rad: 18, depth: -7.5, spd: 0.11 },    // Northern canyon channel overlook
    ];

    spots.forEach((s, idx) => {
      const clone = SkeletonUtils.clone(template);
      stylizeModelBotW(clone, { outlineThickness: 0.015, rimStrength: 0.64, causticsScale: 0.78 });
      const { bones, restRot } = collectBones(clone);
      const ang = idx * 1.4;
      const pos = new THREE.Vector3(s.cx + Math.cos(ang) * s.rad, s.depth, s.cz + Math.sin(ang) * s.rad);
      clone.position.copy(pos);
      clone.scale.setScalar(1.08 + (idx % 2) * 0.18);
      this.group.add(clone);

      this.turtles.push({
        root: clone,
        bones,
        restRot,
        pos,
        vel: new THREE.Vector3(0, 0, 1),
        phase: idx * 1.4,
        orbitAngle: ang,
        orbitRadius: s.rad,
        orbitSpeed: s.spd,
        center: new THREE.Vector3(s.cx, 0, s.cz),
        baseDepth: s.depth,
      });
    });
  }

  private spawnMantas(template: THREE.Object3D): void {
    // Majestic gliders spanning inner drop-offs, outer deep blue basins & the Abyssal Trench!
    const spots = [
      { cx: 22, cz: 20, rad: 20, depth: -10.5, spd: 0.12 },
      { cx: 42, cz: 42, rad: 28, depth: -13.5, spd: -0.11 },
      { cx: -54, cz: 46, rad: 24, depth: -22.0, spd: 0.13 },  // Deep Abyssal Trench Glider
      { cx: -48, cz: 52, rad: 20, depth: -28.0, spd: -0.11 }, // Deepest Abyssal Manta
      { cx: 102, cz: -16, rad: 26, depth: -15.0, spd: 0.11 }, // Far East open blue glider
      { cx: 18, cz: -104, rad: 28, depth: -13.0, spd: -0.10 },// Far South sunlit swell glider
      { cx: -102, cz: -12, rad: 26, depth: -16.0, spd: 0.11 },// Far West outer basin glider
      { cx: 44, cz: 96, rad: 26, depth: -16.5, spd: -0.10 },  // Far North Sakura deep glider
    ];

    spots.forEach((s, idx) => {
      const clone = SkeletonUtils.clone(template);
      stylizeModelBotW(clone, { outlineThickness: 0.02, rimStrength: 0.76, causticsScale: 0.72 });
      const { bones, restRot } = collectBones(clone);
      const ang = idx * 1.9;
      const pos = new THREE.Vector3(s.cx + Math.cos(ang) * s.rad, s.depth, s.cz + Math.sin(ang) * s.rad);
      clone.position.copy(pos);
      clone.scale.setScalar(1.25 + (idx % 3) * 0.16);
      this.group.add(clone);

      this.mantas.push({
        root: clone,
        bones,
        restRot,
        pos,
        vel: new THREE.Vector3(0, 0, 1),
        phase: idx * 2.2,
        orbitAngle: ang,
        orbitRadius: s.rad,
        orbitSpeed: s.spd,
        center: new THREE.Vector3(s.cx, 0, s.cz),
        baseDepth: s.depth,
      });
    });
  }

  private spawnJellyfish(template: THREE.Object3D): void {
    const makeJellyMat = (baseHex: string, glowHex: string, opacity: number, phaseOffset: number) =>
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.NormalBlending,
        uniforms: {
          uTime: SharedOceanUniforms.uTime,
          uPhase: { value: phaseOffset },
          uBaseColor: { value: new THREE.Color(baseHex) },
          uGlowColor: { value: new THREE.Color(glowHex) },
          uOpacity: { value: opacity },
          uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
          uDeepFogColor: SharedOceanUniforms.uDeepFogColor,
          uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
        },
        vertexShader: /* glsl */ `
          uniform float uTime;
          uniform float uPhase;
          varying vec3 vNormal;
          varying vec3 vWorldPos;
          void main() {
            vec3 p = position;
            float pulse = sin(uTime * 2.1 + uPhase);
            if (p.y > -0.05) {
              float rimFactor = smoothstep(0.38, 0.0, p.y);
              p.xz *= 1.0 + pulse * 0.16 * rimFactor;
              p.y += pulse * 0.05 * (1.0 - rimFactor);
            } else {
              float hang = clamp(-p.y / 1.4, 0.0, 1.0);
              p.x += sin(uTime * 2.1 + uPhase - hang * 3.8) * 0.18 * hang;
              p.z += cos(uTime * 1.7 + uPhase - hang * 3.4) * 0.15 * hang;
            }
            vec4 wp = modelMatrix * vec4(p, 1.0);
            vWorldPos = wp.xyz;
            vNormal = normalize(mat3(modelMatrix) * normal);
            gl_Position = projectionMatrix * viewMatrix * wp;
          }
        `,
        fragmentShader: /* glsl */ `
          uniform vec3 uBaseColor;
          uniform vec3 uGlowColor;
          uniform float uOpacity;
          uniform vec3 uUnderwaterFogColor;
          uniform vec3 uDeepFogColor;
          uniform float uCameraUnderWater;
          varying vec3 vNormal;
          varying vec3 vWorldPos;
          void main() {
            vec3 N = normalize(vNormal);
            vec3 V = normalize(cameraPosition - vWorldPos);
            float fresnel = pow(1.0 - abs(dot(N, V)), 1.9);
            // Extra luminous bioluminescent shimmer in deep water!
            float deepBoost = 1.0 + smoothstep(14.0, 28.0, -vWorldPos.y) * 0.55;
            vec3 col = mix(uBaseColor, uGlowColor * deepBoost, clamp(fresnel * 1.2 + 0.25, 0.0, 1.0));
            float dist = length(cameraPosition - vWorldPos);
            float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
            if (uwMix > 0.005) {
              float dRatio = clamp((-vWorldPos.y - 4.0) / 30.0, 0.0, 1.0);
              vec3 uwFog = mix(uUnderwaterFogColor, uDeepFogColor, dRatio);
              float f = 1.0 - exp(-pow(dist * 0.0132, 1.48));
              col = mix(col, uwFog, clamp(f, 0.0, 0.90) * uwMix);
            }
            float alpha = clamp(uOpacity * (0.50 + fresnel * 0.85), 0.20, 0.95);
            gl_FragColor = vec4(col, alpha);
          }
        `,
      });

    const palettes = [
      ['#f7a8ff', '#ff7ee6'],
      ['#98f5ff', '#58e2ff'],
      ['#ffd2f2', '#ffa6d8'],
      ['#b5b8ff', '#8af2ff'],
    ];

    // 42 luminous Moon Jellyfish: richer blooms in Deep Abyssal Trench & Sunken Shrine,
    // plus gentler outer twilight drifts across the wider sanctuary!
    for (let i = 0; i < 42; i++) {
      const clone = template.clone(true);
      const pal = palettes[i % palettes.length];
      const phase = i * 0.85;
      clone.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) {
          const m = o as THREE.Mesh;
          const isBell = (m.material as THREE.Material).name?.includes('bell');
          m.material = makeJellyMat(pal[0], pal[1], isBell ? 0.70 : 0.80, phase);
          m.renderOrder = 6;
        }
      });

      const ang = (i * 2.39996) % (Math.PI * 2);
      let x: number;
      let z: number;
      if (i < 16) {
        // Primary Deep Abyssal Trench bioluminescent bloom (wider organic spread)
        x = -54 + Math.cos(ang) * (6 + (i % 6) * 5.8);
        z = 46 + Math.sin(ang) * (6 + (i % 6) * 5.8);
      } else if (i < 25) {
        // Sunken Japanese Shrine Terrace bloom
        x = 58 + Math.cos(ang) * (7 + (i % 5) * 5.6);
        z = 32 + Math.sin(ang) * (7 + (i % 5) * 5.6);
      } else if (i < 31) {
        // Far Northwest deep drift
        x = -96 + Math.cos(ang) * (8 + (i % 4) * 6.5);
        z = 66 + Math.sin(ang) * (8 + (i % 4) * 6.5);
      } else if (i < 37) {
        // Far Northeast deep drift
        x = 94 + Math.cos(ang) * (8 + (i % 4) * 6.5);
        z = 62 + Math.sin(ang) * (8 + (i % 4) * 6.5);
      } else {
        // Southern deep twilight drift
        x = -52 + Math.cos(ang) * (10 + (i % 4) * 6.5);
        z = -96 + Math.sin(ang) * (10 + (i % 4) * 6.5);
      }
      // Keep ALL jellyfish strictly outside the Secret Spark Cave island & tunnel (no medusas inside the cave!)
      const cdx = x - SPARK_CAVE_X;
      const cdz = z - SPARK_CAVE_Z;
      const cd = Math.hypot(cdx, cdz);
      if (cd < 32.0) {
        const nx = cd > 0.1 ? cdx / cd : -0.8;
        const nz = cd > 0.1 ? cdz / cd : 0.6;
        x = SPARK_CAVE_X + nx * 34.0;
        z = SPARK_CAVE_Z + nz * 34.0;
      }
      const floor = getSeabedHeight(x, z);
      const y = Math.min(-5.5, floor + 4.0 + (i % 6) * 2.8);

      const basePos = new THREE.Vector3(x, y, z);
      clone.position.copy(basePos);
      clone.scale.setScalar(0.8 + (i % 4) * 0.28);
      this.group.add(clone);
      this.jellyfishes.push({ mesh: clone, basePos, phase, speed: 0.42 + (i % 3) * 0.14 });
    }
  }

  private spawnFishSchool(
    template: THREE.Object3D,
    count: number,
    homes: THREE.Vector3[],
    roamRadius: number,
    speed: number,
    fishLength: number,
    swimAmp: number,
    isBaitball: boolean
  ): void {
    const meshes: THREE.Mesh[] = [];
    template.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
    });
    if (meshes.length === 0) return;

    const bodySrc = meshes[0];
    const eyeSrc = meshes.length > 1 ? meshes[1] : null;

    const bodyMat = upgradeToBotWToon(bodySrc.material as THREE.Material, {
      rimStrength: isBaitball ? 0.85 : 0.62,
      causticsScale: 0.55,
      fishSwimAmp: swimAmp,
      fishSwimSpeed: isBaitball ? 13.5 : 9.2,
      fishLength,
    });
    const instBody = new THREE.InstancedMesh(bodySrc.geometry, bodyMat, count);
    instBody.frustumCulled = false;
    instBody.castShadow = !isBaitball;
    this.group.add(instBody);

    let instEyes: THREE.InstancedMesh | null = null;
    if (eyeSrc) {
      const eyeMat = upgradeToBotWToon(eyeSrc.material as THREE.Material, {
        isEye: true,
        rimStrength: 0.15,
        causticsScale: 0.1,
        fishSwimAmp: swimAmp,
        fishSwimSpeed: isBaitball ? 13.5 : 9.2,
        fishLength,
      });
      instEyes = new THREE.InstancedMesh(eyeSrc.geometry, eyeMat, count);
      instEyes.frustumCulled = false;
      this.group.add(instEyes);
    }

    const fishes: BoidFish[] = [];
    for (let i = 0; i < count; i++) {
      // Assign contiguous chunks per home pocket so local neighbor checks stay inside the same shoal/baitball!
      const homeIdx = Math.min(homes.length - 1, Math.floor((i * homes.length) / count));
      const home = homes[homeIdx].clone();
      const ang = Math.random() * Math.PI * 2;
      const r = Math.random() * (isBaitball ? 7.5 : roamRadius * 0.75);
      const px = home.x + Math.cos(ang) * r;
      const pz = home.z + Math.sin(ang) * r;
      const floor = getSeabedHeight(px, pz);
      const py = Math.min(-1.4, Math.max(floor + 1.2, home.y + (Math.random() - 0.5) * 3.8));
      const vAng = Math.random() * Math.PI * 2;
      fishes.push({
        pos: new THREE.Vector3(px, py, pz),
        vel: new THREE.Vector3(Math.cos(vAng) * speed, (Math.random() - 0.5) * 0.8, Math.sin(vAng) * speed),
        home,
        radius: roamRadius,
        speed: speed * (0.85 + Math.random() * 0.3),
        scale: isBaitball ? 0.9 + Math.random() * 0.35 : 0.85 + Math.random() * 0.45,
        phase: homeIdx * 2.1 + Math.random() * 0.6,
      });
    }

    this.fishSchools.push({ instBody, instEyes, fishes, isBaitball });
  }

  private buildSeabirds(): void {
    const bodyGeo = new THREE.ConeGeometry(0.18, 1.15, 6);
    bodyGeo.rotateX(Math.PI / 2);
    const wingGeo = new THREE.BoxGeometry(1.15, 0.05, 0.32);
    wingGeo.translate(0.55, 0, 0);
    const mat = new THREE.MeshBasicMaterial({ color: '#f8fcff', fog: false });

    const anchors = [
      { cx: 36, cz: -34, rad: 26, y: 20 },
      { cx: -44, cz: -24, rad: 24, y: 17 },
      { cx: 14, cz: 62, rad: 26, y: 24 },
      { cx: -24, cz: -68, rad: 24, y: 18 },
      { cx: 88, cz: 26, rad: 34, y: 23 },
      { cx: -86, cz: 46, rad: 34, y: 22 },
      { cx: 0, cz: 0, rad: 56, y: 21 },
    ];

    for (let i = 0; i < 16; i++) {
      const a = anchors[i % anchors.length];
      const g = new THREE.Group();
      const body = new THREE.Mesh(bodyGeo, mat);
      const wingL = new THREE.Mesh(wingGeo, mat);
      const wingR = new THREE.Mesh(wingGeo, mat);
      wingR.scale.x = -1;
      g.add(body, wingL, wingR);
      this.group.add(g);
      this.seabirds.push({
        group: g,
        wingL,
        wingR,
        cx: a.cx,
        cz: a.cz,
        ang: (i / 10) * Math.PI * 2,
        rad: a.rad + (i % 3) * 6,
        y: a.y + (i % 4) * 3.5,
        spd: 0.24 + (i % 3) * 0.05,
      });
    }
  }

  /**
   * Called whenever Yuki barks/chirps! Nearby dolphins chirp back & playfully escort Yuki,
   * octopuses puff ink & jet playfully, and nearby fish schools burst into shimmering swirls!
   */
  public onYukiBark(barkPos: THREE.Vector3, particles: OceanParticles): void {
    let dolphinReplied = false;
    for (const d of this.dolphins) {
      if (d.pos.distanceTo(barkPos) < 34) {
        d.escortTimer = 9.0;
        if (!dolphinReplied && this.chirpCooldown <= 0) {
          dolphinReplied = true;
          this.chirpCooldown = 2.0;
          this.callbacks.onDolphinChirp();
        }
      }
    }

    for (const o of this.octopuses) {
      const dist = o.pos.distanceTo(barkPos);
      if (dist < 11 && (o.inkCooldown ?? 0) <= 0) {
        o.inkCooldown = 5.5;
        o.jetTimer = 1.6;
        o.jetDir = o.pos.clone().sub(barkPos).normalize();
        o.jetDir.y = Math.max(0.25, o.jetDir.y);
        particles.spawnInkCloud(o.pos);
      }
    }

    for (const s of this.fishSchools) {
      for (const f of s.fishes) {
        const dist = f.pos.distanceTo(barkPos);
        if (dist < 16) {
          const push = f.pos.clone().sub(barkPos).normalize();
          f.vel.addScaledVector(push, 5.2);
        }
      }
    }
  }

  /**
   * Returns a natural, non-brittle summary of marine wildlife swimming in Yuki's general
   * neighborhood (avoids rigid frozen coordinates since creatures gently keep moving).
   */
  public getNearbyWildlifeSummary(pos: THREE.Vector3): string {
    const notes: string[] = [];

    const nearDolphins = this.dolphins.filter((d) => d.pos.distanceTo(pos) < 34).length;
    if (nearDolphins === 1) notes.push('a playful bottlenose dolphin cruising in the area');
    else if (nearDolphins > 1) notes.push(`a pod of ${nearDolphins} bottlenose dolphins swimming nearby`);

    const nearOctopus = this.octopuses.filter((o) => o.pos.distanceTo(pos) < 26).length;
    if (nearOctopus > 0) notes.push(nearOctopus === 1 ? 'a coral reef octopus hovering over nearby rocks' : `${nearOctopus} reef octopuses prowling nearby`);

    const nearTurtles = this.turtles.filter((t) => t.pos.distanceTo(pos) < 30).length;
    if (nearTurtles > 0) notes.push(nearTurtles === 1 ? 'a green sea turtle gliding calmly nearby' : `${nearTurtles} sea turtles gliding nearby`);

    const nearMantas = this.mantas.filter((m) => m.pos.distanceTo(pos) < 38).length;
    if (nearMantas > 0) notes.push(nearMantas === 1 ? 'a giant reef manta ray soaring gracefully in the distance' : `${nearMantas} giant manta rays gliding in the deeper water nearby`);

    const nearJellies = this.jellyfishes.filter((j) => j.mesh.position.distanceTo(pos) < 30).length;
    if (nearJellies > 0) notes.push('glowing pastel moon jellyfish drifting nearby');

    // Check tropical fish schools
    const schoolLabels = ['clownfish', 'regal blue tangs', 'golden Moorish idols', 'a shimmering baitball of silver sardines'];
    const seenFish: string[] = [];
    this.fishSchools.forEach((sc, idx) => {
      const hasNear = sc.fishes.some((f) => f.pos.distanceTo(pos) < 24);
      if (hasNear && schoolLabels[idx]) seenFish.push(schoolLabels[idx]);
    });
    if (seenFish.length > 0) {
      notes.push(`colorful reef fish (${seenFish.join(', ')}) darting around the area`);
    }

    if (pos.y > -3.0) {
      notes.push('white seabirds wheeling overhead in the sunny sky');
    }

    if (notes.length === 0) {
      return 'quiet open turquoise water with drifting glowing plankton motes';
    }
    return notes.join('; ');
  }

  public update(
    dt: number,
    time: number,
    playerPos: THREE.Vector3,
    playerVel: THREE.Vector3,
    playerDashing: boolean,
    particles: OceanParticles,
    obstacles: ReefObstacle[] = []
  ): void {
    this.chirpCooldown = Math.max(0, this.chirpCooldown - dt);

    this.updateDolphins(dt, time, playerPos, particles, obstacles);
    this.updateOctopuses(dt, time, playerPos, playerDashing, particles);
    this.updateTurtles(dt, time);
    this.updateMantas(dt, time);
    this.updateJellyfish(dt, time);
    this.updateFishSchools(dt, time, playerPos, playerVel);
    this.updateSeabirds(dt, time);
  }

  private orientActorAlongVel(actor: RiggedActor, dt: number, bankMult = 0.45): void {
    if (actor.vel.lengthSq() < 0.01) return;
    const dir = actor.vel.clone().normalize();
    const targetYaw = Math.atan2(dir.x, dir.z);
    const horiz = Math.hypot(dir.x, dir.z);
    const targetPitch = -Math.atan2(dir.y, Math.max(horiz, 0.05));

    const r = actor.root.rotation;
    r.order = 'YXZ';
    let dyaw = targetYaw - r.y;
    while (dyaw > Math.PI) dyaw -= Math.PI * 2;
    while (dyaw < -Math.PI) dyaw += Math.PI * 2;
    r.y += dyaw * (1.0 - Math.exp(-5.0 * dt));
    r.x = THREE.MathUtils.lerp(r.x, THREE.MathUtils.clamp(targetPitch, -1.05, 1.05), 1.0 - Math.exp(-5.0 * dt));
    r.z = THREE.MathUtils.lerp(r.z, THREE.MathUtils.clamp(-dyaw * bankMult, -0.55, 0.55), 1.0 - Math.exp(-4.0 * dt));
  }

  private updateDolphins(
    dt: number,
    time: number,
    playerPos: THREE.Vector3,
    particles: OceanParticles,
    obstacles: ReefObstacle[]
  ): void {
    for (let i = 0; i < this.dolphins.length; i++) {
      const d = this.dolphins[i];
      d.phase += dt * 6.8;
      d.orbitAngle += d.orbitSpeed * dt;
      d.breachTimer = (d.breachTimer ?? 5) - dt;
      d.escortTimer = Math.max(0, (d.escortTimer ?? 0) - dt);

      const distToYuki = d.pos.distanceTo(playerPos);
      if (distToYuki < 9.5 && this.chirpCooldown <= 0) {
        this.chirpCooldown = 5.5;
        this.callbacks.onDolphinChirp();
      }

      let target: THREE.Vector3;
      const yukiInCave = Math.hypot(playerPos.x - SPARK_CAVE_X, playerPos.z - SPARK_CAVE_Z) < 28.0;
      if ((d.escortTimer ?? 0) > 0 && distToYuki < 36 && !yukiInCave) {
        const sideAng = time * 0.8 + i * 1.4;
        target = playerPos
          .clone()
          .add(new THREE.Vector3(Math.cos(sideAng) * 5.8, Math.sin(sideAng * 1.2) * 1.2, Math.sin(sideAng) * 5.8));
        target.y = Math.min(-1.2, Math.max(getSeabedHeight(target.x, target.z) + 2.2, target.y));
      } else {
        target = new THREE.Vector3(
          d.center.x + Math.cos(d.orbitAngle) * d.orbitRadius,
          d.baseDepth + Math.sin(time * 0.9 + i) * 1.2,
          d.center.z + Math.sin(d.orbitAngle) * d.orbitRadius
        );
      }

      // Only breach when swimming in comfortably deep open water (never over an island beach!)
      const localFloor = getSeabedHeight(d.pos.x, d.pos.z);
      if ((d.breachPhase ?? 0) > 0) {
        d.breachPhase = Math.max(0, (d.breachPhase ?? 0) - dt);
        const u = 1.0 - (d.breachPhase ?? 0) / 2.2;
        target.y = -2.8 + Math.sin(u * Math.PI) * 6.8;
      } else if ((d.breachTimer ?? 0) <= 0 && (d.escortTimer ?? 0) <= 0 && localFloor < -5.0) {
        d.breachPhase = 2.2;
        d.breachTimer = 9.0 + Math.random() * 8.0;
      }

      const desired = target.sub(d.pos);
      const spd = (d.breachPhase ?? 0) > 0 ? 11.5 : (d.escortTimer ?? 0) > 0 ? 10.5 : 7.8;
      if (desired.lengthSq() > 0.01) {
        desired.normalize().multiplyScalar(spd);
      }
      d.vel.lerp(desired, 1.0 - Math.exp(-2.8 * dt));
      d.pos.addScaledVector(d.vel, dt);

      // Keep cleanly away from shallow island shores & coral formations
      const nextFloor = getSeabedHeight(d.pos.x, d.pos.z);
      if (nextFloor > -2.5) {
        // Steer gently back toward deeper center
        const pushX = d.center.x - d.pos.x;
        const pushZ = d.center.z - d.pos.z;
        const len = Math.max(Math.hypot(pushX, pushZ), 0.1);
        d.pos.x += (pushX / len) * 6.0 * dt;
        d.pos.z += (pushZ / len) * 6.0 * dt;
      }
      const floor = getSeabedHeight(d.pos.x, d.pos.z) + 1.8;
      if (d.pos.y < floor) d.pos.y = floor;
      pushOutsideSparkCave(d.pos, d.vel, 28.5);

      for (let oi = 0; oi < obstacles.length; oi++) {
        const ob = obstacles[oi];
        const dx = d.pos.x - ob.pos.x;
        const dy = d.pos.y - ob.pos.y;
        const dz = d.pos.z - ob.pos.z;
        const minD = ob.radius + 1.3;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < minD * minD && d2 > 1e-4) {
          const dist = Math.sqrt(d2);
          const push = (minD - dist) * 0.65;
          d.pos.x += (dx / dist) * push;
          d.pos.y += Math.max(0.35, dy / dist) * push;
          d.pos.z += (dz / dist) * push;
        }
      }

      const waveY = getWaveHeight(d.pos.x, d.pos.z, time);
      const isUnder = d.pos.y <= waveY;
      if (d.wasUnder !== undefined && d.wasUnder !== isUnder) {
        particles.spawnSplashBurst(d.pos, 1.15);
        if (d.pos.distanceTo(playerPos) < 42) {
          this.callbacks.onDolphinSplash(d.pos.clone());
        }
      }
      d.wasUnder = isUnder;

      d.root.position.copy(d.pos);
      this.orientActorAlongVel(d, dt, 0.7);

      const ph = d.phase;
      setBoneRot(d, 'head', Math.sin(ph + 0.5) * 0.06, 0, 0);
      setBoneRot(d, 'spine1', Math.sin(ph - 0.5) * 0.14, 0, 0);
      setBoneRot(d, 'spine2', Math.sin(ph - 1.1) * 0.22, 0, 0);
      setBoneRot(d, 'spine3', Math.sin(ph - 1.7) * 0.28, 0, 0);
      setBoneRot(d, 'tailFluke', Math.sin(ph - 2.3) * 0.36, 0, 0);
      setBoneRot(d, 'finL', Math.sin(ph * 0.5) * 0.08, 0, -0.08);
      setBoneRot(d, 'finR', Math.sin(ph * 0.5) * 0.08, 0, 0.08);
    }
  }

  private updateOctopuses(
    dt: number,
    time: number,
    playerPos: THREE.Vector3,
    playerDashing: boolean,
    particles: OceanParticles
  ): void {
    for (let i = 0; i < this.octopuses.length; i++) {
      const o = this.octopuses[i];
      o.phase += dt * 3.6;
      o.orbitAngle += o.orbitSpeed * dt;
      o.inkCooldown = Math.max(0, (o.inkCooldown ?? 0) - dt);
      o.jetTimer = Math.max(0, (o.jetTimer ?? 0) - dt);

      const dist = o.pos.distanceTo(playerPos);
      if (dist < 6.5 && playerDashing && (o.inkCooldown ?? 0) <= 0) {
        o.inkCooldown = 6.5;
        o.jetTimer = 1.8;
        o.jetDir = o.pos.clone().sub(playerPos).normalize();
        o.jetDir.y = Math.max(0.25, o.jetDir.y);
        particles.spawnInkCloud(o.pos);
      }

      if ((o.jetTimer ?? 0) > 0 && o.jetDir) {
        o.vel.lerp(o.jetDir.clone().multiplyScalar(8.0), 1.0 - Math.exp(-4.0 * dt));
      } else {
        const tx = o.center.x + Math.cos(o.orbitAngle) * o.orbitRadius;
        const tz = o.center.z + Math.sin(o.orbitAngle) * o.orbitRadius;
        const ty = Math.min(-1.8, getSeabedHeight(tx, tz) + o.baseDepth + Math.sin(time * 1.4 + i) * 0.65);
        const desired = new THREE.Vector3(tx - o.pos.x, ty - o.pos.y, tz - o.pos.z);
        if (desired.length() > 0.1) desired.normalize().multiplyScalar(2.4);
        o.vel.lerp(desired, 1.0 - Math.exp(-2.2 * dt));
      }

      o.pos.addScaledVector(o.vel, dt);
      pushOutsideSparkCave(o.pos, o.vel, 28.5);
      const minY = getSeabedHeight(o.pos.x, o.pos.z) + 1.1;
      if (o.pos.y < minY) o.pos.y = minY;
      if (o.pos.y > -1.5) o.pos.y = -1.5;

      o.root.position.copy(o.pos);
      this.orientActorAlongVel(o, dt, 0.25);

      const isJet = (o.jetTimer ?? 0) > 0;
      const mantleBone = o.bones.get('mantle');
      if (mantleBone) {
        const pulse = 1.0 + Math.sin(o.phase * (isJet ? 2.4 : 1.0)) * 0.08;
        mantleBone.scale.set(pulse, 1.0 / Math.sqrt(pulse), pulse);
      }

      for (let arm = 0; arm < 8; arm++) {
        const armPhase = o.phase * (isJet ? 2.1 : 1.0) + arm * 0.78;
        const az = (arm + 0.5) * ((Math.PI * 2) / 8);
        const cx = Math.cos(az);
        const sz = Math.sin(az);
        for (let j = 0; j < 5; j++) {
          const wave = Math.sin(armPhase - j * 0.68) * (0.14 + j * 0.055);
          const sway = Math.cos(armPhase * 0.75 - j * 0.55) * (0.09 + j * 0.035);
          setBoneRot(o, `arm${arm}_j${j}`, wave * cx + sway * sz, sway * 0.5, -wave * sz + sway * cx);
        }
      }
    }
  }

  private updateTurtles(dt: number, time: number): void {
    for (let i = 0; i < this.turtles.length; i++) {
      const t = this.turtles[i];
      t.phase += dt * 2.4;
      t.orbitAngle += t.orbitSpeed * dt;

      const tx = t.center.x + Math.cos(t.orbitAngle) * t.orbitRadius;
      const tz = t.center.z + Math.sin(t.orbitAngle) * t.orbitRadius;
      const ty = Math.min(-1.8, Math.max(getSeabedHeight(tx, tz) + 2.4, t.baseDepth + Math.sin(time * 0.65 + i) * 1.1));
      const desired = new THREE.Vector3(tx - t.pos.x, ty - t.pos.y, tz - t.pos.z).normalize().multiplyScalar(3.2);
      t.vel.lerp(desired, 1.0 - Math.exp(-1.8 * dt));
      t.pos.addScaledVector(t.vel, dt);
      pushOutsideSparkCave(t.pos, t.vel, 28.5);

      t.root.position.copy(t.pos);
      this.orientActorAlongVel(t, dt, 0.35);

      const ph = t.phase;
      const flap = Math.sin(ph) * 0.52;
      const sweep = Math.cos(ph) * 0.28;
      setBoneRot(t, 'frontL1', sweep * 0.45, -sweep, flap);
      setBoneRot(t, 'frontL2', 0, -sweep * 0.4, Math.sin(ph - 0.6) * 0.35);
      setBoneRot(t, 'frontR1', sweep * 0.45, sweep, -flap);
      setBoneRot(t, 'frontR2', 0, sweep * 0.4, -Math.sin(ph - 0.6) * 0.35);
      setBoneRot(t, 'hindL', Math.sin(ph - 1.2) * 0.14, 0, Math.cos(ph) * 0.08);
      setBoneRot(t, 'hindR', Math.sin(ph - 1.2) * 0.14, 0, -Math.cos(ph) * 0.08);
      setBoneRot(t, 'head', Math.sin(ph * 0.5) * 0.08, Math.sin(time * 0.9 + i) * 0.12, 0);
    }
  }

  private updateMantas(dt: number, time: number): void {
    for (let i = 0; i < this.mantas.length; i++) {
      const m = this.mantas[i];
      m.phase += dt * 2.25;
      m.orbitAngle += m.orbitSpeed * dt;

      const tx = m.center.x + Math.cos(m.orbitAngle) * m.orbitRadius;
      const tz = m.center.z + Math.sin(m.orbitAngle) * m.orbitRadius;
      const ty = Math.min(-3.0, Math.max(getSeabedHeight(tx, tz) + 3.5, m.baseDepth + Math.sin(time * 0.5 + i * 2.0) * 1.8));
      const desired = new THREE.Vector3(tx - m.pos.x, ty - m.pos.y, tz - m.pos.z).normalize().multiplyScalar(4.4);
      m.vel.lerp(desired, 1.0 - Math.exp(-1.5 * dt));
      m.pos.addScaledVector(m.vel, dt);
      pushOutsideSparkCave(m.pos, m.vel, 29.0);

      m.root.position.copy(m.pos);
      this.orientActorAlongVel(m, dt, 0.55);

      const ph = m.phase;
      setBoneRot(m, 'wingL1', 0, 0, Math.sin(ph) * 0.24);
      setBoneRot(m, 'wingL2', 0, 0, Math.sin(ph - 0.55) * 0.28);
      setBoneRot(m, 'wingL3', 0, 0, Math.sin(ph - 1.15) * 0.30);
      setBoneRot(m, 'wingL4', 0, 0, Math.sin(ph - 1.75) * 0.26);

      setBoneRot(m, 'wingR1', 0, 0, -Math.sin(ph) * 0.24);
      setBoneRot(m, 'wingR2', 0, 0, -Math.sin(ph - 0.55) * 0.28);
      setBoneRot(m, 'wingR3', 0, 0, -Math.sin(ph - 1.15) * 0.30);
      setBoneRot(m, 'wingR4', 0, 0, -Math.sin(ph - 1.75) * 0.26);

      setBoneRot(m, 'tail1', Math.sin(ph - 0.8) * 0.10, Math.cos(ph * 0.6) * 0.08, 0);
      setBoneRot(m, 'tail2', Math.sin(ph - 1.5) * 0.14, Math.cos(ph * 0.6 - 0.8) * 0.10, 0);
      setBoneRot(m, 'tail3', Math.sin(ph - 2.2) * 0.16, Math.cos(ph * 0.6 - 1.6) * 0.12, 0);
    }
  }

  private updateJellyfish(dt: number, time: number): void {
    for (const j of this.jellyfishes) {
      const y = j.basePos.y + Math.sin(time * j.speed + j.phase) * 1.4;
      const x = j.basePos.x + Math.cos(time * 0.28 + j.phase) * 1.2;
      const z = j.basePos.z + Math.sin(time * 0.24 + j.phase) * 1.2;
      j.mesh.position.set(x, y, z);
      j.mesh.rotation.z = Math.sin(time * 0.7 + j.phase) * 0.12;
      j.mesh.rotation.y += dt * 0.18;
    }
  }

  private updateFishSchools(dt: number, time: number, playerPos: THREE.Vector3, _playerVel: THREE.Vector3): void {
    const steer = new THREE.Vector3();
    const diff = new THREE.Vector3();

    const anchor = new THREE.Vector3();

    for (const school of this.fishSchools) {
      const fishes = school.fishes;
      const n = fishes.length;

      for (let i = 0; i < n; i++) {
        const f = fishes[i];
        steer.set(0, 0, 0);

        let sepX = 0, sepY = 0, sepZ = 0;
        let aliX = 0, aliY = 0, aliZ = 0;
        let cohX = 0, cohY = 0, cohZ = 0;
        let neighCount = 0;
        // Sample nearby indices so boids flock cleanly within their own reef pocket or baitball!
        for (let k = -5; k <= 5; k++) {
          if (k === 0) continue;
          const j = (i + k + n) % n;
          const other = fishes[j];
          const dx = f.pos.x - other.pos.x;
          const dy = f.pos.y - other.pos.y;
          const dz = f.pos.z - other.pos.z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < 24 && d2 > 0.0001) {
            neighCount++;
            aliX += other.vel.x;
            aliY += other.vel.y;
            aliZ += other.vel.z;
            cohX += other.pos.x;
            cohY += other.pos.y;
            cohZ += other.pos.z;
            if (d2 < (school.isBaitball ? 1.8 : 2.6)) {
              const inv = 1.0 / d2;
              sepX += dx * inv;
              sepY += dy * inv;
              sepZ += dz * inv;
            }
          }
        }

        if (neighCount > 0) {
          const invN = 1.0 / neighCount;
          steer.x += sepX * 2.2 + (aliX * invN - f.vel.x) * 0.55 + (cohX * invN - f.pos.x) * 0.35;
          steer.y += sepY * 2.2 + (aliY * invN - f.vel.y) * 0.55 + (cohY * invN - f.pos.y) * 0.35;
          steer.z += sepZ * 2.2 + (aliZ * invN - f.vel.z) * 0.55 + (cohZ * invN - f.pos.z) * 0.35;
        }

        if (school.isBaitball) {
          // Each baitball smoothly wanders around its own region anchor instead of collapsing to one central point!
          const gPhase = Math.floor(f.phase / 2.1) * 2.1;
          anchor.set(
            f.home.x + Math.sin(time * 0.20 + gPhase) * 18,
            f.home.y + Math.cos(time * 0.32 + gPhase) * 1.9,
            f.home.z + Math.cos(time * 0.16 + gPhase) * 18
          );
        } else {
          anchor.copy(f.home);
        }
        diff.subVectors(anchor, f.pos);
        const distHome = diff.length();
        if (distHome > (school.isBaitball ? 4.5 : f.radius * 0.6)) {
          steer.addScaledVector(diff, 0.55);
        }
        steer.x += -diff.z * (school.isBaitball ? 0.32 : 0.10);
        steer.z += diff.x * (school.isBaitball ? 0.32 : 0.10);
        steer.y += Math.sin(time * 1.4 + f.phase) * 0.65;

        diff.subVectors(f.pos, playerPos);
        const distYuki = diff.length();
        if (distYuki < 5.5 && distYuki > 0.05) {
          const push = ((5.5 - distYuki) / 5.5) * 14.5;
          steer.addScaledVector(diff.divideScalar(distYuki), push);
        }

        f.vel.addScaledVector(steer, dt);
        const curSpd = f.vel.length();
        const targetSpd = distYuki < 5.5 ? f.speed * 1.75 : f.speed;
        if (curSpd > 0.01) {
          const newSpd = THREE.MathUtils.lerp(curSpd, targetSpd, 1.0 - Math.exp(-4.5 * dt));
          f.vel.multiplyScalar(newSpd / curSpd);
        }

        f.pos.addScaledVector(f.vel, dt);
        pushOutsideSparkCave(f.pos, f.vel, 28.0);

        // Keep fishes safely submerged and away from island beaches!
        const floorY = getSeabedHeight(f.pos.x, f.pos.z);
        if (floorY > -2.0) {
          f.pos.x += (anchor.x - f.pos.x) * dt * 2.5;
          f.pos.z += (anchor.z - f.pos.z) * dt * 2.5;
        }
        const safeFloor = floorY + 0.9;
        if (f.pos.y < safeFloor) {
          f.pos.y = safeFloor;
          f.vel.y = Math.abs(f.vel.y) + 0.5;
        }
        if (f.pos.y > -1.0) {
          f.pos.y = -1.0;
          f.vel.y = -Math.abs(f.vel.y) - 0.5;
        }

        this.dummy.position.copy(f.pos);
        this.tmpTarget.copy(f.pos).add(f.vel);
        this.lookMat.lookAt(this.tmpTarget, f.pos, this.upVec);
        this.dummy.quaternion.setFromRotationMatrix(this.lookMat);
        this.dummy.scale.setScalar(f.scale);
        this.dummy.updateMatrix();
        school.instBody.setMatrixAt(i, this.dummy.matrix);
        if (school.instEyes) {
          school.instEyes.setMatrixAt(i, this.dummy.matrix);
        }
      }

      school.instBody.instanceMatrix.needsUpdate = true;
      if (school.instEyes) {
        school.instEyes.instanceMatrix.needsUpdate = true;
      }
    }
  }

  private updateSeabirds(dt: number, time: number): void {
    for (let i = 0; i < this.seabirds.length; i++) {
      const b = this.seabirds[i];
      b.ang += b.spd * dt;
      const x = b.cx + Math.cos(b.ang) * b.rad;
      const z = b.cz + Math.sin(b.ang) * b.rad;
      const y = b.y + Math.sin(time * 0.7 + i) * 1.6;
      b.group.position.set(x, y, z);
      b.group.rotation.y = -b.ang;
      const flap = Math.sin(time * 5.2 + i * 1.4) * 0.42;
      b.wingL.rotation.z = flap;
      b.wingR.rotation.z = -flap;
    }
  }
}
