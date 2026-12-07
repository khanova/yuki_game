import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { SharedOceanUniforms, stylizeModelBotW } from '../shaders/toonMaterial';

// World placement of the Secret Underwater Spark Cave Island ("Spark Grotto")!
// Located ~31m northwest-west of spawn along the scenic canyon rim, submerged tunnel facing Central Lagoon!
export const SPARK_CAVE_X = -28.0;
export const SPARK_CAVE_Z = 26.0;
// Local +Z submerged underwater entrance tunnel rotated by CAVE_YAW points straight toward (0, 12) Central Lagoon!
export const SPARK_CAVE_YAW = Math.atan2(0 - SPARK_CAVE_X, 12 - SPARK_CAVE_Z); // ~2.034 rad

// Dry back-wall rock shelf inside the vaulted cavern air pocket (matches scripts/build_dgx_spark.py!)
export const PEDESTAL_LOCAL_Z = -4.6;
export const SPARK_PEDESTAL_TOP_Y = 1.23;
export const SPARK_PEDESTAL_WORLD_X = SPARK_CAVE_X + Math.sin(SPARK_CAVE_YAW) * PEDESTAL_LOCAL_Z;
export const SPARK_PEDESTAL_WORLD_Z = SPARK_CAVE_Z + Math.cos(SPARK_CAVE_YAW) * PEDESTAL_LOCAL_Z;

export type SparkActivity = 'idle' | 'thinking' | 'speaking';

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

function smin(a: number, b: number, k: number): number {
  const h = Math.max(0, Math.min(1, 0.5 + (0.5 * (b - a)) / k));
  return b * (1 - h) + a * h - k * h * (1 - h);
}

function smax(a: number, b: number, k: number): number {
  return -smin(-a, -b, k);
}

/**
 * Exact 1:1 TypeScript port of eval_cave_sdf() from scripts/build_dgx_spark.py!
 * Guarantees Yuki's swimming collision & 3rd-person camera match the sculpted island & cavern
 * mesh down to the centimeter (zero invisible walls, zero bottom gaps, silky tunnel swim-through!).
 *
 * Returns:
 *   < 0 : inside solid island / cave rock
 *   > 0 : open ocean water / submerged underwater tunnel / enclosed vaulted cavern air pocket
 */
export function evalCaveSdf(x: number, y: number, z: number): number {
  // 1. Exterior multi-peaked coastal island rooted down to y = -28.5m (5.2+m solid walls all 360°!)
  const rMain = Math.hypot((x + 1.0) / 23.5, (z + 1.5) / 23.0);
  const hMain = -28.0 + 42.0 * Math.exp(-rMain * rMain * 0.84);

  const rEast = Math.hypot((x - 10.5) / 15.5, (z - 1.0) / 15.5);
  const hEast = -28.0 + 38.5 * Math.exp(-rEast * rEast * 0.98);

  const rWest = Math.hypot((x + 11.0) / 15.0, (z - 2.0) / 15.0);
  const hWest = -28.0 + 36.5 * Math.exp(-rWest * rWest * 1.02);

  const rFront = Math.hypot(x / 16.5, (z - 10.5) / 12.5);
  const hFront = -28.0 + 36.2 * Math.exp(-rFront * rFront * 1.05);

  const mountainTop = smax(smax(hMain, hEast, 3.6), smax(hWest, hFront, 3.6), 4.0);
  const extCragScale = 1.0 - 0.72 * smoothstep(0.0, 3.5, y);
  const cragExt =
    (1.05 * Math.sin(x * 0.24 + z * 0.19) * Math.cos(z * 0.27 - y * 0.14) +
      0.58 * Math.sin(x * 0.52 - y * 0.36 + z * 0.44) +
      0.36 * Math.cos(y * 0.85 + x * 0.22)) *
    extCragScale;

  let dMountain = (y - (mountainTop + cragExt * 0.82)) * 0.72;
  const rBound = Math.hypot(x, z) - 26.0;
  dMountain = smax(dMountain, rBound, 2.5);
  dMountain = smax(dMountain, -27.5 - y, 1.5);

  // 2. Carved interior hollow cavern chamber with closed vaulted air pocket (floor -8.4m .. roof +6.1m)
  const cy = -0.9;
  const cz = -0.8;
  const rxC = 9.7 + 0.72 * Math.sin(Math.atan2(x, z) * 3.0 + 0.6);
  const rzC = 9.2;
  const ryC = y >= cy ? 6.85 : 7.45;
  const cavernNoise =
    0.52 * Math.sin(x * 0.48 + y * 0.42) * Math.cos(z * 0.52 - y * 0.35) +
    0.25 * Math.sin(x * 1.05 - z * 0.95 + y * 0.75);

  const dCavern =
    (Math.sqrt((x / rxC) ** 2 + ((y - cy) / ryC) ** 2 + ((z - cz) / rzC) ** 2) - 1.0) * 8.0 + cavernNoise;

  // 3. Carved submerged underwater entrance tunnel (+Z cliff face, y = -8.4m .. -2.1m)
  const tZ = Math.max(0, Math.min(1, (z - 5.0) / 18.5));
  const tunCx = 1.0 * Math.sin(tZ * Math.PI);
  const flare = 1.0 + 0.28 * smoothstep(0.55, 1.0, tZ);
  const tunRx = 4.35 * flare;
  const tunCy = -5.25;
  const tunRy = 3.15 * (1.0 + 0.12 * smoothstep(0.65, 1.0, tZ));
  const tunCross = (Math.hypot((x - tunCx) / tunRx, (y - tunCy) / tunRy) - 1.0) * 3.4;
  const tunLen = Math.max(4.5 - z, z - 27.5);
  const dTunnel = Math.max(tunCross, tunLen) + cavernNoise * 0.6;

  const dVoid = smin(dCavern, dTunnel, 2.2);
  const dRock = smax(dMountain, -dVoid, 1.4);

  // 4. Seamless natural dry rock shelf rising out of the back cavern wall (y = +1.24m)
  const slopeFlare = 1.0 + 0.08 * Math.max(0, Math.min(9.0, 1.24 - y));
  const sx = x / (4.1 * slopeFlare);
  const sz = (z + 5.4) / (3.15 * slopeFlare);
  const szFront = Math.max(sz, 0.0);
  const shelfHoriz = (Math.hypot(sx, szFront) - 1.0) * 3.5 + 0.32 * Math.sin(x * 0.8 + z * 0.7);
  const flatZone = Math.exp(-((x / 1.9) ** 2 + ((z + 4.6) / 1.7) ** 2));
  const shelfTop = y - (1.24 + (1.0 - flatZone) * 0.24 * Math.sin(x * 0.9 - z * 0.8));
  let dShelf = smax(shelfHoriz, shelfTop, 0.55);
  dShelf = Math.max(dShelf, -10.8 - z);

  return smin(dRock, dShelf, 0.9);
}

/**
 * Secret Sea-Cave Island ("Spark Grotto") matching the sunlit tropical-Japanese archipelago on the outside
 * (smooth BotW beach sand, emerald-lime grass, warm sandstone cliffs, coconut palms, sakura tree & stone lantern)
 * while hiding a submerged crystal-lit underwater entrance tunnel leading into a completely roofed vaulted
 * cavern air pocket with a calm turquoise pool and a dry rock shelf for the NVIDIA DGX Spark!
 */
export class SparkCave {
  public readonly group = new THREE.Group();
  public readonly center = new THREE.Vector3(SPARK_CAVE_X, 0, SPARK_CAVE_Z);
  public readonly sparkWorldPos = new THREE.Vector3(
    SPARK_PEDESTAL_WORLD_X,
    SPARK_PEDESTAL_TOP_Y + 0.22,
    SPARK_PEDESTAL_WORLD_Z
  );
  public readonly sparkForward = new THREE.Vector3(Math.sin(SPARK_CAVE_YAW), 0, Math.cos(SPARK_CAVE_YAW)).normalize();
  public readonly tunnelMouthWorldPos: THREE.Vector3;
  public readonly interactRadius = 8.4;
  public signalBeaconActive = false;

  private readonly cosYaw = Math.cos(SPARK_CAVE_YAW);
  private readonly sinYaw = Math.sin(SPARK_CAVE_YAW);

  private ledMat: THREE.MeshToonMaterial | THREE.MeshStandardMaterial | null = null;
  private caveIslandMat: THREE.ShaderMaterial | null = null;
  private sparkShowcaseLight: THREE.PointLight;
  private sparkLight: THREE.PointLight;
  private cavernWarmFill: THREE.PointLight;
  private crystalAmbientLight: THREE.PointLight;
  private entranceGlowLight: THREE.PointLight;
  private tunnelGuideLight: THREE.PointLight;
  private activity: SparkActivity = 'idle';

  constructor() {
    this.group.position.set(SPARK_CAVE_X, 0, SPARK_CAVE_Z);
    this.group.rotation.y = SPARK_CAVE_YAW;

    const mouthW = this.localToWorld(0.4, 20.4);
    this.tunnelMouthWorldPos = new THREE.Vector3(mouthW.x, -5.0, mouthW.z);

    // Warm golden cavern dome fill + dedicated warm white key light so the champagne-gold DGX Spark gleams naturally!
    this.cavernWarmFill = new THREE.PointLight('#ffebd0', 2.4, 24, 1.35);
    this.cavernWarmFill.position.set(0, 4.4, -1.6);
    this.group.add(this.cavernWarmFill);

    this.sparkShowcaseLight = new THREE.PointLight('#fff3dc', 2.5, 12, 1.35);
    this.sparkShowcaseLight.position.set(0.45, SPARK_PEDESTAL_TOP_Y + 1.15, PEDESTAL_LOCAL_Z + 1.45);
    this.group.add(this.sparkShowcaseLight);

    this.crystalAmbientLight = new THREE.PointLight('#4ef0ce', 1.85, 22, 1.35);
    this.crystalAmbientLight.position.set(0, 1.5, 3.2);
    this.group.add(this.crystalAmbientLight);

    // Subtle localized status LED accent (never floods the gold chassis green!)
    this.sparkLight = new THREE.PointLight('#88ff40', 0.28, 3.2, 1.8);
    this.sparkLight.position.set(0.38, SPARK_PEDESTAL_TOP_Y + 0.22, PEDESTAL_LOCAL_Z + 0.62);
    this.group.add(this.sparkLight);

    this.entranceGlowLight = new THREE.PointLight('#3ef5cf', 2.4, 28, 1.25);
    this.entranceGlowLight.position.set(0.4, -5.0, 19.2);
    this.group.add(this.entranceGlowLight);

    this.tunnelGuideLight = new THREE.PointLight('#4ef2d8', 2.0, 20, 1.35);
    this.tunnelGuideLight.position.set(0.9, -4.8, 11.2);
    this.group.add(this.tunnelGuideLight);
  }

  /**
   * Per-pixel smooth BotW archipelago island shader for the exterior (100% matching Shrine Island,
   * Sakura Island & Coconut Atoll in beach sand, lush BotW grass, warm sandstone cliffs, reef-moss
   * underwater slopes, caustics & sky/ocean fog — ZERO jagged triangle edges!), blending seamlessly
   * into moody stratified cavern rock & live crystal/LED lighting inside the enclosed cave & tunnel!
   */
  private createCaveIslandMaterial(): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uSunDir: SharedOceanUniforms.uSunDir,
        uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
        uDeepFogColor: SharedOceanUniforms.uDeepFogColor,
        uSkyFogColor: SharedOceanUniforms.uSkyFogColor,
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
        uCausticsIntensity: SharedOceanUniforms.uCausticsIntensity,
        uSparkLightIntensity: { value: 0.95 },
        uCrystalGlowIntensity: { value: 1.0 },
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying vec3 vLocalPos;
        varying vec3 vLocalNormal;
        void main() {
          vLocalPos = position;
          vLocalNormal = normalize(normal);
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vWorldNormal = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform vec3 uUnderwaterFogColor;
        uniform vec3 uDeepFogColor;
        uniform vec3 uSkyFogColor;
        uniform float uCameraUnderWater;
        uniform float uCausticsIntensity;
        uniform float uSparkLightIntensity;
        uniform float uCrystalGlowIntensity;

        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying vec3 vLocalPos;
        varying vec3 vLocalNormal;

        float caustics(vec2 p, float t) {
          vec2 p1 = p * 0.34 + vec2(t * 0.13, t * 0.08);
          vec2 p2 = p * 0.44 - vec2(t * 0.10, -t * 0.12);
          float a = sin(p1.x * 2.1 + sin(p1.y * 1.7 + t * 0.85));
          float b = sin(p2.y * 2.3 + cos(p2.x * 1.9 - t * 0.72));
          float c = sin((p1.x + p2.y) * 1.5 - t * 0.6);
          return pow(clamp(1.0 - abs(a + b + c * 0.55) * 0.52, 0.0, 1.0), 3.0);
        }

        // Fast crisp 3D procedural value noise & FBM for triplanar cave rock texture (zero UV stretching!)
        float hash31(vec3 p) {
          p = fract(p * 0.1031);
          p += dot(p, p.yzx + 33.33);
          return fract((p.x + p.y) * p.z);
        }

        float noise3(vec3 p) {
          vec3 i = floor(p);
          vec3 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
          float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
          float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
          float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
          float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
          float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
          float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
          float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
          float nx00 = mix(n000, n100, f.x);
          float nx10 = mix(n010, n110, f.x);
          float nx01 = mix(n001, n101, f.x);
          float nx11 = mix(n011, n111, f.x);
          return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
        }

        float fbm3(vec3 p) {
          float v = 0.0;
          float a = 0.52;
          for (int k = 0; k < 4; k++) {
            v += a * noise3(p);
            p = p * 2.07 + vec3(17.1, 31.7, 11.3);
            a *= 0.50;
          }
          return v;
        }

        // Crisp 3D cellular rock fracture pattern (returns crack intensity 0..1 along stone facets!)
        float rockFracture(vec3 p) {
          vec3 n = floor(p);
          vec3 f = fract(p);
          float d1 = 8.0;
          float d2 = 8.0;
          for (int k = -1; k <= 1; k++) {
            for (int j = -1; j <= 1; j++) {
              for (int i = -1; i <= 1; i++) {
                vec3 g = vec3(float(i), float(j), float(k));
                vec3 o = vec3(
                  hash31(n + g + vec3(1.1, 2.3, 3.7)),
                  hash31(n + g + vec3(5.3, 1.7, 9.1)),
                  hash31(n + g + vec3(8.7, 4.9, 2.1))
                );
                vec3 r = g + o * 0.82 - f;
                float d = dot(r, r);
                if (d < d1) {
                  d2 = d1;
                  d1 = d;
                } else if (d < d2) {
                  d2 = d;
                }
              }
            }
          }
          return 1.0 - smoothstep(0.02, 0.14, sqrt(d2) - sqrt(d1));
        }

        // Combined 3D cave stone height field (strata + chiseled FBM + cracks) for bump normals & color!
        float caveRockHeight(vec3 p) {
          float nCoarse = fbm3(p * 0.42);
          float nFine = noise3(p * 2.45);
          float strata = sin(p.y * 3.1 + nCoarse * 4.8) * 0.5 + 0.5;
          float stepStrata = smoothstep(0.28, 0.72, strata);
          float crack = rockFracture(p * 0.48 + vec3(nCoarse * 0.45));
          return stepStrata * 0.42 + nCoarse * 0.44 + nFine * 0.18 - crack * 0.36;
        }

        vec3 evalCavePointLight(vec3 p, vec3 n, vec3 lp, vec3 col, float intensity, float radius) {
          vec3 toL = lp - p;
          float d = length(toL);
          float att = clamp(1.0 - d / radius, 0.0, 1.0);
          att = att * att;
          float ndl = max(dot(n, toL / max(d, 0.001)), 0.0);
          // Crisp painterly 2-band BotW cel response inside the cavern!
          float celL = smoothstep(0.08, 0.28, ndl) * 0.55 + smoothstep(0.55, 0.78, ndl) * 0.25 + 0.20;
          return col * intensity * att * celL;
        }

        void main() {
          vec3 N = normalize(vWorldNormal);
          vec3 LN = normalize(vLocalNormal);
          vec3 L = normalize(uSunDir);
          float h = vWorldPos.y;
          float slope = 1.0 - clamp(N.y, 0.0, 1.0);
          float grain = sin(vWorldPos.x * 0.48) * cos(vWorldPos.z * 0.48) * 0.5 + 0.5;
          float fineGrain = sin(vWorldPos.x * 1.9 + vWorldPos.z * 1.4) * 0.5 + 0.5;

          // Smooth interior cavern + submerged tunnel mask (0 on exterior sunlit island, 1 inside grotto & tunnel!)
          float cavernDist = length(vec3(vLocalPos.x / 10.6, (vLocalPos.y + 0.9) / 7.8, (vLocalPos.z + 0.8) / 10.2));
          float inCavern = 1.0 - smoothstep(0.96, 1.26, cavernDist);
          float tunDist = length(vec2((vLocalPos.x - 0.65) / 5.4, (vLocalPos.y + 5.25) / 3.9));
          float inTunnel = (1.0 - smoothstep(0.84, 1.28, tunDist))
            * smoothstep(3.2, 6.8, vLocalPos.z)
            * smoothstep(-0.2, -1.9, vLocalPos.y);
          float interiorMask = clamp(max(inCavern, inTunnel), 0.0, 1.0);

          // === 1. EXTERIOR ARCHIPELAGO ISLAND SHADING (100% matched to environment.ts — ZERO dark/purple grass spots!) ===
          float isLand = smoothstep(-0.25, 0.35, h);
          float depth = max(0.0, -h);
          float rip = sin(vWorldPos.x * 1.35 + vWorldPos.z * 0.85 + sin(vWorldPos.z * 0.35) * 2.5);
          vec3 Nuw = normalize(N + vec3(rip * 0.075, 0.0, rip * 0.055));

          vec3 shallowSand = vec3(0.76, 0.68, 0.47);
          vec3 midSand     = vec3(0.30, 0.55, 0.56);
          vec3 deepSand    = vec3(0.11, 0.25, 0.42);
          vec3 abyssFloor  = vec3(0.06, 0.12, 0.27);
          vec3 reefRock    = vec3(0.24, 0.38, 0.48);
          vec3 reefMoss    = vec3(0.22, 0.52, 0.43);
          vec3 trenchCliff = vec3(0.10, 0.17, 0.32);

          vec3 sandCol = mix(shallowSand, midSand, smoothstep(4.5, 14.0, depth));
          sandCol = mix(sandCol, deepSand, smoothstep(13.0, 23.0, depth));
          sandCol = mix(sandCol, abyssFloor, smoothstep(22.0, 34.0, depth));
          sandCol += (rip * 0.028 + (grain - 0.5) * 0.036) * (1.0 - smoothstep(18.0, 30.0, depth) * 0.6);

          vec3 uwSlopeCol = mix(reefRock, reefMoss, smoothstep(0.16, 0.38, slope + grain * 0.15));
          uwSlopeCol = mix(uwSlopeCol, trenchCliff, smoothstep(16.0, 28.0, depth));
          vec3 uwAlbedo = mix(sandCol, uwSlopeCol, smoothstep(0.12, 0.34, slope));

          vec3 wetBeach   = vec3(0.66, 0.56, 0.38);
          vec3 dryBeach   = vec3(0.92, 0.84, 0.61);
          vec3 botwGrass1 = vec3(0.34, 0.69, 0.31);
          vec3 botwGrass2 = vec3(0.49, 0.78, 0.34);
          vec3 cliffWarm  = vec3(0.76, 0.69, 0.54);
          vec3 cliffShade = vec3(0.62, 0.56, 0.45);

          vec3 beachCol = mix(wetBeach, dryBeach, smoothstep(0.05, 0.95, h));
          vec3 grassCol = mix(botwGrass1, botwGrass2, clamp(grain * 0.7 + fineGrain * 0.3, 0.0, 1.0));
          vec3 landTop  = mix(beachCol, grassCol, smoothstep(1.35, 2.55, h + (grain - 0.5) * 0.25));
          float strata  = sin(h * 2.1 + grain * 2.2) * 0.5 + 0.5;
          vec3 rockCol  = mix(cliffShade, cliffWarm, strata);
          // Only reveal cliff sandstone on genuinely near-vertical cliffs (>60 deg), NEVER blotting grassy slopes!
          float rockMask = smoothstep(0.62, 0.84, slope) * smoothstep(1.85, 3.6, h);
          vec3 landAlbedo = mix(landTop, rockCol, rockMask);

          vec3 extAlbedo = mix(uwAlbedo, landAlbedo, isLand);
          vec3 Nuse = normalize(mix(Nuw, N, isLand));
          float ndl = dot(Nuse, L) * 0.5 + 0.5;
          float cel = smoothstep(0.32, 0.42, ndl) * 0.38 + smoothstep(0.68, 0.78, ndl) * 0.16 + 0.44;
          vec3 extCol = extAlbedo * cel;

          // Keep exterior shaded grass fresh green-teal (never purple/greyish!)
          vec3 shadowMult = mix(vec3(0.70, 0.88, 1.16), vec3(0.84, 0.91, 1.02), isLand);
          extCol = mix(extCol * shadowMult, extCol, smoothstep(0.32, 0.58, ndl));

          if (h < 0.25) {
            float submerge = smoothstep(0.20, -0.35, h);
            vec2 cUV = vWorldPos.xz - L.xz * (h / max(L.y, 0.25));
            float c1 = caustics(cUV, uTime);
            float c2 = caustics(cUV * 1.48 + vec2(4.2, -1.9), uTime * 1.16);
            float depthFade = exp(-depth * 0.055);
            float cVal = (c1 * 0.70 + c2 * 0.42) * submerge * depthFade * smoothstep(0.2, 0.85, Nuse.y) * uCausticsIntensity;
            extCol += vec3(0.46, 0.90, 0.96) * cVal * 0.54;
          }

          if (h > -0.1 && h < 0.85) {
            float wetBand = (1.0 - smoothstep(0.05, 0.85, h)) * smoothstep(-0.1, 0.05, h);
            vec3 V = normalize(cameraPosition - vWorldPos);
            vec3 H = normalize(L + V);
            float wetSpec = pow(max(dot(N, H), 0.0), 36.0) * wetBand * 0.32;
            extCol += vec3(1.0, 0.97, 0.88) * wetSpec;
          }

          // === 2. CRISP PAINTERLY 3D TRIPLANAR GROTTO ROCK SHADING (evaluated only inside cave/tunnel!) ===
          vec3 intCol = extCol;
          if (interiorMask > 0.005) {
            vec3 rp = vLocalPos;
            float nMacro = fbm3(rp * 0.36);
            float nDetail = noise3(rp * 2.8 + vec3(nMacro * 1.5));
            float crack = rockFracture(rp * 0.48 + vec3(nMacro * 0.45));
            float strataL = smoothstep(0.24, 0.76, sin(rp.y * 3.1 + nMacro * 4.8) * 0.5 + 0.5);

            // Analytical 3D bump gradient -> crisp chiseled rock ridges & crevices!
            float beps = 0.085;
            float h0 = caveRockHeight(rp);
            vec3 bumpGrad = vec3(
              caveRockHeight(rp + vec3(beps, 0.0, 0.0)) - h0,
              caveRockHeight(rp + vec3(0.0, beps, 0.0)) - h0,
              caveRockHeight(rp + vec3(0.0, 0.0, beps)) - h0
            ) / beps;
            vec3 LN_bump = normalize(LN - bumpGrad * 0.34);

            // Rich coastal volcanic grotto stone palette (deep basalt cracks, warm mineral strata, mossy wet rim!)
            vec3 creviceDark = vec3(0.11, 0.14, 0.19);
            vec3 basaltSlate = vec3(0.24, 0.28, 0.34);
            vec3 warmOchre   = vec3(0.46, 0.41, 0.33);
            vec3 shelfStone  = vec3(0.56, 0.50, 0.40);
            vec3 wetMoss     = vec3(0.16, 0.36, 0.28);

            vec3 caveAlbedo = mix(basaltSlate, warmOchre, strataL * 0.62 + nMacro * 0.38);
            caveAlbedo += (nDetail - 0.5) * 0.11;

            // Natural warm carved sandstone character on the dry rock shelf holding the DGX Spark
            float dryShelfMask = smoothstep(-0.1, 0.95, rp.y) * smoothstep(0.32, 0.82, LN.y);
            caveAlbedo = mix(caveAlbedo, shelfStone, dryShelfMask * 0.58);

            // Lush damp coastal grotto moss ribbon right along the calm cave pool waterline!
            float mossBand = smoothstep(-0.35, 0.15, rp.y) * smoothstep(1.05, 0.25, rp.y) * smoothstep(0.18, 0.65, nMacro);
            caveAlbedo = mix(caveAlbedo, wetMoss, mossBand * 0.65);

            // Crisp crevice ambient occlusion inside fractured rock cracks!
            caveAlbedo = mix(caveAlbedo, creviceDark, crack * 0.68);

            // Rich atmospheric cavern lighting (deep cozy indigo shadow floor + warm golden key + emerald crystal glow!)
            vec3 caveLight = vec3(0.12, 0.17, 0.24);
            caveLight += evalCavePointLight(rp, LN_bump, vec3(0.0, 4.4, -1.6), vec3(1.0, 0.90, 0.72), 1.05, 22.0);
            caveLight += evalCavePointLight(rp, LN_bump, vec3(0.45, 2.38, -3.15), vec3(1.0, 0.94, 0.82), 0.95, 11.0);
            caveLight += evalCavePointLight(rp, LN_bump, vec3(0.0, 1.5,  3.2), vec3(0.28, 0.94, 0.82), 0.78 * uCrystalGlowIntensity, 21.0);
            caveLight += evalCavePointLight(rp, LN_bump, vec3(0.38, 1.45, -3.98), vec3(0.55, 1.0, 0.25), 0.24 * uSparkLightIntensity, 3.8);
            caveLight += evalCavePointLight(rp, LN_bump, vec3(0.4, -5.0, 19.2), vec3(0.24, 0.96, 0.82), 1.05 * uCrystalGlowIntensity, 22.0);
            caveLight += evalCavePointLight(rp, LN_bump, vec3(0.9, -4.8, 11.2), vec3(0.28, 0.95, 0.85), 0.85 * uCrystalGlowIntensity, 18.0);

            intCol = caveAlbedo * caveLight;

            // Subtle turquoise water-reflected caustics dancing inside the underwater tunnel & lower wet cave walls!
            if (h < 0.65) {
              float submerge = smoothstep(0.65, -0.35, h);
              float c1 = caustics(vWorldPos.xz * 0.95 + vec2(rp.y * 0.25), uTime);
              intCol += vec3(0.30, 0.88, 0.92) * c1 * submerge * 0.28 * uCausticsIntensity;
            }
          }

          vec3 col = mix(extCol, intCol, interiorMask);

          // === 3. UNIFIED DUAL-REGIME SKY & UNDERWATER FOG (suppress sky wash inside dark air pocket!) ===
          float dist = length(cameraPosition - vWorldPos);
          float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
          vec3 aboveCol = col;
          if (h >= -0.05) {
            float f = (1.0 - exp(-pow(dist * 0.0030, 1.55))) * (1.0 - interiorMask * 0.94);
            aboveCol = mix(col, uSkyFogColor, clamp(f, 0.0, 0.88));
          } else {
            float f = 1.0 - exp(-pow(dist * 0.0095, 1.35));
            aboveCol = mix(col, vec3(0.05, 0.36, 0.58), clamp(f, 0.0, 0.96));
          }
          float dRatio = clamp((depth - 4.0) / 30.0, 0.0, 1.0);
          vec3 uwFog = mix(uUnderwaterFogColor, uDeepFogColor, dRatio);
          float uwF = 1.0 - exp(-pow(dist * 0.0138, 1.48));
          vec3 underCol = mix(col, uwFog, clamp(uwF, 0.0, 1.0));
          col = mix(aboveCol, underCol, uwMix);

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
  }

  /**
   * Find exact exterior hilltop surface height at local (lx, lz) for snapping island palms, sakura & lantern!
   */
  private findExteriorSurfaceY(lx: number, lz: number): number {
    for (let y = 16.0; y >= 1.0; y -= 0.08) {
      if (evalCaveSdf(lx, y, lz) <= 0) {
        return y;
      }
    }
    return 8.0;
  }

  public async load(loader: GLTFLoader): Promise<void> {
    const [caveGltf, sparkGltf, palmAGltf, palmBGltf, sakuraGltf, lanternGltf] = await Promise.all([
      loader.loadAsync('/models/spark_cave.glb'),
      loader.loadAsync('/models/dgx_spark.glb'),
      loader.loadAsync('/models/palm_tree_a.glb'),
      loader.loadAsync('/models/palm_tree_b.glb'),
      loader.loadAsync('/models/sakura_tree.glb'),
      loader.loadAsync('/models/stone_lantern.glb'),
    ]);

    const caveScene = caveGltf.scene;
    stylizeModelBotW(caveScene, {
      outlineThickness: 0.0,
      rimStrength: 0.32,
      causticsScale: 0.52,
      castShadow: false,
      receiveShadow: true,
    });

    // Replace the unified rock island mesh's material with our pixel-smooth archipelago-matching island/cave shader!
    this.caveIslandMat = this.createCaveIslandMaterial();
    caveScene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        const m = mesh.material as THREE.Material;
        if (m && m.name === 'cave_basalt') {
          mesh.material = this.caveIslandMat!;
        }
      }
    });
    this.group.add(caveScene);

    // Crown the sunlit grassy island hilltops with swaying Coconut Palms, Sakura Tree & Stone Lantern
    // (snapped via evalCaveSdf, 5+m above the closed cavern ceiling!) so it blends right into the archipelago!
    const placeSummitProp = (
      template: THREE.Object3D,
      lx: number,
      lz: number,
      rotY: number,
      scale: number,
      yOffset: number,
      outline: number
    ) => {
      const clone = template.clone(true);
      stylizeModelBotW(clone, {
        outlineThickness: outline,
        rimStrength: 0.58,
        causticsScale: 0.0,
      });
      const y = this.findExteriorSurfaceY(lx, lz) + yOffset;
      clone.position.set(lx, y, lz);
      clone.rotation.y = rotY;
      clone.scale.setScalar(scale);
      this.group.add(clone);
    };

    placeSummitProp(sakuraGltf.scene, -1.5, -2.0, 0.8, 1.12, -0.35, 0.022);
    placeSummitProp(palmAGltf.scene, 8.5, 0.5, -0.9, 1.06, -0.35, 0.02);
    placeSummitProp(palmBGltf.scene, -9.0, 2.5, 2.2, 1.04, -0.35, 0.02);
    placeSummitProp(palmAGltf.scene, -3.0, 8.5, 0.4, 0.96, -0.35, 0.02);
    placeSummitProp(lanternGltf.scene, 3.5, 4.0, -0.5, 0.96, -0.12, 0.015);

    const sparkScene = sparkGltf.scene;
    stylizeModelBotW(sparkScene, {
      outlineThickness: 0.006,
      inkColor: '#4a3a1e', // Subtle warm bronze hairline outline (never turning the gold box black!)
      rimStrength: 0.65,
      causticsScale: 0.0, // Dry electronics above the waves — zero underwater caustics!
      castShadow: true,
      receiveShadow: true,
    });
    sparkScene.position.set(0, SPARK_PEDESTAL_TOP_Y, PEDESTAL_LOCAL_Z);
    sparkScene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const m = (obj as THREE.Mesh).material as THREE.MeshToonMaterial;
        if (m && m.name === 'dgx_led') {
          this.ledMat = m;
        } else if (m && (m.name === 'dgx_champagne_gold' || m.name === 'dgx_front_foam')) {
          // Subtle warm satin-gold ambient luster so the champagne-gold chassis gleams cleanly inside the cave!
          m.emissive = new THREE.Color('#443416');
          m.emissiveIntensity = 0.24;
        }
      }
    });
    this.group.add(sparkScene);
  }

  public setActivity(activity: SparkActivity): void {
    this.activity = activity;
  }

  public setSignalBeaconActive(active: boolean): void {
    this.signalBeaconActive = active;
  }

  public update(time: number): void {
    let pulse: number;
    if (this.activity === 'thinking') {
      pulse = 0.5 + 0.5 * Math.sin(time * 9.5);
      this.sparkLight.intensity = 0.35 + pulse * 0.40;
    } else if (this.activity === 'speaking') {
      pulse = 0.5 + 0.35 * Math.sin(time * 13.0) + 0.15 * Math.cos(time * 21.0);
      this.sparkLight.intensity = 0.38 + pulse * 0.32;
    } else {
      pulse = 0.5 + 0.5 * Math.sin(time * 2.2);
      this.sparkLight.intensity = 0.18 + pulse * 0.16;
    }

    if (this.ledMat && 'emissiveIntensity' in this.ledMat) {
      this.ledMat.emissiveIntensity = 0.85 + pulse * (this.activity === 'idle' ? 0.45 : 1.15);
    }
    const crystalPulse = 0.92 + Math.sin(time * 1.8) * 0.16;
    this.entranceGlowLight.intensity = (this.signalBeaconActive ? 2.8 : 1.4) * crystalPulse;
    this.crystalAmbientLight.intensity = 1.85 * crystalPulse;

    if (this.caveIslandMat) {
      this.caveIslandMat.uniforms.uSparkLightIntensity.value = this.sparkLight.intensity;
      this.caveIslandMat.uniforms.uCrystalGlowIntensity.value = crystalPulse;
    }
  }

  public worldToLocal(x: number, z: number): { lx: number; lz: number } {
    const dx = x - SPARK_CAVE_X;
    const dz = z - SPARK_CAVE_Z;
    return {
      lx: dx * this.cosYaw - dz * this.sinYaw,
      lz: dx * this.sinYaw + dz * this.cosYaw,
    };
  }

  public localToWorld(lx: number, lz: number): { x: number; z: number } {
    return {
      x: SPARK_CAVE_X + lx * this.cosYaw + lz * this.sinYaw,
      z: SPARK_CAVE_Z - lx * this.sinYaw + lz * this.cosYaw,
    };
  }

  public isInsideCave(pos: THREE.Vector3): boolean {
    const { lx, lz } = this.worldToLocal(pos.x, pos.z);
    return Math.hypot(lx, lz + 0.6) < 11.2 && pos.y > -9.5 && pos.y < 7.5;
  }

  public isInteractableFrom(pos: THREE.Vector3): boolean {
    if (!this.isInsideCave(pos)) return false;
    return pos.distanceTo(this.sparkWorldPos) <= this.interactRadius;
  }

  /**
   * Compute a cozy cave air-pocket chat framing:
   * - Yuki floats calmly in the glassy cave pool looking warmly up at the dry rock ledge!
   * - Camera hovers cleanly ABOVE the cave pool inside the vaulted rock dome (SDF clearance > 2.5m!)
   *   framing BOTH adorable Yuki AND the gleaming gold DGX Spark sitting dry on its natural stone shelf!
   */
  public computeChatPose(): {
    yukiAnchorPos: THREE.Vector3;
    yukiTargetYaw: number;
    camPos: THREE.Vector3;
    camTarget: THREE.Vector3;
  } {
    // Yuki floats comfortably in the calm cave pool at (lx = -1.05, y = -0.04, lz = +0.05) clear of the rock shelf edge!
    const yw = this.localToWorld(-1.05, 0.05);
    const yukiAnchorPos = new THREE.Vector3(yw.x, -0.04, yw.z);
    const dxToSpark = this.sparkWorldPos.x - yukiAnchorPos.x;
    const dzToSpark = this.sparkWorldPos.z - yukiAnchorPos.z;
    const yukiTargetYaw = Math.atan2(dxToSpark, dzToSpark);

    // Camera cleanly ABOVE water inside the open vaulted cavern air pocket (local (2.05, 1.85, 4.15), SDF > 2.3m!)
    // Aim slightly lower (-0.18) so BOTH Yuki AND the dry golden DGX Spark sit in the upper viewport above the whisper panel!
    const cw = this.localToWorld(2.05, 4.15);
    const camPos = new THREE.Vector3(cw.x, 1.85, cw.z);
    const tw = this.localToWorld(-0.72, -1.95);
    const camTarget = new THREE.Vector3(tw.x, -0.18, tw.z);

    return { yukiAnchorPos, yukiTargetYaw, camPos, camTarget };
  }

  /**
   * Exact 3D SDF collision for Yuki swimming outside the sea-cave island, diving through
   * the submerged crystal-lit underwater tunnel, and surfacing inside the enclosed cavern air pocket!
   */
  public resolveYukiCollision(pos: THREE.Vector3, vel: THREE.Vector3): void {
    const dx = pos.x - SPARK_CAVE_X;
    const dz = pos.z - SPARK_CAVE_Z;
    if (dx * dx + dz * dz > 28.5 * 28.5 || pos.y > 16.5 || pos.y < -30.0) return;

    let { lx, lz } = this.worldToLocal(pos.x, pos.z);
    let ly = pos.y;
    const margin = 0.92;
    let moved = false;

    for (let iter = 0; iter < 2; iter++) {
      const d = evalCaveSdf(lx, ly, lz);
      if (d >= margin) break;

      const eps = 0.18;
      const gx = evalCaveSdf(lx + eps, ly, lz) - evalCaveSdf(lx - eps, ly, lz);
      const gy = evalCaveSdf(lx, ly + eps, lz) - evalCaveSdf(lx, ly - eps, lz);
      const gz = evalCaveSdf(lx, ly, lz + eps) - evalCaveSdf(lx, ly, lz - eps);
      const gl = Math.hypot(gx, gy, gz);
      if (gl < 1e-5) break;

      const nx = gx / gl;
      const ny = gy / gl;
      const nz = gz / gl;
      const push = margin - d;
      lx += nx * push;
      ly += ny * push;
      lz += nz * push;
      moved = true;

      const wnx = nx * this.cosYaw + nz * this.sinYaw;
      const wnz = -nx * this.sinYaw + nz * this.cosYaw;
      const vn = vel.x * wnx + vel.y * ny + vel.z * wnz;
      if (vn < 0) {
        vel.x -= wnx * vn * 1.05;
        vel.y -= ny * vn * 1.05;
        vel.z -= wnz * vn * 1.05;
      }
    }

    // Keep Yuki gently clear of the dry DGX Spark chassis itself perched atop the rock shelf!
    const pdx = lx;
    const pdz = lz - PEDESTAL_LOCAL_Z;
    const pr = Math.hypot(pdx, pdz);
    if (pr < 1.35 && pr > 1e-4 && ly > 0.7 && ly < 2.6) {
      const pushScale = 1.35 / pr;
      lx = pdx * pushScale;
      lz = PEDESTAL_LOCAL_Z + pdz * pushScale;
      moved = true;
    }

    if (moved) {
      const w = this.localToWorld(lx, lz);
      pos.x = w.x;
      pos.y = ly;
      pos.z = w.z;
    }
  }

  /**
   * Keep wandering NPC seals (like Otto!) cleanly outside the exterior sea-cave island!
   */
  public resolveNpcCollision(pos: THREE.Vector3): void {
    const dx = pos.x - SPARK_CAVE_X;
    const dz = pos.z - SPARK_CAVE_Z;
    const r = Math.hypot(dx, dz);
    const minOuterR = 26.8;
    if (r < minOuterR && r > 1e-4) {
      pos.x = SPARK_CAVE_X + (dx / r) * minOuterR;
      pos.z = SPARK_CAVE_Z + (dz / r) * minOuterR;
    }
  }

  /**
   * Keep the third-person orbit camera completely rock-free everywhere near the sea-cave island,
   * inside the submerged underwater tunnel, and inside the enclosed vaulted cavern air pocket!
   */
  public clampCamera(yukiPos: THREE.Vector3, camPos: THREE.Vector3): void {
    const dxY = yukiPos.x - SPARK_CAVE_X;
    const dzY = yukiPos.z - SPARK_CAVE_Z;
    const dxC = camPos.x - SPARK_CAVE_X;
    const dzC = camPos.z - SPARK_CAVE_Z;
    if (dxY * dxY + dzY * dzY > 36 * 36 && dxC * dxC + dzC * dzC > 30 * 30) return;

    const a = this.worldToLocal(yukiPos.x, yukiPos.z);
    const ay = yukiPos.y + 0.55;
    const b = this.worldToLocal(camPos.x, camPos.z);
    const by = camPos.y;

    const margin = 0.62;
    const steps = 10;
    let bestT = 1.0;
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      const sx = a.lx + (b.lx - a.lx) * t;
      const sy = ay + (by - ay) * t;
      const sz = a.lz + (b.lz - a.lz) * t;
      const d = evalCaveSdf(sx, sy, sz);
      if (d < margin) {
        bestT = Math.max(0.18, (i - 1) / steps);
        break;
      }
    }

    let clx = a.lx + (b.lx - a.lx) * bestT;
    let cly = ay + (by - ay) * bestT;
    let clz = a.lz + (b.lz - a.lz) * bestT;

    const dFinal = evalCaveSdf(clx, cly, clz);
    if (dFinal < margin) {
      const eps = 0.16;
      const gx = evalCaveSdf(clx + eps, cly, clz) - evalCaveSdf(clx - eps, cly, clz);
      const gy = evalCaveSdf(clx, cly + eps, clz) - evalCaveSdf(clx, cly - eps, clz);
      const gz = evalCaveSdf(clx, cly, clz + eps) - evalCaveSdf(clx, cly, clz - eps);
      const gl = Math.hypot(gx, gy, gz);
      if (gl > 1e-5) {
        const push = margin - dFinal;
        clx += (gx / gl) * push;
        cly += (gy / gl) * push;
        clz += (gz / gl) * push;
      }
    }

    if (bestT < 1.0 || dFinal < margin) {
      const w = this.localToWorld(clx, clz);
      camPos.x = w.x;
      camPos.y = cly;
      camPos.z = w.z;
    }
  }
}
