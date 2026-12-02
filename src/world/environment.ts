import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { SharedOceanUniforms, stylizeModelBotW } from '../shaders/toonMaterial';
import { OceanParticles } from './particles';
import {
  SPARK_CAVE_X,
  SPARK_CAVE_Z,
  SPARK_CAVE_YAW,
} from './sparkCave';
import {
  WORMHOLE_CAVE_X,
  WORMHOLE_CAVE_Z,
  WORMHOLE_CAVE_YAW,
} from './wormholeCave';

const CAVE_COS_YAW = Math.cos(SPARK_CAVE_YAW);
const CAVE_SIN_YAW = Math.sin(SPARK_CAVE_YAW);
const WH_COS_YAW = Math.cos(WORMHOLE_CAVE_YAW);
const WH_SIN_YAW = Math.sin(WORMHOLE_CAVE_YAW);

export const WORLD_SIZE = 440;

function smoothstepJS(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Unified multi-depth ocean & archipelago terrain height function shared across
 * terrain mesh, shoreline foam heightmap, island props, corals, kelp, camera, and Yuki!
 *
 * Range:
 *  +13.5m : Sakura Sea-Stack Islet peak
 *  +9.5m  : Shrine Island ("Miyajima Cove")
 *  +6.8m  : Coconut Palm Atoll ("Minami Pier")
 *  +3.8m  : Mini Palm Sandbar
 *  -2m..-10m  : Sunlit Coral Shallows & Lagoons
 *  -12m..-22m : Stepped Reef Terraces, Sunken Shrine Floor & Volcanic Sea-Mounts
 *  -24m..-36m : Deep Bioluminescent Abyssal Trench!
 */
export function getSeabedHeight(x: number, z: number): number {
  const r = Math.hypot(x, z);

  // 1. Broad regional depth gradient:
  //    Southern/central shallows (~ -9.5m) stepping smoothly into deeper northern/western waters (~ -18.5m)
  const northDeep = smoothstepJS(-12, 48, z - x * 0.25);
  let h = -9.6 - northDeep * 9.2;

  // Natural sandy seabed undulations & stepped terrace shelves
  const dunes =
    Math.sin(x * 0.038) * Math.cos(z * 0.036) * 2.2 +
    Math.sin(x * 0.095 + z * 0.082) * 0.95 +
    Math.cos(x * 0.021 - z * 0.028) * 1.8;
  h += dunes;

  // Crisp terraced reef shelf steps underwater for dramatic BotW cliff ledges!
  if (h < -7.5) {
    const stepWave = Math.sin(h * 0.65) * 0.85;
    h += stepWave;
  }

  // 2. UNDERWATER LANDSCAPES & BIOMES:
  // A) Deep Abyssal Trench & Bioluminescent Chasm around (-54, +46), plunging down to -36m!
  const trenchDx = (x + 54) * 0.92;
  const trenchDz = (z - 46) * 1.08;
  const trenchDist2 = trenchDx * trenchDx + trenchDz * trenchDz;
  const trench = -22.5 * Math.exp(-trenchDist2 / (33 * 33));
  h += trench;

  // Secondary narrow canyon fissure curving south from the trench toward (-36, +12)
  const canyonD2 = ((x + 36) / 16) ** 2 + ((z - 12) / 28) ** 2;
  h -= 9.5 * Math.exp(-canyonD2);

  // B) Sunken Japanese Shrine Basin ("Ryugu-jo" floor) around (58, +32) ~ flat -21m terrace!
  const sunkenD2 = ((x - 58) ** 2 + (z - 32) ** 2) / (26 * 26);
  const sunkenFactor = Math.exp(-sunkenD2);
  h = h * (1 - sunkenFactor * 0.72) + -21.5 * (sunkenFactor * 0.72);

  // C) Shallow Sunlit Coral Sandbars & Reef Plateaus
  const reefCenter = 4.2 * Math.exp(-(((x + 4) ** 2 + (z + 6) ** 2) / (20 * 20)));
  const reefSouth = 4.6 * Math.exp(-(((x - 10) ** 2 + (z + 42) ** 2) / (24 * 24)));
  // D) Dramatic Volcanic Sea-Mount rising sharply from deep waters at (-68, +4) & (-10, +22)!
  const seamount1 = 13.5 * Math.exp(-(((x + 68) ** 2 + (z - 4) ** 2) / (15 * 15)));
  const seamount2 = 9.2 * Math.exp(-(((x + 8) ** 2 + (z - 22) ** 2) / (14 * 14)));
  h += reefCenter + reefSouth + seamount1 + seamount2;

  // 3. FOUR SURFACE TROPICAL-JAPANESE ISLANDS (smoothly rising above y = 0!)
  // Island 1: Shrine Island ("Miyajima Cove") cleanly centered at (42, -40), beach around r~19m,
  // leaving wide open turquoise shallow water at (18, -18) for the Giant Floating Sea Torii!
  const i1r2 = ((x - 42) / 18.5) ** 2 + ((z + 40) / 17.5) ** 2;
  h += 19.5 * Math.exp(-i1r2 * 1.25);
  // Smooth flat summit plateau at (42, -40) so the Japanese Shrine Pavilion sits 100% level!
  const shrineTopMask = Math.exp(-(((x - 42) ** 2 + (z + 40) ** 2) / (10.5 * 10.5)));
  h = h * (1 - shrineTopMask * 0.78) + 8.6 * (shrineTopMask * 0.78);
  // Gentle flat beach terrace at (32, -30) for the pathway Torii gate!
  const shrinePathMask = Math.exp(-(((x - 32) ** 2 + (z + 30) ** 2) / (5.5 * 5.5)));
  h = h * (1 - shrinePathMask * 0.55) + 4.2 * (shrinePathMask * 0.55);

  // Island 2: Coconut Palm Atoll ("Minami Pier") at (-48, -24), flat sandy crest + east pier cove!
  const i2Main = ((x + 49) / 18) ** 2 + ((z + 24) / 16.5) ** 2;
  const i2Arm = ((x + 42) / 12) ** 2 + ((z + 36) / 10.5) ** 2;
  const i2Lagoon = ((x + 31) / 11) ** 2 + ((z + 22) / 11) ** 2;
  h += 16.2 * Math.exp(-i2Main * 1.25) + 8.0 * Math.exp(-i2Arm * 1.35) - 3.6 * Math.exp(-i2Lagoon * 1.4);
  // Flat sandy clearing right behind the pier for the welcoming Atoll Torii!
  const atollClearMask = Math.exp(-(((x + 44) ** 2 + (z + 23) ** 2) / (6.0 * 6.0)));
  h = h * (1 - atollClearMask * 0.65) + 4.4 * (atollClearMask * 0.65);

  // Island 3: Sakura Island ("Matsushima Knoll") at (14, 62):
  // Broad turquoise lagoon shoal & gentle golden sandy beach rising to a lush +10.5m sakura hill!
  const i3Shoal = ((x - 15.5) / 29.0) ** 2 + ((z - 60.5) / 27.0) ** 2;
  const i3Main = ((x - 14.0) / 16.5) ** 2 + ((z - 62.0) / 15.5) ** 2;
  const i3Sub = ((x - 23.0) / 11.5) ** 2 + ((z - 54.5) / 11.0) ** 2;
  h += 19.2 * Math.exp(-i3Shoal * 1.1) + 9.2 * Math.exp(-i3Main * 1.25) + 4.8 * Math.exp(-i3Sub * 1.3);

  // Island 4: Mini Palm Sandbar Islet at (-24, -68), postcard-perfect +3.8m sandbar!
  const i4d2 = ((x + 24) / 13.5) ** 2 + ((z + 68) / 11.5) ** 2;
  h += 13.4 * Math.exp(-i4d2 * 1.25);

  // Secret Spark Cave Volcanic Sea-Mountain (-28, 26):
  // 1) Gently buttress the deep trench seabed beneath the sea-mountain foundation (r <= 27m)
  //    so its -27.5m basalt rock skirt is ALWAYS buried 5+ meters underground on all 360°!
  const caveDx = x - SPARK_CAVE_X;
  const caveDz = z - SPARK_CAVE_Z;
  const caveDist = Math.hypot(caveDx, caveDz);
  const caveBaseMask = 1.0 - smoothstepJS(21.0, 32.0, caveDist);
  if (caveBaseMask > 0.001 && h < -22.5) {
    h = h * (1 - caveBaseMask) + -22.5 * caveBaseMask;
  }
  // 2) Keep seabed beneath the cave pool & submerged entrance tunnel approach at ~ -11.5m
  //    (below the -8.4m rock floor!) so OceanSurface renders clear turquoise water and the tunnel mouth is wide open.
  const clx = caveDx * CAVE_COS_YAW - caveDz * CAVE_SIN_YAW;
  const clz = caveDx * CAVE_SIN_YAW + caveDz * CAVE_COS_YAW;
  const cavePoolMask = Math.exp(-((caveDist / 16.0) ** 2) * 1.5);
  const tunnelApproachMask = Math.exp(-(((clx / 7.5) ** 2) + (((clz - 19.0) / 10.5) ** 2)) * 1.35);
  const basinMask = Math.max(cavePoolMask * 0.78, tunnelApproachMask * 0.68);
  if (basinMask > 0.001 && h > -11.5) {
    h = h * (1 - basinMask) + -11.5 * basinMask;
  }
  // 3) Strictly inside the dry back-wall rock shelf footprint (local lx in [-3.3,+3.3], lz in [-8.4,-3.2]),
  //    lift terrain to +0.75m (below the +1.24m volcanic rock top, above waterline!) so OceanSurface
  //    cleanly discards water inside the dry rock shelf and laps soft foam along its rocky shore!
  if (caveDist < 12.5) {
    const shelfR2 = (clx / 3.25) ** 2 + ((clz + 5.75) / 2.35) ** 2;
    const shelfMask = Math.exp(-shelfR2 * 1.9);
    if (shelfMask > 0.001) {
      h = h * (1 - shelfMask) + 0.75 * shelfMask;
    }
  }

  // Secret Relativity Wormhole Cave Sea-Mountain (38, 8):
  // 1) Buttress deep foundation outside so rock skirt is rooted solidly into the seabed.
  const whDx = x - WORMHOLE_CAVE_X;
  const whDz = z - WORMHOLE_CAVE_Z;
  const whDist = Math.hypot(whDx, whDz);
  const whBaseMask = 1.0 - smoothstepJS(20.0, 30.0, whDist);
  if (whBaseMask > 0.001 && h < -22.5) {
    h = h * (1 - whBaseMask) + -22.5 * whBaseMask;
  }
  // 2) Carve a full 100%-weight deep seabed trough (-17.5m) beneath BOTH the vaulted cavern
  //    AND the entire submerged entrance tunnel approach so ZERO sand EVER blocks the archway!
  const wlx = whDx * WH_COS_YAW - whDz * WH_SIN_YAW;
  const wlz = whDx * WH_SIN_YAW + whDz * WH_COS_YAW;
  const whPoolMask = 1.0 - smoothstepJS(10.5, 19.5, whDist);
  const whTunnelX = 1.0 - smoothstepJS(5.8, 12.5, Math.abs(wlx));
  const whTunnelZ = smoothstepJS(1.5, 6.5, wlz) * (1.0 - smoothstepJS(23.5, 34.0, wlz));
  const whBasinMask = Math.max(whPoolMask, whTunnelX * whTunnelZ);
  if (whBasinMask > 0.001 && h > -17.5) {
    h = h * (1 - whBasinMask) + -17.5 * whBasinMask;
  }

  // Gentle deep-ocean outer drop-off beyond playable radius 155m so horizon feels endless
  const outer = smoothstepJS(148, 215, r);
  h = h * (1 - outer) + -26.0 * outer;

  return Math.max(-37.5, Math.min(14.5, h));
}

export interface BubbleGeyser {
  pos: THREE.Vector3;
  radius: number;
  emitTimer: number;
}

export interface ReefObstacle {
  pos: THREE.Vector3;
  radius: number;
}

export class OceanEnvironment {
  public readonly group = new THREE.Group();
  public readonly geysers: BubbleGeyser[] = [];
  public readonly obstacles: ReefObstacle[] = [];
  private kelpMat!: THREE.ShaderMaterial;
  private sunbeamMeshes: THREE.Mesh[] = [];

  constructor() {
    this.bakeHeightMapTexture();
    this.buildTerrain();
    this.buildVolumetricSunbeams();
    this.buildKelpForest();
    this.buildGeysers();
  }

  /**
   * Bake a 256x256 heightmap DataTexture from getSeabedHeight(x, z) so the ocean surface
   * shader can render exact shallow mint-turquoise lagoons, deep indigo abyssal trenches,
   * and animated white shoreline surf foam lapping around every island beach!
   */
  private bakeHeightMapTexture(): void {
    const res = 256;
    const data = new Uint8Array(res * res * 4);
    for (let j = 0; j < res; j++) {
      const z = ((j / (res - 1)) - 0.5) * WORLD_SIZE;
      for (let i = 0; i < res; i++) {
        const x = ((i / (res - 1)) - 0.5) * WORLD_SIZE;
        const h = getSeabedHeight(x, z);
        // Encode height [-40, +24] -> [0, 255] with 16-bit precision across R and G!
        const norm = Math.max(0, Math.min(1, (h + 40.0) / 64.0));
        const q = Math.round(norm * 65535);
        const hi = (q >> 8) & 0xff;
        const lo = q & 0xff;
        const idx = (j * res + i) * 4;
        data[idx + 0] = hi;
        data[idx + 1] = lo;
        data[idx + 2] = 0;
        data[idx + 3] = 255;
      }
    }
    const tex = new THREE.DataTexture(data, res, res, THREE.RGBAFormat);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    SharedOceanUniforms.uHeightMap.value = tex;
    SharedOceanUniforms.uWorldSize.value = WORLD_SIZE;
  }

  private buildTerrain(): void {
    const segs = 220;
    const geo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, segs, segs);
    geo.rotateX(-Math.PI / 2);

    const posAttr = geo.attributes.position;
    for (let i = 0; i < posAttr.count; i++) {
      const x = posAttr.getX(i);
      const z = posAttr.getZ(i);
      posAttr.setY(i, getSeabedHeight(x, z));
    }
    geo.computeVertexNormals();

    // Unified BotW Terrain Shader:
    // - Underwater: golden shallow coral sand -> turquoise shelves -> deep sapphire-slate trench rock + caustics!
    // - Shoreline: wet glistening dark-gold sand -> sunlit dry tropical beach sand!
    // - Island Hills: BotW emerald-lime painterly grass on slopes + warm volcanic cliff rock on crags!
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uSunDir: SharedOceanUniforms.uSunDir,
        uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
        uDeepFogColor: SharedOceanUniforms.uDeepFogColor,
        uSkyFogColor: SharedOceanUniforms.uSkyFogColor,
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
        uCausticsIntensity: SharedOceanUniforms.uCausticsIntensity,
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorldPos;
        varying vec3 vNormal;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vNormal = normalize(mat3(modelMatrix) * normal);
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

        varying vec3 vWorldPos;
        varying vec3 vNormal;

        float caustics(vec2 p, float t) {
          vec2 p1 = p * 0.34 + vec2(t * 0.13, t * 0.08);
          vec2 p2 = p * 0.44 - vec2(t * 0.10, -t * 0.12);
          float a = sin(p1.x * 2.1 + sin(p1.y * 1.7 + t * 0.85));
          float b = sin(p2.y * 2.3 + cos(p2.x * 1.9 - t * 0.72));
          float c = sin((p1.x + p2.y) * 1.5 - t * 0.6);
          return pow(clamp(1.0 - abs(a + b + c * 0.55) * 0.52, 0.0, 1.0), 3.0);
        }

        void main() {
          vec3 N = normalize(vNormal);
          vec3 L = normalize(uSunDir);
          float h = vWorldPos.y;
          float slope = 1.0 - clamp(N.y, 0.0, 1.0);
          float grain = sin(vWorldPos.x * 0.48) * cos(vWorldPos.z * 0.48) * 0.5 + 0.5;
          float fineGrain = sin(vWorldPos.x * 1.9 + vWorldPos.z * 1.4) * 0.5 + 0.5;

          vec3 albedo;
          float isLand = smoothstep(-0.25, 0.35, h);

          // === UNDERWATER SEABED BIOME COLORS ===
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

          // === ABOVE-WATER TROPICAL JAPANESE ISLAND BIOME COLORS ===
          vec3 wetBeach   = vec3(0.66, 0.56, 0.38);
          vec3 dryBeach   = vec3(0.92, 0.84, 0.61);
          vec3 botwGrass1 = vec3(0.34, 0.69, 0.31);
          vec3 botwGrass2 = vec3(0.49, 0.78, 0.34);
          // Warm sunlit BotW coastal sandstone/limestone cliff rock (never cool/purplish!)
          vec3 cliffWarm  = vec3(0.66, 0.60, 0.49);
          vec3 cliffShade = vec3(0.50, 0.47, 0.39);

          vec3 beachCol = mix(wetBeach, dryBeach, smoothstep(0.05, 0.95, h));
          vec3 grassCol = mix(botwGrass1, botwGrass2, clamp(grain * 0.7 + fineGrain * 0.3, 0.0, 1.0));
          vec3 landTop  = mix(beachCol, grassCol, smoothstep(1.45, 2.75, h + (grain - 0.5) * 0.35));
          float strata  = sin(h * 2.1 + grain * 2.2) * 0.5 + 0.5;
          vec3 rockCol  = mix(cliffShade, cliffWarm, strata);
          // Protect the golden beach line (h < 1.7m) so steep island slopes NEVER erase the shoreline sand!
          float rockMask = smoothstep(0.32, 0.56, slope) * smoothstep(1.65, 3.2, h);
          vec3 landAlbedo = mix(landTop, rockCol, rockMask);

          albedo = mix(uwAlbedo, landAlbedo, isLand);
          vec3 Nuse = normalize(mix(Nuw, N, isLand));

          // Soft-stepped BotW cel-shading
          float ndl = dot(Nuse, L) * 0.5 + 0.5;
          float cel = smoothstep(0.32, 0.42, ndl) * 0.38 + smoothstep(0.68, 0.78, ndl) * 0.16 + 0.44;
          vec3 col = albedo * cel;

          // Cool ocean/sky shadow tinting (cerulean shadow underwater, crisp sky-blue shadow on islands!)
          vec3 shadowMult = mix(vec3(0.70, 0.88, 1.16), vec3(0.78, 0.86, 1.06), isLand);
          col = mix(col * shadowMult, col, smoothstep(0.32, 0.58, ndl));

          // Animated underwater caustics (ONLY below waterline y < 0.15!)
          if (h < 0.25) {
            float submerge = smoothstep(0.20, -0.35, h);
            vec2 cUV = vWorldPos.xz - L.xz * (h / max(L.y, 0.25));
            float c1 = caustics(cUV, uTime);
            float c2 = caustics(cUV * 1.48 + vec2(4.2, -1.9), uTime * 1.16);
            float depthFade = exp(-depth * 0.055);
            float cVal = (c1 * 0.70 + c2 * 0.42) * submerge * depthFade * smoothstep(0.2, 0.85, Nuse.y) * uCausticsIntensity;
            col += vec3(0.46, 0.90, 0.96) * cVal * 0.54;
          }

          // Subtle wet-shoreline specular sheen on beach waves edge!
          if (h > -0.1 && h < 0.85) {
            float wetBand = (1.0 - smoothstep(0.05, 0.85, h)) * smoothstep(-0.1, 0.05, h);
            vec3 V = normalize(cameraPosition - vWorldPos);
            vec3 H = normalize(L + V);
            float wetSpec = pow(max(dot(N, H), 0.0), 36.0) * wetBand * 0.32;
            col += vec3(1.0, 0.97, 0.88) * wetSpec;
          }

          // Stylized Dual-Regime Depth & Sky Fog (smoothly blended across live waterline!)
          float dist = length(cameraPosition - vWorldPos);
          float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
          vec3 aboveCol = col;
          if (h >= -0.05) {
            // Crisp sunlit BotW coastal sky fog on islands!
            float f = 1.0 - exp(-pow(dist * 0.0030, 1.55));
            aboveCol = mix(col, uSkyFogColor, clamp(f, 0.0, 0.88));
          } else {
            // Underwater terrain viewed down through the surface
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

    const terrain = new THREE.Mesh(geo, mat);
    terrain.receiveShadow = true;
    this.group.add(terrain);
  }

  private buildVolumetricSunbeams(): void {
    // 32 diagonal volumetric underwater sunbeams in the sunlit shallow & mid-depth zones!
    const beamGeo = new THREE.CylinderGeometry(1.1, 4.8, 28, 12, 1, true);
    const beamMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        varying vec3 vNormal;
        varying vec3 vWorldPos;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vNormal = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform float uCameraUnderWater;
        varying vec2 vUv;
        varying vec3 vNormal;
        varying vec3 vWorldPos;
        void main() {
          if (uCameraUnderWater < 0.05) discard;
          vec3 V = normalize(cameraPosition - vWorldPos);
          float edgeSoft = pow(abs(dot(normalize(vNormal), V)), 1.65);
          float vertFade = smoothstep(0.0, 0.45, vUv.y) * smoothstep(1.0, 0.82, vUv.y);
          float shimmer = 0.65 + 0.35 * sin(vUv.x * 18.84 + uTime * 0.9 + vWorldPos.x * 0.12);
          float distFade = smoothstep(105.0, 18.0, length(cameraPosition - vWorldPos));
          float alpha = edgeSoft * vertFade * shimmer * distFade * 0.105 * uCameraUnderWater;
          vec3 col = mix(vec3(0.42, 0.95, 1.0), vec3(1.0, 0.98, 0.84), vUv.y * 0.55);
          gl_FragColor = vec4(col, alpha);
        }
      `,
    });

    const sunDir = SharedOceanUniforms.uSunDir.value;
    const tiltAxis = new THREE.Vector3(0, 1, 0).cross(sunDir).normalize();
    const tiltAng = Math.acos(Math.min(1, Math.max(-1, sunDir.y))) * 0.55;

    let placed = 0;
    for (let i = 0; i < 60 && placed < 32; i++) {
      const ang = i * 2.39996;
      const rad = 6 + Math.sqrt(i) * 16.5;
      const x = Math.cos(ang) * rad;
      const z = Math.sin(ang) * rad;
      // Only place underwater sunbeams where ocean is deep enough (and clear of both sea-cave mountains!)
      if (
        getSeabedHeight(x, z) > -4.5 ||
        Math.hypot(x - SPARK_CAVE_X, z - SPARK_CAVE_Z) < 27.5 ||
        Math.hypot(x - WORMHOLE_CAVE_X, z - WORMHOLE_CAVE_Z) < 26.5
      )
        continue;
      const mesh = new THREE.Mesh(beamGeo, beamMat);
      mesh.position.set(x, -12.5, z);
      mesh.quaternion.setFromAxisAngle(tiltAxis, -tiltAng);
      const sc = 0.75 + (i % 5) * 0.28;
      mesh.scale.set(sc, 1.0 + (i % 3) * 0.22, sc);
      mesh.renderOrder = 8;
      this.sunbeamMeshes.push(mesh);
      this.group.add(mesh);
      placed++;
    }
  }

  private buildKelpForest(): void {
    const segs = 14;
    const bladeGeo = new THREE.PlaneGeometry(0.46, 8.5, 2, segs);
    bladeGeo.translate(0, 4.25, 0);
    const pa = bladeGeo.attributes.position;
    for (let i = 0; i < pa.count; i++) {
      const y = pa.getY(i);
      const t = y / 8.5;
      const widthScale = Math.sin(Math.min(1, t * 0.92 + 0.08) * Math.PI) * 1.15;
      pa.setX(i, pa.getX(i) * widthScale);
      pa.setZ(i, Math.sin(t * Math.PI * 3.2) * 0.15);
    }
    bladeGeo.computeVertexNormals();

    this.kelpMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uSunDir: SharedOceanUniforms.uSunDir,
        uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
        uDeepFogColor: SharedOceanUniforms.uDeepFogColor,
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
      },
      vertexShader: /* glsl */ `
        uniform float uTime;
        varying vec2 vUv;
        varying vec3 vWorldPos;
        varying vec3 vNormal;
        void main() {
          vUv = uv;
          vec3 p = position;
          float h = clamp(uv.y, 0.0, 1.0);
          float phase = instanceMatrix[3][0] * 0.25 + instanceMatrix[3][2] * 0.31;
          p.x += sin(uTime * 1.25 + phase + h * 3.8) * 0.72 * h * h;
          p.z += cos(uTime * 0.95 + phase * 1.3 + h * 3.2) * 0.50 * h * h;

          vec4 wp = modelMatrix * instanceMatrix * vec4(p, 1.0);
          vWorldPos = wp.xyz;
          vNormal = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uSunDir;
        uniform vec3 uUnderwaterFogColor;
        uniform vec3 uDeepFogColor;
        uniform float uCameraUnderWater;
        varying vec2 vUv;
        varying vec3 vWorldPos;
        varying vec3 vNormal;
        void main() {
          float depth = max(0.0, -vWorldPos.y);
          vec3 shallowKelp = mix(vec3(0.11, 0.42, 0.34), vec3(0.46, 0.80, 0.42), pow(vUv.y, 0.85));
          vec3 deepKelp    = mix(vec3(0.06, 0.28, 0.36), vec3(0.22, 0.66, 0.56), pow(vUv.y, 0.85));
          vec3 baseCol = mix(shallowKelp, deepKelp, smoothstep(14.0, 28.0, depth));

          vec3 V = normalize(cameraPosition - vWorldPos);
          vec3 L = normalize(uSunDir);
          float backlit = pow(max(dot(-V, L), 0.0), 3.0) * 0.42 * exp(-depth * 0.04);
          float cel = smoothstep(-0.2, 0.5, abs(dot(normalize(vNormal), L))) * 0.38 + 0.66;
          vec3 col = baseCol * cel + vec3(0.45, 0.90, 0.52) * backlit * vUv.y;

          float dist = length(cameraPosition - vWorldPos);
          float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
          if (uwMix > 0.005) {
            float dRatio = clamp((depth - 4.0) / 30.0, 0.0, 1.0);
            vec3 uwFog = mix(uUnderwaterFogColor, uDeepFogColor, dRatio);
            float f = 1.0 - exp(-pow(dist * 0.0138, 1.48));
            col = mix(col, uwFog, clamp(f, 0.0, 0.96) * uwMix);
          }
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    // 1160 lush kelp fronds spanning inner groves, island cliff drop-offs, deep trench & outer reefs!
    const count = 1160;
    const inst = new THREE.InstancedMesh(bladeGeo, this.kelpMat, count);
    const dummy = new THREE.Object3D();

    const groveCenters = [
      { x: -34, z: 22, r: 22 },   // Abyssal canyon rim kelp forest
      { x: -58, z: 30, r: 20 },   // Deep trench towering kelp cathedral
      { x: -64, z: 4,  r: 18 },   // Volcanic sea-mount kelp cloak
      { x: -8,  z: 22, r: 16 },   // Mid-lagoon sea-mount grove
      { x: 42,  z: 24, r: 22 },   // Sunken shrine perimeter kelp
      { x: 24,  z: 48, r: 18 },   // Sakura island slope drop-off
      { x: -16, z: -38, r: 18 },  // Southern reef fringe
      { x: 82,  z: -24, r: 22 },  // Eastern outer channel kelp grove
      { x: -84, z: -36, r: 22 },  // Western Atoll outer kelp forest
      { x: -24, z: 92,  r: 22 },  // Northern Sakura deep kelp wall
      { x: 76,  z: 68,  r: 22 },  // Far northeast basin kelp
      { x: 18,  z: -92, r: 20 },  // Far south sunlit kelp ribbons
    ];

    let seed = 1337;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    let placed = 0;
    for (let i = 0; i < count * 2 && placed < count; i++) {
      const g = groveCenters[i % groveCenters.length];
      const ang = rand() * Math.PI * 2;
      const rad = Math.sqrt(rand()) * g.r;
      const x = g.x + Math.cos(ang) * rad;
      const z = g.z + Math.sin(ang) * rad;
      const y = getSeabedHeight(x, z);
      // Only grow underwater with clearance below surface (and never inside either sea-cave mountain!)
      if (
        y > -3.8 ||
        Math.hypot(x - SPARK_CAVE_X, z - SPARK_CAVE_Z) < 27.0 ||
        Math.hypot(x - WORMHOLE_CAVE_X, z - WORMHOLE_CAVE_Z) < 26.0
      )
        continue;

      const maxH = Math.max(0.45, Math.min(2.05, (-y - 1.8) / 8.5));
      dummy.position.set(x, y - 0.15, z);
      dummy.rotation.set((rand() - 0.5) * 0.14, rand() * Math.PI * 2, (rand() - 0.5) * 0.14);
      dummy.scale.set(0.8 + rand() * 0.7, maxH * (0.52 + rand() * 0.5), 1.0);
      dummy.updateMatrix();
      inst.setMatrixAt(placed++, dummy.matrix);
    }
    inst.count = placed;
    inst.instanceMatrix.needsUpdate = true;
    inst.frustumCulled = false;
    this.group.add(inst);
  }

  private buildGeysers(): void {
    // Natural sculpted volcanic hydrothermal vents (organic rocky mound clusters — NO artificial floating rings!)
    const ventPositions = [
      new THREE.Vector3(6, 0, -14),    // Sunlit lagoon vent
      new THREE.Vector3(-24, 0, -4),   // Canyon edge updraft (clear of Spark Cave mountain!)
      new THREE.Vector3(-52, 0, 44),   // Deep Abyssal Trench hydrothermal vent!
      new THREE.Vector3(-42, 0, 54),   // Deep Abyssal Trench twin vent!
      new THREE.Vector3(46, 0, 26),    // Sunken Shrine thermal vent!
    ];

    // Sculpt an organic bumpy volcanic boulder geometry reused in natural rock rings around each vent fissure
    const rockGeo = new THREE.SphereGeometry(1, 14, 10);
    const rpa = rockGeo.attributes.position;
    for (let i = 0; i < rpa.count; i++) {
      const vx = rpa.getX(i);
      const vy = rpa.getY(i);
      const vz = rpa.getZ(i);
      const n = 1.0 + 0.18 * Math.sin(vx * 3.4 + vy * 2.6) * Math.cos(vz * 3.1);
      rpa.setXYZ(i, vx * n, vy * n * 0.72, vz * n);
    }
    rockGeo.computeVertexNormals();

    const ventRockMat = new THREE.MeshStandardMaterial({ color: '#4f6b78' });
    const innerCreviceMat = new THREE.MeshStandardMaterial({ color: '#1d3242' });
    const ventGroup = new THREE.Group();

    let vSeed = 9182;
    const vRand = () => {
      vSeed = (vSeed * 16807) % 2147483647;
      return (vSeed - 1) / 2147483646;
    };

    for (const p of ventPositions) {
      p.y = getSeabedHeight(p.x, p.z);
      if (p.y > -4.0) continue;

      // Dark recessed fissure core tucked naturally into the sand
      const core = new THREE.Mesh(rockGeo, innerCreviceMat);
      core.position.set(p.x, p.y + 0.12, p.z);
      core.scale.set(0.75, 0.35, 0.75);
      ventGroup.add(core);

      // Ring of 6 organic weathered reef stones framing the bubble vent naturally
      for (let k = 0; k < 6; k++) {
        const a = (k / 6) * Math.PI * 2 + (vRand() - 0.5) * 0.35;
        const rad = 0.72 + vRand() * 0.38;
        const stone = new THREE.Mesh(rockGeo, ventRockMat);
        const sx = 0.52 + vRand() * 0.42;
        const sy = 0.42 + vRand() * 0.48;
        const sz = 0.52 + vRand() * 0.42;
        stone.position.set(p.x + Math.cos(a) * rad, p.y + sy * 0.28, p.z + Math.sin(a) * rad);
        stone.rotation.set((vRand() - 0.5) * 0.4, vRand() * Math.PI * 2, (vRand() - 0.5) * 0.4);
        stone.scale.set(sx, sy, sz);
        ventGroup.add(stone);
      }

      this.geysers.push({ pos: p.clone(), radius: 3.0, emitTimer: Math.random() * 0.2 });
    }

    stylizeModelBotW(ventGroup, { outlineThickness: 0.02, rimStrength: 0.45, causticsScale: 0.78 });
    this.group.add(ventGroup);
  }

  /**
   * Load all sculpted underwater coral/ruin props AND surface island palm trees,
   * Japanese Torii gates, coastal shrine pavilion, wooden pier, sakura trees, & stone lanterns!
   */
  public async loadProps(loader: GLTFLoader): Promise<void> {
    const [
      stagGltf,
      tableGltf,
      brainGltf,
      archGltf,
      deepGlowGltf,
      palmAGltf,
      palmBGltf,
      toriiGltf,
      shrineGltf,
      lanternGltf,
      sakuraGltf,
      pierGltf,
    ] = await Promise.all([
      loader.loadAsync('/models/coral_staghorn.glb'),
      loader.loadAsync('/models/coral_table.glb'),
      loader.loadAsync('/models/coral_brain.glb'),
      loader.loadAsync('/models/ruin_arch.glb'),
      loader.loadAsync('/models/deep_glow_coral.glb'),
      loader.loadAsync('/models/palm_tree_a.glb'),
      loader.loadAsync('/models/palm_tree_b.glb'),
      loader.loadAsync('/models/japanese_torii.glb'),
      loader.loadAsync('/models/japanese_shrine.glb'),
      loader.loadAsync('/models/stone_lantern.glb'),
      loader.loadAsync('/models/sakura_tree.glb'),
      loader.loadAsync('/models/wooden_pier.glb'),
    ]);

    const placeModel = (
      template: THREE.Object3D,
      x: number,
      z: number,
      opts: {
        yOffset?: number;
        fixedY?: number;
        rotY?: number;
        tiltX?: number;
        tiltZ?: number;
        scale?: number;
        outline?: number;
        tint?: THREE.ColorRepresentation;
        obstacleRadius?: number;
        caustics?: number;
      } = {}
    ) => {
      const clone = template.clone(true);
      stylizeModelBotW(clone, {
        outlineThickness: opts.outline ?? 0.018,
        tintColor: opts.tint,
        rimStrength: 0.58,
        causticsScale: opts.caustics ?? 0.72,
      });
      const y = opts.fixedY !== undefined ? opts.fixedY : getSeabedHeight(x, z) + (opts.yOffset ?? 0);
      clone.position.set(x, y, z);
      clone.rotation.set(opts.tiltX ?? 0, opts.rotY ?? 0, opts.tiltZ ?? 0);
      clone.scale.setScalar(opts.scale ?? 1.0);
      this.group.add(clone);

      if (opts.obstacleRadius && opts.obstacleRadius > 0) {
        this.obstacles.push({
          pos: new THREE.Vector3(x, y + opts.obstacleRadius * 0.7, z),
          radius: opts.obstacleRadius,
        });
      }
      return clone;
    };

    // Keep clear exclusion zones around architectural landmarks & both sea-cave mountains!
    const clearZones: Array<{ x: number; z: number; r: number }> = [
      { x: SPARK_CAVE_X, z: SPARK_CAVE_Z, r: 29.5 },
      { x: WORMHOLE_CAVE_X, z: WORMHOLE_CAVE_Z, r: 28.0 },
    ];
    const isClearForFoliage = (x: number, z: number) =>
      clearZones.every((c) => Math.hypot(x - c.x, z - c.z) >= c.r);

    // =========================================================================
    // 1. SURFACE TROPICAL-JAPANESE ISLANDS (Palms, Coconuts, Torii, Shrine, Pier, Sakura!)
    // =========================================================================

    // --- ISLAND 1: SHRINE ISLAND ("Miyajima Cove" centered at (42, -40)) ---
    // Iconic Giant Floating Vermilion Sea Torii Gate standing proudly in OPEN turquoise shallow water
    // ~15m offshore in front of Shrine Island's sandy beach! Swim right underneath OR breach through!
    const seaToriiX = 18;
    const seaToriiZ = -18;
    const seaToriiFloor = getSeabedHeight(seaToriiX, seaToriiZ);
    placeModel(toriiGltf.scene, seaToriiX, seaToriiZ, {
      fixedY: Math.min(-2.2, seaToriiFloor + 0.6),
      rotY: -Math.PI * 0.25,
      scale: 1.36,
      outline: 0.028,
      caustics: 0.45,
    });
    clearZones.push({ x: seaToriiX, z: seaToriiZ, r: 9.0 });

    // Coastal Japanese Shinto Shrine Pavilion crowning Shrine Island's flat hilltop!
    placeModel(shrineGltf.scene, 42.5, -40.5, {
      yOffset: -0.1,
      rotY: -Math.PI * 0.75,
      scale: 1.16,
      outline: 0.022,
      caustics: 0.0,
    });
    clearZones.push({ x: 42.5, z: -40.5, r: 7.5 });

    // Pathway Torii standing cleanly on the flat hillside terrace at (32, -30) — both pillars level & clear!
    placeModel(toriiGltf.scene, 32.0, -30.0, {
      yOffset: 0.15,
      rotY: -Math.PI * 0.25,
      scale: 0.56,
      outline: 0.02,
      caustics: 0.0,
    });
    clearZones.push({ x: 32.0, z: -30.0, r: 5.2 });

    // Warm Glowing Japanese Stone Toro Lanterns flanking the shrine walkway (outside Torii clearance!)
    const shrineLanterns: Array<[number, number, number]> = [
      [27.2, -31.8, 0.4],
      [33.8, -25.2, 0.4],
      [35.2, -38.5, -0.5],
      [39.8, -33.2, -0.5],
      [48.5, -44.0, 1.2],
    ];
    for (const [lx, lz, lrot] of shrineLanterns) {
      if (getSeabedHeight(lx, lz) > 0.35 && isClearForFoliage(lx, lz)) {
        placeModel(lanternGltf.scene, lx, lz, { yOffset: -0.08, rotY: lrot, scale: 0.92, outline: 0.015, caustics: 0.0 });
        clearZones.push({ x: lx, z: lz, r: 2.2 });
      }
    }

    // Lush leaning Coconut Palm Trees & Japanese Sakura Blossom Trees framing Shrine Island!
    const shrinePalms: Array<[number, number, number, number, boolean]> = [
      [30, -44, 2.4, 1.08, true],
      [36, -50, 1.2, 1.16, false],
      [48, -30, -0.7, 1.04, true],
      [53, -38, -1.5, 1.12, false],
      [50, -47, -2.4, 0.98, true],
      [27, -38, 2.0, 0.96, false],
      [44, -52, 0.2, 1.08, true],
    ];
    for (const [px, pz, rot, sc, useA] of shrinePalms) {
      if (getSeabedHeight(px, pz) < 0.45 || !isClearForFoliage(px, pz)) continue;
      placeModel(useA ? palmAGltf.scene : palmBGltf.scene, px, pz, {
        yOffset: -0.25,
        rotY: rot,
        scale: sc,
        outline: 0.02,
        caustics: 0.0,
      });
    }
    placeModel(sakuraGltf.scene, 48.5, -35.5, { yOffset: -0.25, rotY: 0.6, scale: 1.08, outline: 0.02, caustics: 0.0 });
    placeModel(sakuraGltf.scene, 37.5, -46.5, { yOffset: -0.25, rotY: 2.3, scale: 0.98, outline: 0.02, caustics: 0.0 });

    // --- ISLAND 2: COCONUT PALM ATOLL & WOODEN PIER ("Minami Pier" around (-48, -24)) ---
    // Weathered Japanese Wooden Seaside Pier jutting eastward from the golden beach over turquoise shallows!
    placeModel(pierGltf.scene, -38.8, -23.0, {
      fixedY: 0.15,
      rotY: Math.PI * 0.48,
      scale: 1.12,
      outline: 0.018,
      caustics: 0.3,
    });
    clearZones.push({ x: -38.8, z: -23.0, r: 5.0 });

    // Welcoming vermilion beach Torii on the flat sandy crest behind the pier — 100% clear of all trees/rocks!
    placeModel(toriiGltf.scene, -44.2, -23.0, {
      yOffset: 0.12,
      rotY: Math.PI * 0.48,
      scale: 0.56,
      outline: 0.02,
      caustics: 0.0,
    });
    clearZones.push({ x: -44.2, z: -23.0, r: 5.5 });

    // Stone lanterns flanking the sandy pier entrance cleanly outside Torii radius
    for (const [lx, lz] of [[-39.2, -26.8], [-39.2, -19.2], [-51.5, -21.5]]) {
      if (getSeabedHeight(lx, lz) > 0.35 && isClearForFoliage(lx, lz)) {
        placeModel(lanternGltf.scene, lx, lz, { yOffset: -0.08, scale: 0.88, outline: 0.015, caustics: 0.0 });
        clearZones.push({ x: lx, z: lz, r: 2.2 });
      }
    }

    // 8 Tropical Leaning Coconut Palms curving out over the golden beach cove!
    const atollPalms: Array<[number, number, number, number, boolean]> = [
      [-45, -14, -0.4, 1.14, true],
      [-52, -16, -1.2, 1.04, false],
      [-57, -24, -2.5, 1.18, true],
      [-54, -32, 2.2, 1.06, false],
      [-47, -35, 1.4, 1.12, true],
      [-40, -36, 0.8, 0.98, false],
      [-52, -25, 0.3, 1.22, true],
      [-39, -31, 0.2, 0.94, false],
    ];
    for (const [px, pz, rot, sc, useA] of atollPalms) {
      if (getSeabedHeight(px, pz) < 0.35 || !isClearForFoliage(px, pz)) continue;
      placeModel(useA ? palmAGltf.scene : palmBGltf.scene, px, pz, {
        yOffset: -0.25,
        rotY: rot,
        scale: sc,
        outline: 0.02,
        caustics: 0.0,
      });
    }

    // --- ISLAND 3: SAKURA SEA-STACK ISLET ("Matsushima Crag" around (14, 62)) ---
    placeModel(sakuraGltf.scene, 13.5, 62.5, { yOffset: -0.35, rotY: 0.4, scale: 1.25, outline: 0.022, caustics: 0.0 });
    placeModel(sakuraGltf.scene, 18.5, 58.0, { yOffset: -0.35, rotY: 2.1, scale: 1.02, outline: 0.02, caustics: 0.0 });
    placeModel(sakuraGltf.scene, 9.5, 65.5, { yOffset: -0.35, rotY: -1.3, scale: 0.92, outline: 0.02, caustics: 0.0 });
    placeModel(lanternGltf.scene, 14.5, 55.2, { yOffset: -0.1, scale: 1.02, outline: 0.015, caustics: 0.0 });

    const stackPalms: Array<[number, number, number, number, boolean]> = [
      [7, 56, 2.4, 1.06, true],
      [23, 55, -0.7, 1.02, false],
      [18, 68, -1.9, 1.14, true],
      [26, 52, -0.2, 0.92, false],
    ];
    for (const [px, pz, rot, sc, useA] of stackPalms) {
      if (getSeabedHeight(px, pz) < 0.5) continue;
      placeModel(useA ? palmAGltf.scene : palmBGltf.scene, px, pz, {
        yOffset: -0.3,
        rotY: rot,
        scale: sc,
        outline: 0.02,
        caustics: 0.0,
      });
    }

    // --- ISLAND 4: MINI PALM SANDBAR ISLET around (-24, -68) ---
    for (const [px, pz, rot, sc, useA] of [
      [-23, -67, 0.5, 1.08, true],
      [-26, -69, 3.3, 0.95, false],
      [-21, -70, -1.1, 0.88, true],
    ] as Array<[number, number, number, number, boolean]>) {
      if (getSeabedHeight(px, pz) > 0.2) {
        placeModel(useA ? palmAGltf.scene : palmBGltf.scene, px, pz, {
          yOffset: -0.2,
          rotY: rot,
          scale: sc,
          outline: 0.02,
          caustics: 0.0,
        });
      }
    }
    placeModel(lanternGltf.scene, -24.5, -64.5, { yOffset: -0.1, scale: 0.85, outline: 0.015, caustics: 0.0 });

    // =========================================================================
    // 2. DIVERSE UNDERWATER LANDSCAPES (Coral Gardens, Sunken Shrine, Deep Abyssal Glow!)
    // =========================================================================

    const coralColors = ['#ff7486', '#ff9d5c', '#ffd166', '#c77dff', '#4dd9c0', '#ff6fa5', '#7be3f6'];
    let seed = 4242;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    // Shallow & mid-depth vibrant coral reef gardens spread organically across inner & outer zones!
    const coralClusters = [
      { x: -12, z: -12, r: 20, n: 22 },
      { x: 10, z: -38, r: 22, n: 22 },
      { x: 14, z: 14, r: 20, n: 18 },
      { x: -14, z: 18, r: 18, n: 16 },
      { x: -66, z: 4, r: 16, n: 18 },   // Volcanic sea-mount coral crown
      { x: 76, z: -48, r: 22, n: 20 },  // Shrine Island outer east reef
      { x: 86, z: -6, r: 22, n: 18 },   // Eastern reef terrace
      { x: -48, z: -78, r: 20, n: 18 }, // Sandbar outer coral garden
      { x: -78, z: -44, r: 22, n: 18 }, // Southwest Atoll outer reef
      { x: 44, z: 80, r: 22, n: 18 },   // Sakura northeast coral shelf
      { x: -14, z: 88, r: 20, n: 16 },  // Sakura northwest coral garden
      { x: 20, z: -90, r: 20, n: 16 },  // Far southern sunlit coral ridge
    ];

    const coralTemplates = [stagGltf.scene, tableGltf.scene, brainGltf.scene];
    for (const c of coralClusters) {
      for (let i = 0; i < c.n; i++) {
        const ang = rand() * Math.PI * 2;
        const dist = 2.2 + Math.sqrt(rand()) * c.r;
        const x = c.x + Math.cos(ang) * dist;
        const z = c.z + Math.sin(ang) * dist;
        const y = getSeabedHeight(x, z);
        // Only place underwater coral safely submerged (never poking through waves or near Sea Torii!)
        if (y > -4.3 || y < -18.5 || !isClearForFoliage(x, z)) continue;

        const kindIdx = Math.floor(rand() * coralTemplates.length);
        const tint = coralColors[Math.floor(rand() * coralColors.length)];
        const sc = 0.85 + rand() * 1.45;
        placeModel(coralTemplates[kindIdx], x, z, {
          yOffset: -0.14,
          rotY: rand() * Math.PI * 2,
          tiltX: (rand() - 0.5) * 0.18,
          tiltZ: (rand() - 0.5) * 0.18,
          scale: sc,
          outline: 0.018,
          tint,
          obstacleRadius: sc * (kindIdx === 0 ? 1.0 : 0.9),
          caustics: 0.82,
        });
      }
    }

    // Bioluminescent Deep-Trench Corals illuminating the -20m..-36m Abyssal Canyon!
    const deepGlowTints = ['#4df7ff', '#d878ff', '#58ffba', '#ff70c8'];
    for (let i = 0; i < 34; i++) {
      const ang = rand() * Math.PI * 2;
      const rad = Math.sqrt(rand()) * 32;
      const x = -52 + Math.cos(ang) * rad;
      const z = 44 + Math.sin(ang) * rad;
      const y = getSeabedHeight(x, z);
      if (y > -17.0 || !isClearForFoliage(x, z)) continue;
      const sc = 0.9 + rand() * 1.5;
      placeModel(deepGlowGltf.scene, x, z, {
        yOffset: -0.2,
        rotY: rand() * Math.PI * 2,
        scale: sc,
        outline: 0.02,
        tint: deepGlowTints[i % deepGlowTints.length],
        obstacleRadius: sc * 0.8,
        caustics: 0.15,
      });
    }

    // Sunken Japanese Shrine Terrace ("Ryugu-jo" around (58, +32) at -21m depth!)
    // Weathered Sunken Torii Gate + Ancient Rune Arches + Glowing Sunken Stone Lanterns!
    placeModel(toriiGltf.scene, 56, 30, {
      yOffset: 0.2,
      rotY: -0.65,
      tiltZ: 0.08, // Gently weathered lean from centuries underwater!
      scale: 1.25,
      outline: 0.026,
      tint: '#b86862',
      caustics: 0.35,
    });
    for (const [lx, lz] of [[50, 26], [53, 35], [61, 27], [63, 36]]) {
      placeModel(lanternGltf.scene, lx, lz, {
        yOffset: -0.1,
        rotY: rand() * Math.PI,
        tiltX: (rand() - 0.5) * 0.14,
        scale: 1.05,
        outline: 0.018,
        caustics: 0.35,
      });
    }

    // 4 Dramatic Swim-Through Ancient Shrine Archways across shallow & deep underwater terraces!
    const archConfigs = [
      { x: -2, z: -18, rotY: 0.18, scale: 1.32 },   // Central sunlit lagoon gateway!
      { x: -48, z: 4, rotY: 0.85, scale: 1.48 },    // Dramatic Abyssal Canyon Drop-off Portal!
      { x: 60, z: 36, rotY: -0.65, scale: 1.45 },   // Sunken Shrine Terrace Arch!
      { x: -58, z: 48, rotY: 0.4, scale: 1.65 },    // Deep -35m Abyssal Trench Monolith Arch!
    ];
    for (const ac of archConfigs) {
      placeModel(archGltf.scene, ac.x, ac.z, {
        yOffset: -0.45,
        rotY: ac.rotY,
        scale: ac.scale,
        outline: 0.032,
        caustics: 0.8,
      });
    }

    // Smooth sculpted mossy volcanic reef boulders & deep canyon rocks
    const rockGeo = new THREE.SphereGeometry(1, 20, 14);
    const rpa = rockGeo.attributes.position;
    for (let i = 0; i < rpa.count; i++) {
      const vx = rpa.getX(i);
      const vy = rpa.getY(i);
      const vz = rpa.getZ(i);
      const n = 1.0 + 0.16 * Math.sin(vx * 3.1 + vy * 2.4) * Math.cos(vz * 2.8);
      rpa.setXYZ(i, vx * n, vy * n * 0.76, vz * n);
    }
    rockGeo.computeVertexNormals();
    const rockSrcMat = new THREE.MeshStandardMaterial({ color: '#4c687a' });
    const rockGroup = new THREE.Group();
    for (let i = 0; i < 48; i++) {
      const ang = i * 2.39996 + 0.4;
      const rad = 14 + Math.sqrt(i) * 18.5;
      const x = Math.cos(ang) * rad;
      const z = Math.sin(ang) * rad;
      const y = getSeabedHeight(x, z);
      // NEVER place underwater volcanic boulders on surface islands, beaches, or landmark clearings!
      if (y > -4.5 || !isClearForFoliage(x, z)) continue;
      const m = new THREE.Mesh(rockGeo, rockSrcMat);
      const sx = 1.5 + rand() * 3.4;
      const sy = 1.1 + rand() * 2.9;
      const sz = 1.5 + rand() * 3.2;
      m.position.set(x, y + sy * 0.22, z);
      m.rotation.set(rand() * 0.4, rand() * Math.PI * 2, rand() * 0.4);
      m.scale.set(sx, sy, sz);
      rockGroup.add(m);
      this.obstacles.push({
        pos: new THREE.Vector3(x, y + sy * 0.28, z),
        radius: Math.max(sx, sz) * 0.78,
      });
    }
    stylizeModelBotW(rockGroup, { outlineThickness: 0.025, rimStrength: 0.45, causticsScale: 0.8 });
    this.group.add(rockGroup);
  }

  public update(dt: number, _time: number, particles: OceanParticles): void {
    // Emit rising sparkling columns of bubbles from shallow & deep hydrothermal bubble geysers!
    for (const g of this.geysers) {
      g.emitTimer -= dt;
      if (g.emitTimer <= 0) {
        g.emitTimer = 0.055;
        const ang = Math.random() * Math.PI * 2;
        const rad = Math.random() * 0.6;
        const bp = new THREE.Vector3(
          g.pos.x + Math.cos(ang) * rad,
          g.pos.y + 1.25,
          g.pos.z + Math.sin(ang) * rad
        );
        particles.spawnBubble(
          bp,
          new THREE.Vector3((Math.random() - 0.5) * 0.5, 4.4 + Math.random() * 2.6, (Math.random() - 0.5) * 0.5),
          0.11 + Math.random() * 0.14,
          4.2
        );
      }
    }
  }
}
