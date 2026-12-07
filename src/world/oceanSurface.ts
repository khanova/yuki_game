import * as THREE from 'three';
import { SharedOceanUniforms } from '../shaders/toonMaterial';
import { SPARK_CAVE_X, SPARK_CAVE_Z } from './sparkCave';

interface GerstnerWave {
  dx: number;
  dz: number;
  k: number;
  amp: number;
  steepness: number; // s = Q * k * amp (sum < 0.55 prevents wave folding)
  speed: number;
  phase: number;
}

/**
 * 4-wave directional Gerstner swell spectrum shared analytically between
 * TypeScript physics (getWaveHeight) and the ocean vertex shader.
 */
const GERSTNER_WAVES: readonly GerstnerWave[] = [
  // Primary trade-wind swell (~60m wavelength)
  { dx: 0.83205, dz: 0.55470, k: 0.105, amp: 0.255, steepness: 0.16, speed: 1.12, phase: 0.0 },
  // Cross lagoon swell (~42.5m wavelength)
  { dx: -0.56218, dz: 0.82702, k: 0.148, amp: 0.175, steepness: 0.14, speed: 1.34, phase: 1.7 },
  // Medium rhythmic chop (~25.6m wavelength)
  { dx: 0.76822, dz: -0.64018, k: 0.245, amp: 0.095, steepness: 0.12, speed: 1.78, phase: 3.9 },
  // Lively short wind wave (~15.3m wavelength)
  { dx: -0.91616, dz: -0.40082, k: 0.410, amp: 0.042, steepness: 0.10, speed: 2.38, phase: 5.1 },
];

/**
 * Analytical Gerstner wave height matching the ocean surface vertex shader
 * (including horizontal crest-pinching inversion) so Yuki's breaching, floating,
 * and splash spawning align accurately with visible rolling wave crests.
 */
export function getWaveHeight(x: number, z: number, time: number): number {
  // Shelter wave amplitude smoothly inside the enclosed Secret Spark Cave pool!
  const caveDist = Math.hypot(x - SPARK_CAVE_X, z - SPARK_CAVE_Z);
  const ct = Math.max(0, Math.min(1, (caveDist - 10.0) / 7.0));
  const caveScale = 0.16 + 0.84 * (ct * ct * (3 - 2 * ct));

  // Invert horizontal Gerstner displacement (contraction mapping, L <= 0.52)
  let px = x;
  let pz = z;
  for (let iter = 0; iter < 3; iter++) {
    let offX = 0;
    let offZ = 0;
    for (let i = 0; i < 4; i++) {
      const w = GERSTNER_WAVES[i];
      const theta = w.k * (w.dx * px + w.dz * pz) + w.speed * time + w.phase;
      const qa = (w.steepness * caveScale) / w.k;
      const c = Math.cos(theta) * qa;
      offX += w.dx * c;
      offZ += w.dz * c;
    }
    px = x - offX;
    pz = z - offZ;
  }

  let y = 0;
  for (let i = 0; i < 4; i++) {
    const w = GERSTNER_WAVES[i];
    const theta = w.k * (w.dx * px + w.dz * pz) + w.speed * time + w.phase;
    y += Math.sin(theta) * w.amp * caveScale;
  }
  return y;
}

function createWarpedOceanGeometry(segments: number): THREE.PlaneGeometry {
  const geo = new THREE.PlaneGeometry(2, 2, segments, segments);
  geo.rotateX(-Math.PI / 2);
  const posAttr = geo.attributes.position;
  for (let i = 0; i < posAttr.count; i++) {
    const ux = posAttr.getX(i);
    const uz = posAttr.getZ(i);
    const wx = Math.sign(ux) * (Math.abs(ux) * 150.0 + Math.abs(ux) * ux * ux * 260.0);
    const wz = Math.sign(uz) * (Math.abs(uz) * 150.0 + Math.abs(uz) * uz * uz * 260.0);
    posAttr.setXYZ(i, wx, 0, wz);
  }
  posAttr.needsUpdate = true;
  geo.computeBoundingSphere();
  return geo;
}

export class OceanSurface {
  public readonly mesh: THREE.Mesh;
  public readonly material: THREE.ShaderMaterial;
  private readonly highGeo: THREE.PlaneGeometry;
  private readonly lowGeo: THREE.PlaneGeometry;

  constructor() {
    // Non-uniformly warped plane: dense ~1.2m cells throughout the islands & reef
    // for crisp Gerstner crest silhouettes, stretching smoothly out to ±410m horizon.
    // Plus a crisp 140x140 mesh (3.1x fewer triangles) for the Laptop (iGPU) preset!
    this.highGeo = createWarpedOceanGeometry(248);
    this.lowGeo = createWarpedOceanGeometry(140);
    const geo = this.highGeo;

    this.material = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uSunDir: SharedOceanUniforms.uSunDir,
        uSkyFogColor: SharedOceanUniforms.uSkyFogColor,
        uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
        uDeepFogColor: SharedOceanUniforms.uDeepFogColor,
        uHeightMap: SharedOceanUniforms.uHeightMap,
        uWorldSize: SharedOceanUniforms.uWorldSize,
        uPlayerPos: { value: new THREE.Vector3() },
        uCaveCenter: { value: new THREE.Vector2(SPARK_CAVE_X, SPARK_CAVE_Z) },
        uFastWater: { value: 0.0 },
      },
      vertexShader: /* glsl */ `
        uniform float uTime;
        uniform vec2 uCaveCenter;

        varying vec3 vWorldPos;
        varying vec3 vNormal;
        varying float vWaveCrest;
        varying float vCrestPinch;
        varying float vCaveCalm;

        void addGerstnerWave(
          vec2 p0,
          vec2 dir,
          float k,
          float amp,
          float steepness,
          float speed,
          float phase,
          float weight,
          inout vec3 disp,
          inout vec3 tangent,
          inout vec3 binormal,
          inout float pinch
        ) {
          float a = amp * weight;
          float s = steepness * weight;
          float qa = s / k;
          float theta = k * dot(dir, p0) + speed * uTime + phase;
          float sn = sin(theta);
          float cs = cos(theta);

          // Horizontal crest-pinching & vertical swell displacement
          disp.x += dir.x * qa * cs;
          disp.z += dir.y * qa * cs;
          disp.y += a * sn;

          // Exact analytical partial derivatives dP/dx0 and dP/dz0
          float ka = k * a;
          tangent.x -= dir.x * dir.x * s * sn;
          tangent.y += dir.x * ka * cs;
          tangent.z -= dir.x * dir.y * s * sn;

          binormal.x -= dir.x * dir.y * s * sn;
          binormal.y += dir.y * ka * cs;
          binormal.z -= dir.y * dir.y * s * sn;

          // Horizontal convergence at sharp wave crests
          pinch += s * sn;
        }

        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vec2 p0 = wp.xz;

          // Gently attenuate shorter vertex waves far beyond the playable sanctuary (r > 185m)
          // AND shelter waves smoothly inside the enclosed Secret Spark Cave pool!
          float rad = length(p0);
          float caveCalm = 1.0 - smoothstep(10.0, 17.0, length(p0 - uCaveCenter));
          float caveScale = mix(1.0, 0.16, caveCalm);
          float shortFade = (1.0 - smoothstep(185.0, 345.0, rad)) * caveScale;
          float longFade = (1.0 - smoothstep(320.0, 405.0, rad) * 0.45) * caveScale;

          vec3 disp = vec3(0.0);
          vec3 tangent = vec3(1.0, 0.0, 0.0);
          vec3 binormal = vec3(0.0, 0.0, 1.0);
          float pinch = 0.0;

          addGerstnerWave(p0, vec2( 0.83205,  0.55470), 0.105, 0.255, 0.16, 1.12, 0.0, longFade,  disp, tangent, binormal, pinch);
          addGerstnerWave(p0, vec2(-0.56218,  0.82702), 0.148, 0.175, 0.14, 1.34, 1.7, longFade,  disp, tangent, binormal, pinch);
          addGerstnerWave(p0, vec2( 0.76822, -0.64018), 0.245, 0.095, 0.12, 1.78, 3.9, shortFade, disp, tangent, binormal, pinch);
          addGerstnerWave(p0, vec2(-0.91616, -0.40082), 0.410, 0.042, 0.10, 2.38, 5.1, shortFade, disp, tangent, binormal, pinch);

          wp.xyz += disp;
          vWorldPos = wp.xyz;
          vNormal = normalize(cross(binormal, tangent));
          vWaveCrest = disp.y;
          vCrestPinch = pinch;
          vCaveCalm = caveCalm;

          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform vec3 uSkyFogColor;
        uniform vec3 uUnderwaterFogColor;
        uniform vec3 uDeepFogColor;
        uniform sampler2D uHeightMap;
        uniform float uWorldSize;
        uniform vec3 uPlayerPos;
        uniform float uFastWater;

        varying vec3 vWorldPos;
        varying vec3 vNormal;
        varying float vWaveCrest;
        varying float vCrestPinch;
        varying float vCaveCalm;

        // Fast deterministic 2D hash for crisp Voronoi & gradient noise
        vec2 hash22(vec2 p) {
          vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
          p3 += dot(p3, p3.yzx + 33.33);
          return fract((p3.xx + p3.yz) * p3.zy);
        }

        // Smooth dual-scrolling multi-octave wavelet height field for glistening light facets
        float waveletLayer(vec2 p, float t) {
          // Octave 1: medium crossing wavelets
          vec2 q1 = p * 0.62 + vec2(t * 0.55, t * 0.37);
          vec2 q2 = mat2(0.80, -0.60, 0.60, 0.80) * p * 0.88 - vec2(t * 0.48, -t * 0.52);
          float h = sin(q1.x + cos(q1.y * 0.85 + t * 0.42)) * 0.50;
          h += cos(q2.y + sin(q2.x * 0.92 - t * 0.38)) * 0.38;

          // Octave 2: crisp counter-scrolling facets
          vec2 q3 = mat2(0.54, 0.84, -0.84, 0.54) * p * 1.55 + vec2(-t * 0.82, t * 0.64);
          vec2 q4 = mat2(-0.72, 0.69, -0.69, -0.72) * p * 2.15 + vec2(t * 0.94, t * 0.71);
          h += sin(q3.x + q3.y * 0.65) * 0.21;
          h += cos(q4.x - q4.y * 0.75 + sin(q3.y) * 0.5) * 0.14;

          // Octave 3: fine capillary shimmer facets
          vec2 q5 = mat2(0.92, -0.39, 0.39, 0.92) * p * 3.45 - vec2(t * 1.35, -t * 1.10);
          h += sin(q5.x + cos(q5.y * 1.15)) * 0.075;
          return h;
        }

        // High-frequency opposing capillary facets for animated diamond sun glitter
        vec3 computeGlitterNormal(vec2 p, float t, vec3 baseN, float fade) {
          vec2 a = mat2(0.86, 0.51, -0.51, 0.86) * p * 2.65 + vec2(t * 1.55, t * 0.95);
          vec2 b = mat2(-0.64, 0.77, -0.77, -0.64) * p * 3.30 + vec2(t * 1.32, -t * 1.68);
          float gx = cos(a.x + sin(a.y * 0.9)) * 0.55 + sin(b.x - cos(b.y)) * 0.45;
          float gz = sin(a.y + cos(a.x * 0.9)) * 0.55 + cos(b.y + sin(b.x)) * 0.45;
          return normalize(baseN + vec3(gx, 0.0, gz) * 0.24 * fade);
        }

        // Crisp cellular Voronoi edge distance (F2 - F1) for lacy anime seafoam & caustics!
        // Returns vec2(edgeDist, cellDist) where edgeDist -> 0 along sharp polygonal foam webs.
        vec2 voronoiFoam(vec2 p, float t) {
          vec2 n = floor(p);
          vec2 f = fract(p);

          float d1 = 8.0;
          float d2 = 8.0;
          for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
              vec2 g = vec2(float(i), float(j));
              vec2 h = hash22(n + g);
              vec2 o = 0.5 + 0.42 * sin(t * 0.85 + 6.28318 * h);
              vec2 r = g + o - f;
              float d = dot(r, r);
              if (d < d1) {
                d2 = d1;
                d1 = d;
              } else if (d < d2) {
                d2 = d;
              }
            }
          }
          float f1 = sqrt(d1);
          float f2 = sqrt(d2);
          return vec2(f2 - f1, f1);
        }

        // Decode true seabed / island elevation directly underneath this ocean point
        float sampleTerrainY(vec2 xz) {
          vec2 uv = xz / uWorldSize + 0.5;
          if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
            return -26.0;
          }
          vec4 enc = texture2D(uHeightMap, uv);
          float norm = (enc.r * 255.0 * 256.0 + enc.g * 255.0) / 65535.0;
          return norm * 64.0 - 40.0;
        }

        // Match SkyAndLights zenith-to-horizon sky dome for crisp physically-grounded reflection
        vec3 sampleSkyReflection(vec3 R, vec3 L) {
          float rh = clamp(R.y, 0.0, 1.0);
          vec3 zenith  = vec3(0.06, 0.34, 0.84);
          vec3 midSky  = vec3(0.18, 0.62, 0.94);
          vec3 horizon = vec3(0.56, 0.86, 0.98);

          vec3 col = mix(horizon, midSky, smoothstep(0.0, 0.28, rh));
          col = mix(col, zenith, smoothstep(0.22, 0.82, rh));

          // Warm atmospheric glow around reflected sun direction
          float sdot = max(dot(R, L), 0.0);
          col += vec3(1.0, 0.91, 0.72) * pow(sdot, 10.0) * 0.32;

          // Subtle painterly cumulus reflections near low-mid horizon
          float cloudBand = smoothstep(0.05, 0.16, rh) * smoothstep(0.42, 0.18, rh);
          float cloudW = sin(R.x * 5.2 + R.z * 3.1 + uTime * 0.03) * cos(R.z * 6.4 - R.x * 2.7);
          col = mix(col, vec3(0.92, 0.98, 1.0), cloudBand * smoothstep(0.28, 0.82, cloudW) * 0.24);
          return col;
        }

        void main() {
          vec3 toCam = cameraPosition - vWorldPos;
          float dist = length(toCam);
          vec3 V = toCam / max(dist, 0.0001);
          vec3 L = normalize(uSunDir);

          float terrainY = sampleTerrainY(vWorldPos.xz);
          float waterDepth = vWorldPos.y - terrainY;

          // Discard cleanly inside island interiors above the tide
          if (waterDepth < -0.22) discard;

          // Distance-adaptive dual-scrolling multi-octave wavelet normal perturbation
          // (Laptop fast-water path uses lightweight analytic ripple gradient — 6x fewer trig ops!)
          float detailFade = 1.0 / (1.0 + dist * 0.0085);
          vec2 grad;
          if (uFastWater > 0.5) {
            vec2 wp1 = vWorldPos.xz * 0.72 + vec2(uTime * 0.62, uTime * 0.41);
            vec2 wp2 = vWorldPos.xz * 1.15 - vec2(uTime * 0.55, -uTime * 0.68);
            grad = vec2(
              cos(wp1.x) * sin(wp1.y) * 0.55 - sin(wp2.x + wp2.y) * 0.35,
              sin(wp1.x) * cos(wp1.y) * 0.55 - cos(wp2.x - wp2.y) * 0.35
            );
          } else {
            float eps = 0.09 + dist * 0.0012;
            float h0 = waveletLayer(vWorldPos.xz, uTime);
            float hx = waveletLayer(vWorldPos.xz + vec2(eps, 0.0), uTime);
            float hz = waveletLayer(vWorldPos.xz + vec2(0.0, eps), uTime);
            grad = vec2(hx - h0, hz - h0) / eps;
          }

          // Smooth Yuki swimming ripple wake normal & foam when Yuki is near the surface!
          vec2 toPlayer = vWorldPos.xz - uPlayerPos.xz;
          float pDist = length(toPlayer);
          float nearSurf = smoothstep(3.4, 0.0, abs(uPlayerPos.y));
          float wakeEnv = smoothstep(8.8, 0.7, pDist) * smoothstep(0.25, 1.0, pDist) * nearSurf;
          float wakePhase = pDist * 2.55 - uTime * 6.8;
          float wakeRipple = cos(wakePhase) * wakeEnv;
          vec2 wakeDir = toPlayer / max(pDist, 0.001);

          float chopStrength = mix(0.21, 0.085, vCaveCalm);
          vec3 N = normalize(
            vNormal
            + vec3(-grad.x, 0.0, -grad.y) * (chopStrength * detailFade)
            + vec3(wakeDir.x, 0.0, wakeDir.y) * (wakeRipple * 0.22)
          );

          if (gl_FrontFacing) {
            // === ABOVE WATER: Stylized Zelda BotW / Ponyo Translucent Ocean ===
            float ndv = max(dot(N, V), 0.0);
            float fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 4.2);

            // 1. Physically-inspired Beer-Lambert depth absorption + stylized tropical lagoon palette
            //    Translucent golden-mint shallows (0..3m) -> vibrant emerald-cerulean (3..14m) -> sapphire-indigo (14..36m)
            float dClamped = max(waterDepth, 0.0);
            vec3 transmittance = exp(-dClamped * vec3(0.42, 0.115, 0.052));

            vec3 goldenMint   = vec3(0.24, 0.88, 0.80);
            vec3 emeraldLagoon = vec3(0.04, 0.57, 0.78);
            vec3 deepSapphire  = vec3(0.015, 0.14, 0.43);

            // Warm sunlit sand-bounce right at shallow beaches (0..2.2m)
            vec3 shallowWarm = mix(vec3(0.46, 0.90, 0.74), goldenMint, smoothstep(0.2, 2.4, dClamped));
            vec3 bodyCol = mix(emeraldLagoon, shallowWarm, clamp(transmittance.r * 0.65 + transmittance.g * 0.35, 0.0, 1.0));
            bodyCol = mix(deepSapphire, bodyCol, clamp(transmittance.g * 0.72 + transmittance.b * 0.45, 0.0, 1.0));

            // Extra rich abyssal indigo contrast over deep trenches (14..36m)
            bodyCol = mix(bodyCol, vec3(0.01, 0.09, 0.32), smoothstep(14.0, 34.0, dClamped) * 0.58);

            // Subtle wave-slope diffuse shading so swells read with sculptural 3D volume
            float waveLit = clamp(dot(N, L) * 0.5 + 0.5, 0.0, 1.0);
            bodyCol *= (0.82 + 0.28 * waveLit);

            // 2. Luminous Emerald-Turquoise Subsurface Scattering (SSS) through sunlit wave peaks!
            float crestFactor = smoothstep(-0.06, 0.46, vWaveCrest + vCrestPinch * 0.32);
            float sssBack = pow(max(dot(V, normalize(-L + N * 0.45)), 0.0), 3.0);
            float sssSide = pow(waveLit, 2.2) * 0.28;
            float sssDepthMask = mix(1.0, 0.40, smoothstep(5.0, 26.0, dClamped));
            float sssEnergy = (sssBack * 1.12 + sssSide) * (0.22 + 0.78 * crestFactor) * sssDepthMask;
            vec3 sssGlow = mix(vec3(0.05, 0.88, 0.72), vec3(0.24, 0.98, 0.84), crestFactor);
            bodyCol += sssGlow * sssEnergy * 0.62;

            // 3. Crisp Sky Zenith-to-Horizon Reflection at grazing Fresnel angles
            //    (inside the roofed volcanic sea-cave, reflect the cool turquoise-emerald cavern vault instead of open sky!)
            vec3 R = reflect(-V, N);
            R.y = max(R.y, 0.0);
            vec3 skyRefl = mix(sampleSkyReflection(R, L), vec3(0.09, 0.34, 0.42), vCaveCalm * 0.74);
            vec3 waterCol = mix(bodyCol, skyRefl, clamp(fresnel * 0.88, 0.0, 0.90));
            waterCol += vec3(0.14, 0.68, 0.58) * vCaveCalm * 0.16 * (0.35 + 0.65 * fresnel);

            // 4. Crisp Cellular / Voronoi Seafoam (evaluated efficiently in active foam regions)
            float shoreZone = 1.0 - smoothstep(0.0, 2.75, waterDepth);
            float crestZone = smoothstep(0.22, 0.50, vWaveCrest + vCrestPinch * 0.30);
            float wakeFoamMask = smoothstep(0.55, 0.95, sin(wakePhase) * 0.5 + 0.5) * wakeEnv;

            float foam = 0.0;
            if (shoreZone > 0.005 || crestZone > 0.005 || wakeFoamMask > 0.005) {
              if (uFastWater > 0.5) {
                // Fast zero-loop analytic anime surf & crest foam for Laptop / no-GPU preset
                float nFoam = 0.5 + 0.5 * sin(vWorldPos.x * 1.6 + uTime * 1.2) * cos(vWorldPos.z * 1.6 - uTime * 0.9);
                float surfRing = smoothstep(0.25, 0.85, sin(waterDepth * 4.9 + uTime * 2.55 + nFoam * 1.5)) * shoreZone;
                float beachEdge = 1.0 - smoothstep(0.0, 0.48, waterDepth);
                float shoreFoam = max(surfRing * (0.55 + 0.45 * nFoam), beachEdge * 0.92);
                float crestFoam = crestZone * (0.45 + 0.55 * nFoam) * 0.72;
                float wakeFoam = wakeFoamMask * (0.55 + 0.45 * nFoam) * 0.78;
                foam = clamp(max(shoreFoam, max(crestFoam, wakeFoam)), 0.0, 1.0);
              } else {
                // Slight wavelet warp so Voronoi foam cells stretch naturally over swells
                vec2 foamUV = vWorldPos.xz * 0.52 + grad * 0.28;
                vec2 vor1 = voronoiFoam(foamUV + vec2(uTime * 0.08, uTime * 0.05), uTime);
                vec2 vor2 = voronoiFoam(foamUV * 1.95 - vec2(uTime * 0.11, -uTime * 0.09), uTime * 1.25);

                // Crisp lacy foam web from dual-scale Voronoi cell borders
                float laceCoarse = smoothstep(0.17, 0.035, vor1.x);
                float laceFine   = smoothstep(0.16, 0.04, vor2.x);
                float lacyWeb    = max(laceCoarse, laceFine * 0.68);

                // A) Rhythmic shore-lapping surf rings washing INWARD onto island beaches (0..2.6m)
                float surfPhase = waterDepth * 4.9 + uTime * 2.55 + vor1.y * 1.85;
                float surfRing = smoothstep(0.28, 0.82, sin(surfPhase)) * shoreZone;
                float shoreLace = surfRing * (0.42 + 0.58 * lacyWeb);
                // Frothy beach kiss edge broken delicately by cellular bubbles
                float beachEdge = (1.0 - smoothstep(0.0, 0.52, waterDepth)) * smoothstep(0.06, 0.38, 1.0 - vor2.y * 0.65 + laceFine * 0.5);
                float shoreFoam = max(shoreLace * 0.95, beachEdge * 0.96);

                // B) Delicate lacy whitecap foam ONLY on taller rolling wave crests
                float crestFoam = crestZone * smoothstep(0.14, 0.02, vor1.x * 0.72 + vor2.x * 0.35) * 0.78;

                // C) Smooth lacy Yuki swimming wake rings
                float wakeFoam = wakeFoamMask * (0.48 + 0.52 * laceFine) * 0.82;

                foam = clamp(max(shoreFoam, max(crestFoam, wakeFoam)), 0.0, 1.0);
              }
            }

            // Soft crisp anime foam color (sunlit pearl-white with tiny cool shadow tint)
            vec3 foamCol = mix(vec3(0.84, 0.96, 1.0), vec3(0.98, 1.0, 1.0), waveLit);
            waterCol = mix(waterCol, foamCol, foam * 0.90);

            // 5. Sparkling Animated Diamond Sun Glitter Path (high-frequency specular breaks!)
            vec3 H = normalize(L + V);
            float glitterFade = 1.0 / (1.0 + dist * 0.0055);
            float sunGlint;
            if (uFastWater > 0.5) {
              float spFast = pow(max(dot(N, H), 0.0), 84.0);
              sunGlint = (spFast * 0.85 + pow(spFast, 3.0) * 0.95) * glitterFade;
            } else {
              vec3 Ng1 = computeGlitterNormal(vWorldPos.xz, uTime, N, glitterFade);
              vec3 Ng2 = computeGlitterNormal(vWorldPos.xz * 1.42 + vec2(17.3, -9.1), -uTime * 1.18, N, glitterFade);

              float spec1 = pow(max(dot(Ng1, H), 0.0), 340.0);
              float spec2 = pow(max(dot(Ng2, H), 0.0), 460.0);
              // Crisp diamond glint spikes + soft sunlit shimmer trail along the specular path (muted under solid cave roof!)
              float diamond = (smoothstep(0.22, 0.68, spec1) * 0.85 + smoothstep(0.18, 0.62, spec2) * 0.95) * glitterFade;
              float sunPathGlow = pow(max(dot(N, H), 0.0), 64.0) * 0.24;
              sunGlint = diamond * 1.15 + sunPathGlow;
            }
            waterCol += vec3(1.0, 0.97, 0.86) * sunGlint * (1.0 - foam * 0.82) * (1.0 - vCaveCalm * 0.84);

            // 6. Airy BotW Coastal Horizon Atmospheric Fog
            float fogF = 1.0 - exp(-pow(dist * 0.0029, 1.55));
            waterCol = mix(waterCol, uSkyFogColor, clamp(fogF, 0.0, 0.96));

            // 7. Depth-aware translucency: crystal clear shallow beaches -> rich opaque deep ocean
            float shoreAlpha = smoothstep(-0.06, 0.30, waterDepth);
            float absorbOpacity = 1.0 - exp(-dClamped * 0.22);
            float baseAlpha = mix(0.32, 0.93, absorbOpacity);
            float finalAlpha = clamp(max(baseAlpha, fresnel * 0.85) + foam * 0.65 + fogF * 0.55, 0.0, 0.98) * shoreAlpha;

            gl_FragColor = vec4(waterCol, finalAlpha);
          } else {
            // === UNDERWATER UNDERSIDE: Enhanced Physical Snell's Window (~48.6° Critical Angle!) ===
            vec3 Nu = -N;
            float cosTheta = max(dot(Nu, V), 0.0);

            // Critical angle of water->air total internal reflection: cos(48.6°) ≈ 0.661
            float snellWindow = smoothstep(0.55, 0.74, cosTheta);
            float snellRim = smoothstep(0.49, 0.65, cosTheta) * smoothstep(0.81, 0.65, cosTheta);

            // Outside Snell's Window: rich deep reflective ocean blue (Total Internal Reflection)
            float waveTilt = clamp(dot(Nu, vec3(0.0, -1.0, 0.0)) * 0.5 + 0.5, 0.0, 1.0);
            vec3 tirDeepCol = mix(uDeepFogColor * 1.25, uUnderwaterFogColor * 1.18, waveTilt * 0.65 + 0.25);
            tirDeepCol = mix(tirDeepCol, vec3(0.04, 0.36, 0.64), 0.38);

            // Inside Snell's Window: physical refracted turquoise-gold sky & sunlit wavelet portal!
            vec3 refrExact = refract(-V, Nu, 1.28);
            vec3 refrDir = length(refrExact) > 0.001
              ? normalize(refrExact)
              : normalize(vec3(-V.x, max(-V.y * 0.35, 0.08), -V.z));
            float sunDot = max(dot(refrDir, L), 0.0);
            float sunHalo = pow(sunDot, 16.0);
            float sunDisc = smoothstep(0.945, 0.992, sunDot);

            vec3 refrSky = sampleSkyReflection(refrDir, L);
            vec3 portalTint = mix(vec3(0.20, 0.84, 0.92), vec3(0.64, 0.97, 1.0), smoothstep(0.64, 0.96, cosTheta));
            vec3 portalSky = mix(portalTint, refrSky * 1.15 + vec3(0.08, 0.22, 0.20), 0.45);
            portalSky += vec3(1.0, 0.93, 0.74) * sunHalo * 0.65 * (1.0 - vCaveCalm * 0.85);
            portalSky = mix(portalSky, vec3(0.16, 0.56, 0.62), vCaveCalm * 0.48);

            // Animated crisp cellular wavelet caustics dancing inside the overhead portal
            float causticNet;
            if (uFastWater > 0.5) {
              float cW = sin(vWorldPos.x * 1.1 + uTime * 1.5) * cos(vWorldPos.z * 1.1 - uTime * 1.2);
              causticNet = smoothstep(0.35, 0.92, abs(cW)) * (1.0 / (1.0 + dist * 0.025));
            } else {
              vec2 vorC = voronoiFoam(vWorldPos.xz * 0.68 + grad * 0.35 + vec2(uTime * 0.12, uTime * 0.08), uTime * 1.25);
              causticNet = smoothstep(0.22, 0.03, vorC.x) * (1.0 / (1.0 + dist * 0.025));
            }

            vec3 col = mix(tirDeepCol, portalSky, snellWindow);
            // Iridescent sunlit turquoise-gold rim shimmering right along the 48.6° Snell ring
            col += vec3(0.45, 0.96, 1.0) * snellRim * (0.32 + 0.42 * causticNet);
            col += vec3(0.68, 0.99, 0.96) * causticNet * (0.14 + 0.46 * snellWindow);
            col += vec3(1.0, 0.96, 0.80) * (sunHalo * 0.55 + sunDisc * 1.35) * snellWindow * (1.0 - vCaveCalm * 0.88);

            // Smooth underwater depth fog
            float fogF = 1.0 - exp(-pow(dist * 0.012, 1.45));
            col = mix(col, uUnderwaterFogColor, clamp(fogF, 0.0, 0.96));

            float shoreAlpha = smoothstep(-0.05, 0.40, waterDepth);
            float alpha = mix(0.92, 0.66, snellWindow) * shoreAlpha;
            gl_FragColor = vec4(col, alpha);
          }
        }
      `,
    });

    this.mesh = new THREE.Mesh(geo, this.material);
    this.mesh.position.y = 0;
    this.mesh.renderOrder = 10;
  }

  public setLowPowerMode(useLightMesh: boolean, useFastShader = false): void {
    this.material.uniforms.uFastWater.value = useFastShader ? 1.0 : 0.0;
    this.mesh.geometry = useLightMesh ? this.lowGeo : this.highGeo;
  }

  public update(playerPos: THREE.Vector3): void {
    this.material.uniforms.uPlayerPos.value.copy(playerPos);
  }
}
