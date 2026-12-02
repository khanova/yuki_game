import * as THREE from 'three';
import {
  SharedOceanUniforms,
  createAnimeOutlineMaterial,
  upgradeToBotWToon,
} from '../shaders/toonMaterial';
import { OceanParticles } from './particles';

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/** Deterministic seeded PRNG so the outer reef & current ribbons feel hand-composed. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface RawMeshAccumulator {
  positions: number[];
  normals: number[];
  colors: number[];
  indices: number[];
}

function appendGeometryWithVertexColors(
  acc: RawMeshAccumulator,
  geo: THREE.BufferGeometry,
  colorFn: (x: number, y: number, z: number, nx: number, ny: number, nz: number) => [number, number, number]
): void {
  geo.computeVertexNormals();
  const pos = geo.attributes.position;
  const norm = geo.attributes.normal;
  const baseVertex = acc.positions.length / 3;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = norm.getX(i);
    const ny = norm.getY(i);
    const nz = norm.getZ(i);
    acc.positions.push(x, y, z);
    acc.normals.push(nx, ny, nz);
    const [r, g, b] = colorFn(x, y, z, nx, ny, nz);
    acc.colors.push(r, g, b);
  }

  if (geo.index) {
    const idx = geo.index;
    for (let i = 0; i < idx.count; i++) {
      acc.indices.push(baseVertex + idx.getX(i));
    }
  } else {
    for (let i = 0; i < pos.count; i++) {
      acc.indices.push(baseVertex + i);
    }
  }
}

/**
 * Natural visual & physical ocean sanctuary boundaries replacing invisible walls:
 *  1. ~48 swirling BotW wind-streak luminous underwater current ribbons +
 *     surface foam current arcs flowing clockwise around r = 136..156m.
 *  2. ~18 sculpted coastal basalt sea-stack pillars & natural volcanic sea-arches
 *     ringing the misty far sanctuary rim (r = 162..176m) with wide scenic channels.
 *  3. Playful swirling tangential + gently inward jet-stream boundary force that
 *     curves Yuki gracefully back into the sanctuary while streaming bubbles.
 */
export class OceanBorders {
  public readonly group = new THREE.Group();

  private readonly underwaterRibbonMat: THREE.ShaderMaterial;
  private readonly surfaceStreakMat: THREE.ShaderMaterial;
  private readonly surfCollarMat: THREE.ShaderMaterial;

  private bubbleAccum = 0;
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpVel = new THREE.Vector3();

  constructor() {
    this.underwaterRibbonMat = this.createRibbonMaterial(false);
    this.surfaceStreakMat = this.createRibbonMaterial(true);
    this.surfCollarMat = this.createSurfCollarMaterial();

    this.buildCurrentRibbons();
    this.buildBasaltSeaStackRing();
  }

  private createRibbonMaterial(isSurfaceStreak: boolean): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uIsSurface: { value: isSurfaceStreak ? 1.0 : 0.0 },
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
        uSkyFogColor: SharedOceanUniforms.uSkyFogColor,
        uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
        uDeepFogColor: SharedOceanUniforms.uDeepFogColor,
      },
      vertexShader: /* glsl */ `
        attribute float aSeed;
        attribute float aSpeed;
        attribute float aFreq;

        uniform float uTime;
        uniform float uIsSurface;

        varying vec2 vUv;
        varying float vSeed;
        varying float vSpeed;
        varying float vFreq;
        varying vec3 vWorldPos;

        float approxWaveY(vec2 p, float t) {
          float w1 = sin(0.105 * (0.83205 * p.x + 0.55470 * p.y) + 1.12 * t) * 0.255;
          float w2 = sin(0.148 * (-0.56218 * p.x + 0.82702 * p.y) + 1.34 * t + 1.7) * 0.175;
          return w1 + w2;
        }

        void main() {
          vUv = uv;
          vSeed = aSeed;
          vSpeed = aSpeed;
          vFreq = aFreq;

          vec3 pos = position;
          if (uIsSurface > 0.5) {
            // Ride gently atop the live primary Gerstner ocean swells
            pos.y = approxWaveY(pos.xz, uTime) + 0.085;
          } else {
            // Subtle living undulation along the underwater jet-stream
            float env = sin(uv.x * 3.14159265);
            float flutter = sin(uv.x * 9.5 - uTime * (1.8 + aSpeed * 1.4) + aSeed * 18.0);
            pos.y += flutter * 0.34 * env;
          }

          vec4 wp = modelMatrix * vec4(pos, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform float uIsSurface;
        uniform float uCameraUnderWater;
        uniform vec3 uSkyFogColor;
        uniform vec3 uUnderwaterFogColor;
        uniform vec3 uDeepFogColor;

        varying vec2 vUv;
        varying float vSeed;
        varying float vSpeed;
        varying float vFreq;
        varying vec3 vWorldPos;

        void main() {
          // Tapered ribbon ends & soft feathery edges with bright core (BotW wind-streak aesthetic!)
          float endFade = smoothstep(0.0, 0.16, vUv.x) * smoothstep(1.0, 0.84, vUv.x);
          float crossCore = sin(clamp(vUv.y, 0.0, 1.0) * 3.14159265);
          float widthMask = smoothstep(0.0, 0.42, crossCore);
          float brightCore = pow(crossCore, 2.4);

          // Clockwise flowing comet-shaped pulsing dashes (sharp leading head, smooth fading tail!)
          float phase = vUv.x * vFreq - uTime * vSpeed + vSeed * 19.3;
          float f = fract(phase);
          float dash = smoothstep(0.04, 0.62, f) * smoothstep(1.0, 0.82, f);

          // Secondary harmonic shimmer dash for lively organic current feel
          float f2 = fract(phase * 1.65 + 0.37);
          float dash2 = smoothstep(0.12, 0.68, f2) * smoothstep(1.0, 0.84, f2);

          float pulse = 0.72 + 0.28 * sin(uTime * 1.35 + vSeed * 31.4);
          float streamPattern = (0.14 + 0.86 * max(dash, dash2 * 0.65)) * pulse;

          float dist = length(cameraPosition - vWorldPos);
          vec3 col;
          float alpha;

          if (uIsSurface > 0.5) {
            // Subtle crisp white-aqua swirling foam current streaks on the ocean surface
            col = mix(vec3(0.72, 0.96, 1.0), vec3(0.99, 1.0, 1.0), brightCore * 0.75 + dash * 0.25);
            float surfaceVis = mix(0.68, 0.32, uCameraUnderWater);
            alpha = endFade * widthMask * streamPattern * surfaceVis;
          } else {
            // Translucent luminous aqua-white BotW current ribbons underwater!
            vec3 aquaOuter = vec3(0.24, 0.88, 1.0);
            vec3 pearlCore = vec3(0.96, 1.0, 1.0);
            col = mix(aquaOuter, pearlCore, clamp(brightCore * 0.72 + dash * 0.35, 0.0, 1.0));
            // Subtle HDR boost on core dash heads for delicate dreamlike bloom
            col *= (1.0 + brightCore * dash * 0.24);
            float regimeVis = mix(0.42, 0.78, uCameraUnderWater);
            alpha = endFade * widthMask * streamPattern * regimeVis;
          }

          // Match world dual-regime fog smoothly so distant ribbons melt into coastal mist / deep water
          float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
          float skyFogF = 1.0 - exp(-pow(dist * 0.0031, 1.55));
          vec3 aboveFogCol = mix(col, uSkyFogColor, clamp(skyFogF, 0.0, 0.92));
          float aboveAlpha = alpha * (1.0 - clamp(skyFogF * 0.65, 0.0, 0.85));

          float depthRatio = clamp((-vWorldPos.y - 2.0) / 36.0, 0.0, 1.0);
          vec3 uwFog = mix(uUnderwaterFogColor, uDeepFogColor, depthRatio);
          float uwFogF = 1.0 - exp(-pow(dist * 0.0115, 1.45));
          vec3 underFogCol = mix(col, uwFog, clamp(uwFogF, 0.0, 0.90));
          float underAlpha = alpha * (1.0 - clamp(uwFogF * 0.78, 0.0, 0.88));

          col = mix(aboveFogCol, underFogCol, uwMix);
          alpha = mix(aboveAlpha, underAlpha, uwMix);

          if (alpha < 0.006) discard;
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.92));
        }
      `,
    });
  }

  private createSurfCollarMaterial(): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uSkyFogColor: SharedOceanUniforms.uSkyFogColor,
        uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
      },
      vertexShader: /* glsl */ `
        attribute float aPhase;
        uniform float uTime;
        varying vec2 vUv;
        varying float vPhase;
        varying vec3 vWorldPos;

        void main() {
          vUv = uv;
          vPhase = aPhase;
          vec3 p = position;
          float w = sin(0.105 * (0.83205 * p.x + 0.55470 * p.z) + 1.12 * uTime) * 0.255
                  + sin(0.148 * (-0.56218 * p.x + 0.82702 * p.z) + 1.34 * uTime + 1.7) * 0.175;
          p.y += w + 0.06;
          vec4 wp = modelMatrix * vec4(p, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform vec3 uSkyFogColor;
        uniform vec3 uUnderwaterFogColor;
        uniform float uCameraUnderWater;
        varying vec2 vUv;
        varying float vPhase;
        varying vec3 vWorldPos;

        void main() {
          // vUv.y = 0 at rock waterline, 1 at outer surf fringe
          float radial = vUv.y;
          float ang = vUv.x * 6.2831853;
          float wave = sin(radial * 10.5 - uTime * 2.4 + sin(ang * 5.0 + vPhase) * 1.4);
          float outerRing = smoothstep(0.15, 0.75, wave) * smoothstep(1.0, 0.15, radial);
          float rockKiss = smoothstep(0.32, 0.0, radial) * (0.75 + 0.25 * sin(ang * 9.0 - uTime * 1.7 + vPhase));
          float foam = max(outerRing * 0.72, rockKiss * 0.88);
          float alpha = foam * smoothstep(1.0, 0.82, radial) * mix(0.84, 0.35, uCameraUnderWater);

          float dist = length(cameraPosition - vWorldPos);
          vec3 col = vec3(0.92, 0.99, 1.0);
          float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
          float skyFogF = 1.0 - exp(-pow(dist * 0.0029, 1.55));
          vec3 aboveCol = mix(col, uSkyFogColor, clamp(skyFogF, 0.0, 0.94));
          float uwFogF = 1.0 - exp(-pow(dist * 0.012, 1.45));
          vec3 underCol = mix(col, uUnderwaterFogColor, clamp(uwFogF, 0.0, 0.95));
          col = mix(aboveCol, underCol, uwMix);
          alpha *= mix(1.0, 1.0 - uwFogF * 0.85, uwMix);

          if (alpha < 0.01) discard;
          gl_FragColor = vec4(col, alpha);
        }
      `,
    });
  }

  /**
   * Build 48 gracefully curved 3D clockwise underwater current ribbons (r = 136..156m,
   * y = -16m..-0.8m) plus 20 subtle surface foam current arcs riding the outer waves.
   */
  private buildCurrentRibbons(): void {
    const rng = mulberry32(20261124);

    // 1. 48 Underwater luminous BotW wind-streak current ribbons
    const uwPositions: number[] = [];
    const uwUvs: number[] = [];
    const uwSeeds: number[] = [];
    const uwSpeeds: number[] = [];
    const uwFreqs: number[] = [];
    const uwIndices: number[] = [];

    const uwCount = 48;
    const segs = 34;

    for (let i = 0; i < uwCount; i++) {
      const startAngle = (i / uwCount) * Math.PI * 2 + (rng() - 0.5) * 0.26;
      const arcSpan = 0.38 + rng() * 0.42; // 22°..46° sweeping arcs
      const rNorm = (i % 5) / 4 + (rng() - 0.5) * 0.16;
      const baseR = THREE.MathUtils.clamp(136.0 + rNorm * 20.0, 136.0, 156.0);

      // Rich vertical stratification from -16m up to -0.8m (slightly denser near swim band -1.5..-8m)
      const depthBand = rng();
      const baseY =
        depthBand < 0.62
          ? -1.2 - rng() * 7.2
          : -8.4 - rng() * 7.4;

      const waveAmpY = 0.55 + rng() * 1.25;
      const waveAmpR = 0.85 + rng() * 1.85;
      const waveCycles = 1.0 + Math.floor(rng() * 2);
      const halfWidth = 0.34 + rng() * 0.44;
      const rollBase = (rng() - 0.5) * 1.1;
      const seed = rng();
      // Outer streams flow faster, subtly signaling stronger jet-stream outward
      const speed = 0.44 + ((baseR - 136.0) / 20.0) * 0.26 + rng() * 0.14;
      const freq = 2.0 + rng() * 1.6;

      const baseVertex = uwPositions.length / 3;
      for (let s = 0; s <= segs; s++) {
        const u = s / segs;
        // Clockwise increasing theta in Three.js XZ (+X east, +Z south)
        const theta = startAngle + u * arcSpan;
        const r = baseR + Math.sin(u * Math.PI * 2 * waveCycles + seed * 6.28) * waveAmpR;
        const rawY = baseY + Math.cos(u * Math.PI * 2 + seed * 9.4) * waveAmpY;
        const y = Math.min(-0.75, Math.max(-16.2, rawY));

        const cx = Math.cos(theta) * r;
        const cz = Math.sin(theta) * r;

        // Taper smoothly to sleek needle tips at both ends
        const taper = Math.pow(Math.sin(u * Math.PI), 0.58);
        const hw = halfWidth * taper;

        // Smoothly rolling cross-section vector combining vertical + radial so visible from any angle
        const roll = rollBase + Math.sin(u * Math.PI * 2 + seed * 12.0) * 0.48;
        const rx = Math.cos(theta);
        const rz = Math.sin(theta);
        const wx = rx * Math.sin(roll) * hw;
        const wy = Math.cos(roll) * hw;
        const wz = rz * Math.sin(roll) * hw;

        uwPositions.push(cx - wx, y - wy, cz - wz);
        uwPositions.push(cx + wx, y + wy, cz + wz);

        uwUvs.push(u, 0, u, 1);
        uwSeeds.push(seed, seed);
        uwSpeeds.push(speed, speed);
        uwFreqs.push(freq, freq);

        if (s < segs) {
          const v0 = baseVertex + s * 2;
          const v1 = v0 + 1;
          const v2 = v0 + 2;
          const v3 = v0 + 3;
          uwIndices.push(v0, v2, v1, v1, v2, v3);
        }
      }
    }

    const uwGeo = new THREE.BufferGeometry();
    uwGeo.setAttribute('position', new THREE.Float32BufferAttribute(uwPositions, 3));
    uwGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uwUvs, 2));
    uwGeo.setAttribute('aSeed', new THREE.Float32BufferAttribute(uwSeeds, 1));
    uwGeo.setAttribute('aSpeed', new THREE.Float32BufferAttribute(uwSpeeds, 1));
    uwGeo.setAttribute('aFreq', new THREE.Float32BufferAttribute(uwFreqs, 1));
    uwGeo.setIndex(uwIndices);
    uwGeo.computeBoundingSphere();

    const uwMesh = new THREE.Mesh(uwGeo, this.underwaterRibbonMat);
    uwMesh.renderOrder = 8; // Beneath translucent water surface
    uwMesh.frustumCulled = false;
    this.group.add(uwMesh);

    // 2. 20 Subtle Swirling Surface Foam Current Streaks along r = 135..156m
    const sfPositions: number[] = [];
    const sfUvs: number[] = [];
    const sfSeeds: number[] = [];
    const sfSpeeds: number[] = [];
    const sfFreqs: number[] = [];
    const sfIndices: number[] = [];

    const sfCount = 20;
    const sfSegs = 30;
    for (let i = 0; i < sfCount; i++) {
      const startAngle = (i / sfCount) * Math.PI * 2 + (rng() - 0.5) * 0.22;
      const arcSpan = 0.34 + rng() * 0.32;
      const baseR = 135.5 + (i % 4) * 6.2 + (rng() - 0.5) * 2.2;
      const waveAmpR = 0.9 + rng() * 1.4;
      const halfWidth = 0.45 + rng() * 0.52;
      const seed = rng();
      const speed = 0.38 + ((baseR - 135.0) / 21.0) * 0.22 + rng() * 0.1;
      const freq = 1.8 + rng() * 1.4;

      const baseVertex = sfPositions.length / 3;
      for (let s = 0; s <= sfSegs; s++) {
        const u = s / sfSegs;
        const theta = startAngle + u * arcSpan;
        const r = baseR + Math.sin(u * Math.PI * 2 + seed * 6.28) * waveAmpR;
        const cx = Math.cos(theta) * r;
        const cz = Math.sin(theta) * r;

        const taper = Math.pow(Math.sin(u * Math.PI), 0.55);
        const hw = halfWidth * taper;
        const rx = Math.cos(theta) * hw;
        const rz = Math.sin(theta) * hw;

        sfPositions.push(cx - rx, 0.0, cz - rz);
        sfPositions.push(cx + rx, 0.0, cz + rz);

        sfUvs.push(u, 0, u, 1);
        sfSeeds.push(seed, seed);
        sfSpeeds.push(speed, speed);
        sfFreqs.push(freq, freq);

        if (s < sfSegs) {
          const v0 = baseVertex + s * 2;
          const v1 = v0 + 1;
          const v2 = v0 + 2;
          const v3 = v0 + 3;
          sfIndices.push(v0, v2, v1, v1, v2, v3);
        }
      }
    }

    const sfGeo = new THREE.BufferGeometry();
    sfGeo.setAttribute('position', new THREE.Float32BufferAttribute(sfPositions, 3));
    sfGeo.setAttribute('uv', new THREE.Float32BufferAttribute(sfUvs, 2));
    sfGeo.setAttribute('aSeed', new THREE.Float32BufferAttribute(sfSeeds, 1));
    sfGeo.setAttribute('aSpeed', new THREE.Float32BufferAttribute(sfSpeeds, 1));
    sfGeo.setAttribute('aFreq', new THREE.Float32BufferAttribute(sfFreqs, 1));
    sfGeo.setIndex(sfIndices);
    sfGeo.computeBoundingSphere();

    const sfMesh = new THREE.Mesh(sfGeo, this.surfaceStreakMat);
    sfMesh.renderOrder = 11; // Rides cleanly atop OceanSurface (renderOrder 10)
    sfMesh.frustumCulled = false;
    this.group.add(sfMesh);
  }

  /**
   * Build 18 dramatic coastal basalt sea-stack spires, weathered volcanic rock arches,
   * and twin sea crags ringing the outer sanctuary horizon (r = 162..176m) with wide
   * sunlit ocean channels between them!
   */
  private buildBasaltSeaStackRing(): void {
    const rng = mulberry32(99173);
    const acc: RawMeshAccumulator = { positions: [], normals: [], colors: [], indices: [] };
    const collarPos: number[] = [];
    const collarUvs: number[] = [];
    const collarPhase: number[] = [];
    const collarIdx: number[] = [];

    // BotW painterly coastal basalt vertex color ramp
    const basaltColorFn = (
      x: number,
      y: number,
      z: number,
      nx: number,
      ny: number,
      nz: number
    ): [number, number, number] => {
      const strata = Math.sin(y * 0.62 + x * 0.08 - z * 0.07) * 0.5 + 0.5;
      const grain = Math.sin(x * 0.37 + z * 0.41) * Math.cos(y * 0.45) * 0.5 + 0.5;

      // Deep underwater reef root slate-blue -> wet dark tidal basalt -> dry sunlit volcanic rock
      const deepCol: [number, number, number] = [0.13, 0.24, 0.36];
      const wetTideCol: [number, number, number] = [0.17, 0.25, 0.33];
      const dryCliffCol: [number, number, number] = [0.33 + strata * 0.09, 0.40 + strata * 0.08, 0.47 + strata * 0.06];
      const warmSunRock: [number, number, number] = [0.48, 0.51, 0.52];

      let r: number;
      let g: number;
      let b: number;

      if (y < -2.0) {
        const t = smoothstep(-22.0, -2.0, y);
        r = deepCol[0] + (wetTideCol[0] - deepCol[0]) * t;
        g = deepCol[1] + (wetTideCol[1] - deepCol[1]) * t;
        b = deepCol[2] + (wetTideCol[2] - deepCol[2]) * t;
        // Underwater marine moss on flat submerged ledges
        if (ny > 0.55) {
          const m = smoothstep(0.55, 0.85, ny) * smoothstep(-18.0, -4.0, y) * 0.45;
          r = r * (1 - m) + 0.14 * m;
          g = g * (1 - m) + 0.39 * m;
          b = b * (1 - m) + 0.35 * m;
        }
      } else {
        const dryT = smoothstep(-0.8, 3.2, y);
        r = wetTideCol[0] + (dryCliffCol[0] - wetTideCol[0]) * dryT;
        g = wetTideCol[1] + (dryCliffCol[1] - wetTideCol[1]) * dryT;
        b = wetTideCol[2] + (dryCliffCol[2] - wetTideCol[2]) * dryT;

        // Subtle warm weathered ridge tint higher up
        const highT = smoothstep(7.0, 22.0, y) * (0.35 + grain * 0.45);
        r = r * (1 - highT) + warmSunRock[0] * highT;
        g = g * (1 - highT) + warmSunRock[1] * highT;
        b = b * (1 - highT) + warmSunRock[2] * highT;

        // Pale mineral/barnacle sea-spray crust right along tide line (+0.3..+1.7m)
        const saltBand = smoothstep(0.0, 0.7, y) * smoothstep(2.1, 0.9, y) * (0.28 + grain * 0.25);
        r = r * (1 - saltBand) + 0.52 * saltBand;
        g = g * (1 - saltBand) + 0.60 * saltBand;
        b = b * (1 - saltBand) + 0.64 * saltBand;

        // Lush Zelda BotW emerald coastal grass & moss caps on flat elevated crowns!
        const mossMask = smoothstep(4.0, 7.5, y) * smoothstep(0.52, 0.78, ny);
        if (mossMask > 0.001) {
          const mossR = 0.27 + grain * 0.14;
          const mossG = 0.62 + grain * 0.15;
          const mossB = 0.30 + grain * 0.07;
          r = r * (1 - mossMask) + mossR * mossMask;
          g = g * (1 - mossMask) + mossG * mossMask;
          b = b * (1 - mossMask) + mossB * mossMask;
        }
      }

      // Tiny directional facet micro-variation using nx/nz
      const facet = 0.96 + 0.06 * (nx * 0.6 + nz * 0.4);
      return [
        Math.min(1, Math.max(0, r * facet)),
        Math.min(1, Math.max(0, g * facet)),
        Math.min(1, Math.max(0, b * facet)),
      ];
    };

    const addSurfCollar = (cx: number, cz: number, innerR: number, outerR: number, phase: number) => {
      const segs = 28;
      const baseV = collarPos.length / 3;
      for (let s = 0; s <= segs; s++) {
        const u = s / segs;
        const ang = u * Math.PI * 2;
        const wob = 1.0 + 0.12 * Math.sin(ang * 3.0 + phase) + 0.07 * Math.cos(ang * 5.0 - phase * 1.4);
        const rIn = innerR * wob;
        const rOut = outerR * wob;
        const cs = Math.cos(ang);
        const sn = Math.sin(ang);

        collarPos.push(cx + cs * rIn, 0, cz + sn * rIn);
        collarPos.push(cx + cs * rOut, 0, cz + sn * rOut);
        collarUvs.push(u, 0, u, 1);
        collarPhase.push(phase, phase);

        if (s < segs) {
          const v0 = baseV + s * 2;
          collarIdx.push(v0, v0 + 2, v0 + 1, v0 + 1, v0 + 2, v0 + 3);
        }
      }
    };

    const addBasaltColumn = (
      cx: number,
      cz: number,
      waterRadius: number,
      topHeight: number,
      leanX: number,
      leanZ: number,
      sides: number,
      seed: number
    ) => {
      const yBottom = -28.0;
      const hSegs = 12;
      const rSegs = sides;
      const positions: number[] = [];
      const indices: number[] = [];

      for (let j = 0; j <= hSegs; j++) {
        const v = j / hSegs;
        // Distribute rings with extra fidelity near waterline & crown
        const y = THREE.MathUtils.lerp(yBottom, topHeight, v);
        const hNorm = Math.max(0, (y - 0) / Math.max(topHeight, 1.0));

        // Wide submerged buttress -> wave-carved sea-level undercut -> stepped towering spire!
        const underSplay = y < 0 ? 1.0 + Math.pow(Math.min(1, -y / 28.0), 1.3) * 0.72 : 1.0;
        const tidalNotch = 1.0 - 0.14 * Math.exp(-Math.pow((y - 0.2) / 1.9, 2.0));
        const topTaper = y > 0 ? 1.0 - Math.pow(hNorm, 1.35) * 0.42 : 1.0;
        const strataStep = 1.0 + Math.sin(y * 0.72 + seed * 10.0) * 0.065;
        const ringR = waterRadius * underSplay * tidalNotch * topTaper * strataStep;

        const drift = Math.max(0, (y + 10.0) / (topHeight + 10.0));
        const ox = cx + leanX * drift * drift;
        const oz = cz + leanZ * drift * drift;

        for (let i = 0; i <= rSegs; i++) {
          const ang = (i / rSegs) * Math.PI * 2 + seed * 3.14;
          // Angular basalt columnar fluting + rugged natural fractures
          const flute =
            1.0 +
            0.14 * Math.cos(ang * 3.0 + seed * 7.0) +
            0.09 * Math.sin(ang * 5.0 + y * 0.14 + seed * 11.0);
          const rad = ringR * flute;
          // Craggy crown rim height variation
          const crownJut = j === hSegs ? Math.sin(ang * 2.0 + seed * 5.0) * 0.85 : 0.0;
          positions.push(ox + Math.cos(ang) * rad, y + crownJut, oz + Math.sin(ang) * rad);
        }
      }

      const stride = rSegs + 1;
      for (let j = 0; j < hSegs; j++) {
        for (let i = 0; i < rSegs; i++) {
          const a = j * stride + i;
          const b = a + 1;
          const c = (j + 1) * stride + i;
          const d = c + 1;
          // Outward-facing CCW winding: (c - a) x (b - a) points radially outward
          indices.push(a, c, b, b, c, d);
        }
      }

      // Close weathered rocky crown cap cleanly (upward-facing +Y normals!)
      const capCenterIdx = positions.length / 3;
      positions.push(cx + leanX, topHeight + 0.95, cz + leanZ);
      const topRingStart = hSegs * stride;
      for (let i = 0; i < rSegs; i++) {
        indices.push(topRingStart + i, capCenterIdx, topRingStart + i + 1);
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.setIndex(indices);
      appendGeometryWithVertexColors(acc, geo, basaltColorFn);
      geo.dispose();
    };

    const addSeaArch = (
      cx: number,
      cz: number,
      tangentAngle: number,
      halfSpan: number,
      archHeight: number,
      tubeRad: number,
      seed: number
    ) => {
      const uSegs = 22;
      const vSegs = 8;
      const tx = Math.cos(tangentAngle);
      const tz = Math.sin(tangentAngle);
      const nx = -tz;
      const nz = tx;

      const positions: number[] = [];
      const indices: number[] = [];

      const archPoint = (s: number): [number, number, number] => {
        // s in [-1, 1]: submerged basalt feet at y = -28m rising gracefully to archHeight!
        const horiz = s * halfSpan;
        const y = archHeight - (archHeight + 28.0) * Math.pow(Math.abs(s), 2.15);
        const bend = Math.sin(s * Math.PI) * 1.6 * Math.sin(seed * 9.0);
        return [cx + tx * horiz + nx * bend, y, cz + tz * horiz + nz * bend];
      };

      for (let j = 0; j <= uSegs; j++) {
        const s = -1.0 + (j / uSegs) * 2.0;
        const p = archPoint(s);
        const pNext = archPoint(Math.min(1.0, s + 0.04));
        const pPrev = archPoint(Math.max(-1.0, s - 0.04));

        // Curve tangent
        let dtx = pNext[0] - pPrev[0];
        let dty = pNext[1] - pPrev[1];
        let dtz = pNext[2] - pPrev[2];
        const dtl = Math.hypot(dtx, dty, dtz) || 1;
        dtx /= dtl;
        dty /= dtl;
        dtz /= dtl;

        // Binormal B = normalize(cross(T, N_plane))
        let bx = dty * nz - dtz * 0;
        let by = dtz * nx - dtx * nz;
        let bz = dtx * 0 - dty * nx;
        const bl = Math.hypot(bx, by, bz) || 1;
        bx /= bl;
        by /= bl;
        bz /= bl;

        // Massive roots below water, sculpted keystone arch span above
        const rootScale = p[1] < 0 ? 1.0 + Math.min(1, -p[1] / 26.0) * 0.75 : 0.84 + 0.24 * Math.abs(s);
        const ribR = tubeRad * rootScale * (1.0 + 0.1 * Math.sin(s * 9.0 + seed * 6.0));

        for (let i = 0; i <= vSegs; i++) {
          const ang = (i / vSegs) * Math.PI * 2;
          const ca = Math.cos(ang);
          const sa = Math.sin(ang);
          // Slightly wider horizontally, rugged craggy octagonal ribs
          const flute = 1.0 + 0.14 * Math.cos(ang * 3.0 + s * 4.0 + seed * 5.0);
          const rx = ribR * flute * 1.15;
          const ry = ribR * flute * 0.92;

          positions.push(
            p[0] + (nx * ca * rx + bx * sa * ry),
            p[1] + by * sa * ry,
            p[2] + (nz * ca * rx + bz * sa * ry)
          );
        }
      }

      const stride = vSegs + 1;
      for (let j = 0; j < uSegs; j++) {
        for (let i = 0; i < vSegs; i++) {
          const a = j * stride + i;
          const b = a + 1;
          const c = (j + 1) * stride + i;
          const d = c + 1;
          // Outward-facing CCW winding: (dP/dang) x (dP/ds) points radially outward
          indices.push(a, b, c, b, d, c);
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.setIndex(indices);
      appendGeometryWithVertexColors(acc, geo, basaltColorFn);
      geo.dispose();
    };

    const formationCount = 18;
    for (let i = 0; i < formationCount; i++) {
      // Organic uneven angular placement around perimeter, keeping generous ocean channels
      const baseAngle = (i / formationCount) * Math.PI * 2 + (rng() - 0.5) * 0.11;
      const dist = 162.5 + rng() * 13.5; // r = 162.5 .. 176.0m
      const cx = Math.cos(baseAngle) * dist;
      const cz = Math.sin(baseAngle) * dist;
      const tangentAngle = baseAngle + Math.PI * 0.5 + (rng() - 0.5) * 0.42;
      const seed = rng() * 100.0;

      // Distribute 5 dramatic Sea Arches, 5 Twin Crags, and 8 towering Basalt Column Spires
      const archetype = i % 7 === 1 || i % 7 === 5 ? 'arch' : i % 3 === 0 ? 'twin' : 'spire';

      if (archetype === 'arch') {
        const halfSpan = 10.5 + rng() * 4.5;
        const archH = 13.5 + rng() * 8.5;
        const tubeR = 3.1 + rng() * 1.1;
        addSeaArch(cx, cz, tangentAngle, halfSpan, archH, tubeR, seed);

        // Companion weathered shoulder sea-stack beside one leg
        const tx = Math.cos(tangentAngle);
        const tz = Math.sin(tangentAngle);
        const legOff = halfSpan * 0.88;
        addBasaltColumn(cx + tx * (legOff + 4.5), cz + tz * (legOff + 4.5), 3.4 + rng() * 1.4, 8.5 + rng() * 6.5, tx * 1.2, tz * 1.2, 7, seed + 1.3);
        addBasaltColumn(cx - tx * (legOff + 3.8), cz - tz * (legOff + 3.8), 2.8 + rng() * 1.2, 4.5 + rng() * 4.2, -tx * 0.8, -tz * 0.8, 6, seed + 2.7);

        // Waterline foam collars around both arch footings
        const footDist = halfSpan * Math.pow(archH / (archH + 28.0), 1 / 2.15);
        addSurfCollar(cx + tx * footDist, cz + tz * footDist, tubeR * 0.9, tubeR * 0.9 + 4.2, seed);
        addSurfCollar(cx - tx * footDist, cz - tz * footDist, tubeR * 0.9, tubeR * 0.9 + 4.2, seed + 2.1);
      } else if (archetype === 'twin') {
        const tx = Math.cos(tangentAngle);
        const tz = Math.sin(tangentAngle);
        const mainH = 16.0 + rng() * 11.0;
        const mainR = 4.6 + rng() * 1.9;
        // Two leaning split basalt headlands framing a sunlit vertical cleft
        addBasaltColumn(cx + tx * 4.4, cz + tz * 4.4, mainR, mainH, tx * 2.4, tz * 2.4, 8, seed);
        addBasaltColumn(cx - tx * 4.8, cz - tz * 4.8, mainR * 0.82, mainH * (0.64 + rng() * 0.2), -tx * 2.0, -tz * 2.0, 7, seed + 3.1);
        // Low wave-washed basalt skerry shelf
        addBasaltColumn(cx + tx * 10.5 - tz * 2.5, cz + tz * 10.5 + tx * 2.5, 3.0 + rng() * 1.3, 2.2 + rng() * 2.4, 0, 0, 6, seed + 5.7);

        addSurfCollar(cx + tx * 4.4, cz + tz * 4.4, mainR * 0.82, mainR * 0.82 + 4.4, seed);
        addSurfCollar(cx - tx * 4.8, cz - tz * 4.8, mainR * 0.68, mainR * 0.68 + 3.9, seed + 1.9);
      } else {
        // Monumental clustered hexagonal basalt sea-stack spire
        const mainH = 15.0 + rng() * 13.5;
        const mainR = 5.0 + rng() * 2.2;
        const leanAng = rng() * Math.PI * 2;
        addBasaltColumn(cx, cz, mainR, mainH, Math.cos(leanAng) * 2.2, Math.sin(leanAng) * 2.2, 8, seed);

        // 2-3 stepped basalt shoulder pillars hugging the primary crag
        const subCount = 2 + (i % 2);
        for (let k = 0; k < subCount; k++) {
          const sa = tangentAngle + k * 2.2 + (rng() - 0.5) * 0.7;
          const sr = mainR * (0.85 + rng() * 0.5);
          const subR = mainR * (0.45 + rng() * 0.24);
          const subH = mainH * (0.28 + rng() * 0.36);
          addBasaltColumn(cx + Math.cos(sa) * sr, cz + Math.sin(sa) * sr, subR, subH, Math.cos(sa) * 1.1, Math.sin(sa) * 1.1, 7, seed + k * 4.1 + 1.7);
        }

        addSurfCollar(cx, cz, mainR * 0.92, mainR * 0.92 + 5.0, seed);
      }
    }

    // Assemble merged vertex-colored basalt sea-stack mesh
    const rockGeo = new THREE.BufferGeometry();
    rockGeo.setAttribute('position', new THREE.Float32BufferAttribute(acc.positions, 3));
    rockGeo.setAttribute('normal', new THREE.Float32BufferAttribute(acc.normals, 3));
    rockGeo.setAttribute('color', new THREE.Float32BufferAttribute(acc.colors, 3));
    rockGeo.setIndex(acc.indices);
    rockGeo.computeBoundingSphere();

    // Upgrade to BotW cel-shaded toon material with full vertex colors, underwater caustics,
    // sunlit Fresnel rim glow, and synchronized dual-regime sky/underwater fog!
    const srcMat = new THREE.MeshStandardMaterial({
      name: 'outer_basalt_reef',
      color: 0xffffff,
      roughness: 0.92,
    });
    const basaltMat = upgradeToBotWToon(srcMat, {
      rimStrength: 0.58,
      rimPower: 2.7,
      causticsScale: 0.62,
    });
    basaltMat.vertexColors = true;
    basaltMat.customProgramCacheKey = () => 'botw_toon_outer_basalt_vcol';
    basaltMat.needsUpdate = true;

    const rockMesh = new THREE.Mesh(rockGeo, basaltMat);
    rockMesh.castShadow = true;
    rockMesh.receiveShadow = true;
    this.group.add(rockMesh);

    // Subtle distance-faded BotW anime ink silhouette outline around the sea-stacks
    const outlineMat = createAnimeOutlineMaterial(0.11, '#162d4c');
    const outlineMesh = new THREE.Mesh(rockGeo, outlineMat);
    outlineMesh.castShadow = false;
    outlineMesh.receiveShadow = false;
    this.group.add(outlineMesh);

    // Merged waterline surf collars lapping organically around all 18 sea-stacks
    const collarGeo = new THREE.BufferGeometry();
    collarGeo.setAttribute('position', new THREE.Float32BufferAttribute(collarPos, 3));
    collarGeo.setAttribute('uv', new THREE.Float32BufferAttribute(collarUvs, 2));
    collarGeo.setAttribute('aPhase', new THREE.Float32BufferAttribute(collarPhase, 1));
    collarGeo.setIndex(collarIdx);
    collarGeo.computeBoundingSphere();

    const collarMesh = new THREE.Mesh(collarGeo, this.surfCollarMat);
    collarMesh.renderOrder = 11;
    collarMesh.frustumCulled = false;
    this.group.add(collarMesh);
  }

  public update(_dt: number, time: number): void {
    this.underwaterRibbonMat.uniforms.uTime.value = time;
    this.surfaceStreakMat.uniforms.uTime.value = time;
    this.surfCollarMat.uniforms.uTime.value = time;
  }

  /**
   * Playful, exhilarating swirling ocean jet-stream boundary force.
   * Beyond r = 132m, smoothly curves Yuki clockwise along the luminous current ribbons
   * and gently back toward the sanctuary while streaming sparkling bubbles behind her —
   * zero abrupt invisible-wall stops!
   */
  public applyBoundaryCurrent(
    pos: THREE.Vector3,
    vel: THREE.Vector3,
    dt: number,
    particles: OceanParticles
  ): { inCurrent: boolean; strength: number } {
    const r = Math.hypot(pos.x, pos.z);
    if (r <= 132.0) {
      this.bubbleAccum = 0;
      return { inCurrent: false, strength: 0 };
    }

    // Smooth 0..1 current intensity ramping gracefully from r = 132m to r = 155m
    const strength = smoothstep(132.0, 155.0, r);
    const invR = 1.0 / r;

    // Radial outward unit vector (rx, rz) and clockwise tangential unit vector (tx, tz)
    const rx = pos.x * invR;
    const rz = pos.z * invR;
    const tx = -rz;
    const tz = rx;

    const vRad = vel.x * rx + vel.z * rz;
    const vTan = vel.x * tx + vel.z * tz;

    // 1. Exhilarating clockwise tangential jet-stream sweep matching ribbon flow!
    const targetTan = Math.min(21.5, Math.max(vTan, 10.5 + 8.5 * strength));
    const tanBlend = 1.0 - Math.exp(-(1.8 + 4.4 * strength) * dt);
    const dTan = (targetTan - vTan) * tanBlend;
    vel.x += tx * dTan;
    vel.z += tz * dTan;

    // 2. Gentle inward curving return force (stronger near r = 155m so Yuki bends cleanly inward)
    const targetRad = -(1.4 + 10.6 * strength * strength);
    const radRate = vRad > 0 ? 1.8 + 6.8 * strength : 0.9 + 2.4 * strength;
    const radBlend = 1.0 - Math.exp(-radRate * dt);
    const dRad = (targetRad - vRad) * radBlend;
    vel.x += rx * dRad;
    vel.z += rz * dRad;

    // Gentle buoyant lift if Yuki dives deep inside the outer current channel
    if (pos.y < -18.5) {
      vel.y += (1.2 + 1.8 * strength) * dt;
    }

    // 3. Soft safety turn-in beyond r = 156m so Yuki never escapes the heightmap or hits sea-stacks
    if (r > 156.0) {
      const overshoot = r - 156.0;
      const smoothPull = overshoot * (1.0 - Math.exp(-9.0 * dt));
      const maxClampPull = Math.max(0, r - 159.5);
      const pull = Math.max(smoothPull, maxClampPull);
      pos.x -= rx * pull;
      pos.z -= rz * pull;

      // Softly convert any remaining outward velocity into graceful inward-tangential glide
      const postRad = vel.x * rx + vel.z * rz;
      if (postRad > -2.5) {
        const fix = (-2.5 - postRad) * (1.0 - Math.exp(-12.0 * dt));
        vel.x += rx * fix;
        vel.z += rz * fix;
      }
    }

    // 4. Emit lively streaming current bubbles behind & around Yuki when submerged!
    if (pos.y < 0.45 && strength > 0.03) {
      this.bubbleAccum += dt;
      const interval = THREE.MathUtils.lerp(0.105, 0.022, strength);
      let spawned = 0;
      while (this.bubbleAccum >= interval && spawned < 3) {
        this.bubbleAccum -= interval;
        spawned++;

        const spreadR = (Math.random() - 0.5) * 1.9;
        const spreadT = -0.7 - Math.random() * 1.2;
        const spreadY = (Math.random() - 0.5) * 1.1;

        this.tmpPos.set(
          pos.x + rx * spreadR + tx * spreadT,
          Math.min(-0.18, pos.y + spreadY),
          pos.z + rz * spreadR + tz * spreadT
        );
        const jetSpd = 4.2 + 5.8 * strength + Math.random() * 2.4;
        this.tmpVel.set(
          tx * jetSpd - rx * (1.2 + strength * 1.8) + (Math.random() - 0.5) * 0.9,
          0.65 + Math.random() * 1.1,
          tz * jetSpd - rz * (1.2 + strength * 1.8) + (Math.random() - 0.5) * 0.9
        );

        particles.spawnBubble(
          this.tmpPos,
          this.tmpVel,
          0.055 + Math.random() * (0.065 + 0.055 * strength),
          1.4 + Math.random() * 1.1
        );
      }
    }

    return { inCurrent: true, strength };
  }
}
