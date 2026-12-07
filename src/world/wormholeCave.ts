import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { SharedOceanUniforms, stylizeModelBotW } from '../shaders/toonMaterial';
import { RelativisticPhysicsEngine } from '../space/relativityPhysics';

// World placement of the Relativity Wormhole Sea-Cave ("Morris-Thorne Grotto"):
// Located ~38m east of Central Lagoon spawn (0, 12), mirroring Spark Grotto on the west!
export const WORMHOLE_CAVE_X = 38.0;
export const WORMHOLE_CAVE_Z = 8.0;
// Local +Z submerged underwater entrance tunnel rotated by YAW points directly toward (0, 12)!
export const WORMHOLE_CAVE_YAW = Math.atan2(0 - WORMHOLE_CAVE_X, 12 - WORMHOLE_CAVE_Z);

// Local center of the floating Morris-Thorne traversable wormhole inside the completely submerged basalt cavern
export const WORMHOLE_LOCAL_X = 0.0;
export const WORMHOLE_LOCAL_Y = -8.2;
export const WORMHOLE_LOCAL_Z = -1.2;
export const WORMHOLE_THROAT_RADIUS = 2.45; // b_0 in Morris-Thorne metric r(l) = sqrt(b_0^2 + l^2)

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
 * Exact 1:1 TypeScript port of eval_wormhole_cave_sdf() from scripts/build_wormhole_cave.py.
 *   < 0 : solid basalt island / cavern rock
 *   > 0 : open ocean water / submerged arched tunnel / grand vaulted wormhole chamber
 */
export function evalWormholeCaveSdf(x: number, y: number, z: number): number {
  const rMain = Math.hypot((x - 0.5) / 21.5, (z + 1.0) / 21.5);
  const hMain = -28.0 + 41.5 * Math.exp(-rMain * rMain * 0.88);

  const rNw = Math.hypot((x + 9.2) / 14.0, (z + 3.5) / 14.0);
  const hNw = -28.0 + 36.8 * Math.exp(-rNw * rNw * 1.04);

  const rNe = Math.hypot((x - 9.8) / 14.2, (z - 2.0) / 14.2);
  const hNe = -28.0 + 37.2 * Math.exp(-rNe * rNe * 1.02);

  const rFront = Math.hypot(x / 15.2, (z - 9.5) / 12.0);
  const hFront = -28.0 + 35.5 * Math.exp(-rFront * rFront * 1.06);

  const mountainTop = smax(smax(hMain, hNw, 3.4), smax(hNe, hFront, 3.4), 3.8);
  const extCragScale = 1.0 - 0.70 * smoothstep(0.0, 3.8, y);
  const cragExt =
    (1.02 * Math.sin(x * 0.25 - z * 0.21) * Math.cos(z * 0.26 + y * 0.15) +
      0.56 * Math.sin(x * 0.54 + y * 0.34 - z * 0.42) +
      0.34 * Math.cos(y * 0.82 - x * 0.24)) *
    extCragScale;

  let dMountain = (y - (mountainTop + cragExt * 0.82)) * 0.72;
  const rBound = Math.hypot(x, z) - 24.5;
  dMountain = smax(dMountain, rBound, 2.4);
  dMountain = smax(dMountain, -27.5 - y, 1.5);

  // 2. Grand completely submerged vaulted chamber (floor ~ -14.8m, solid basalt roof ~ -1.8m)
  const cy = -8.3;
  const cz = -1.2;
  const rxC = 10.6 + 0.65 * Math.sin(Math.atan2(x, z - cz) * 3.0 + 0.9);
  const rzC = 10.4;
  const ryC = y >= cy ? 6.4 : 6.6;
  const cavernNoise =
    0.48 * Math.sin(x * 0.46 + y * 0.40) * Math.cos(z * 0.48 - y * 0.32) +
    0.22 * Math.sin(x * 1.02 - z * 0.92 + y * 0.70);

  const dCavern =
    (Math.sqrt((x / rxC) ** 2 + ((y - cy) / ryC) ** 2 + ((z - cz) / rzC) ** 2) - 1.0) * 8.2 + cavernNoise;

  // 3. Wide grand submerged underwater archway (+Z, y = -11.8m .. -3.4m)
  const tZ = Math.max(0, Math.min(1, (z - 4.8) / 19.0));
  const tunCx = -0.65 * Math.sin(tZ * Math.PI);
  const flare = 1.0 + 0.34 * smoothstep(0.48, 1.0, tZ);
  const tunRx = 5.40 * flare;
  const tunCy = -7.6;
  const tunRy = 4.15 * (1.0 + 0.14 * smoothstep(0.55, 1.0, tZ));
  const tunCross = (Math.hypot((x - tunCx) / tunRx, (y - tunCy) / tunRy) - 1.0) * 3.8;
  const tunLen = Math.max(4.0 - z, z - 27.5);
  const dTunnel = Math.max(tunCross, tunLen) + cavernNoise * 0.50;

  const dVoid = smin(dCavern, dTunnel, 2.4);
  return smax(dMountain, -dVoid, 1.45);
}

/**
 * The Ocean-Side Relativity Cave ("Morris-Thorne Grotto") housing an exact RK4
 * ray-traced Morris-Thorne / Ellis-Bronnikov traversable wormhole:
 *   ds^2 = -c^2 dt^2 + dl^2 + (b_0^2 + l^2)(dtheta^2 + sin^2(theta) dphi^2)
 *
 * Looking into the spherical throat reveals a LIVE geodesically ray-traced view of the
 * Space Level (3-body star system, spinning Kerr black hole, merging binary black holes),
 * while rays skimming outside b_0 bend around the photon sphere into exact Einstein rings
 * of the glowing basalt cavern!
 */
export class WormholeCave {
  public readonly group = new THREE.Group();
  public readonly center = new THREE.Vector3(WORMHOLE_CAVE_X, 0, WORMHOLE_CAVE_Z);
  public readonly wormholeWorldPos: THREE.Vector3;
  public readonly tunnelMouthWorldPos: THREE.Vector3;
  public readonly throatRadius = WORMHOLE_THROAT_RADIUS;

  private readonly cosYaw = Math.cos(WORMHOLE_CAVE_YAW);
  private readonly sinYaw = Math.sin(WORMHOLE_CAVE_YAW);

  private caveMat: THREE.ShaderMaterial | null = null;
  private wormholeMat: THREE.ShaderMaterial;
  private wormholeMesh: THREE.Mesh;
  private sealMat: THREE.ShaderMaterial;
  private sealMesh: THREE.Mesh;

  // Post-Quantum Lattice Cryptography Seal (ML-KEM-1024):
  // Sealed until Yuki discovers the sealed archway and obtains decryption keys from DGX Spark!
  public sealDiscovered = false;
  public hasLatticeKey = false;
  public sealUnlocked = false;
  private sealDissolve = 0.0; // 0 = solid locked lattice barrier, 1 = fully dissolved open!
  private lockBounceCooldown = 0.0;
  private onSealDiscovered: (() => void) | null = null;
  private onBlockedBySeal: (() => void) | null = null;
  private onSealUnlocked: (() => void) | null = null;

  private throatLight: THREE.PointLight;
  private entranceBeaconLight: THREE.PointLight;
  private tunnelLight: THREE.PointLight;

  constructor(callbacks?: {
    onSealDiscovered?: () => void;
    onBlockedBySeal?: () => void;
    onSealUnlocked?: () => void;
  }) {
    this.onSealDiscovered = callbacks?.onSealDiscovered ?? null;
    this.onBlockedBySeal = callbacks?.onBlockedBySeal ?? null;
    this.onSealUnlocked = callbacks?.onSealUnlocked ?? null;
    this.group.position.set(WORMHOLE_CAVE_X, 0, WORMHOLE_CAVE_Z);
    this.group.rotation.y = WORMHOLE_CAVE_YAW;

    const ww = this.localToWorld(WORMHOLE_LOCAL_X, WORMHOLE_LOCAL_Z);
    this.wormholeWorldPos = new THREE.Vector3(ww.x, WORMHOLE_LOCAL_Y, ww.z);

    const tw = this.localToWorld(0.0, 21.5);
    this.tunnelMouthWorldPos = new THREE.Vector3(tw.x, -7.6, tw.z);

    // Atmospheric cosmic Cherenkov lighting emanating from the wormhole throat & crystal archway
    this.throatLight = new THREE.PointLight('#8ab8ff', 3.4, 28, 1.25);
    this.throatLight.position.set(WORMHOLE_LOCAL_X, WORMHOLE_LOCAL_Y + 0.4, WORMHOLE_LOCAL_Z);
    this.group.add(this.throatLight);

    this.entranceBeaconLight = new THREE.PointLight('#ff8456', 3.2, 34, 1.2);
    this.entranceBeaconLight.position.set(-0.4, -7.6, 20.5);
    this.group.add(this.entranceBeaconLight);

    this.tunnelLight = new THREE.PointLight('#6ce4ff', 2.4, 24, 1.3);
    this.tunnelLight.position.set(-0.6, -7.6, 11.2);
    this.group.add(this.tunnelLight);

    // Post-Quantum Lattice Cryptographic Energy Seal spanning the submerged entrance archway!
    this.sealMat = this.createLatticeSealMaterial();
    const sealGeo = new THREE.CircleGeometry(6.6, 48);
    this.sealMesh = new THREE.Mesh(sealGeo, this.sealMat);
    this.sealMesh.position.set(-0.45, -7.6, 17.6);
    this.sealMesh.renderOrder = 12;
    this.group.add(this.sealMesh);

    // Exact RK4 Morris-Thorne Geodesic Ray-Traced Wormhole Portal Sphere!
    // Rendered with BackSide so the camera never clips out even while crossing l -> 0!
    this.wormholeMat = this.createMorrisThornePortalMaterial();
    const portalGeo = new THREE.SphereGeometry(6.8, 48, 36);
    this.wormholeMesh = new THREE.Mesh(portalGeo, this.wormholeMat);
    this.wormholeMesh.position.set(WORMHOLE_LOCAL_X, WORMHOLE_LOCAL_Y, WORMHOLE_LOCAL_Z);
    this.wormholeMesh.renderOrder = 14;
    this.wormholeMesh.frustumCulled = false;
    this.group.add(this.wormholeMesh);
  }

  /**
   * Shimmering 3D Post-Quantum Lattice Cryptography Seal (ML-KEM / LWE Hexagonal Lattice Matrix)
   * sealing the Wormhole Cave entrance until Yuki receives the lattice decryption keys from DGX Spark!
   */
  private createLatticeSealMaterial(): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uDissolve: { value: 0.0 },
        uHasKey: { value: 0.0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vLocal;
        varying vec3 vWorldPos;
        void main() {
          vLocal = position.xy;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform float uDissolve;
        uniform float uHasKey;
        varying vec2 vLocal;
        varying vec3 vWorldPos;

        // Crisp 2D hexagonal lattice distance (representing LWE / ML-KEM lattice basis grid!)
        float hexLattice(vec2 p) {
          p *= 1.35;
          vec2 r = vec2(1.0, 1.7320508);
          vec2 h = r * 0.5;
          vec2 a = mod(p, r) - h;
          vec2 b = mod(p - h, r) - h;
          vec2 gv = (dot(a, a) < dot(b, b)) ? a : b;
          float dEdge = max(abs(gv.x), dot(abs(gv), normalize(r)));
          return abs(0.5 - dEdge);
        }

        void main() {
          if (uDissolve >= 0.995) discard;
          // Elliptical tunnel archway mask matching tunRx/tunRy
          float rNorm = length(vec2(vLocal.x / 6.2, vLocal.y / 4.8));
          if (rNorm > 1.0) discard;

          float hex = hexLattice(vLocal + vec2(sin(uTime * 0.45) * 0.12, cos(uTime * 0.35) * 0.12));
          float gridLine = 1.0 - smoothstep(0.015, 0.055, hex);

          // Glowing lattice basis vertices (short vector points!)
          vec2 latP = vLocal * 1.15;
          vec2 fLat = fract(latP) - 0.5;
          float nodeDot = exp(-dot(fLat, fLat) * 42.0);

          // Concentric cryptographic cipher rings around keyhole core
          float dR1 = (rNorm - 0.34) / 0.025;
          float dR2 = (rNorm - 0.62) / 0.022;
          float ring1 = exp(-(dR1 * dR1));
          float ring2 = exp(-(dR2 * dR2));
          float ang = (abs(vLocal.y) + abs(vLocal.x) > 1e-5) ? atan(vLocal.y, vLocal.x) : 0.0;
          float cipherTicks = smoothstep(0.25, 0.85, sin(ang * 16.0 + uTime * 1.6)) * ring1
                            + smoothstep(0.35, 0.88, cos(ang * 24.0 - uTime * 1.1)) * ring2;

          // Center geometric lattice diamond lock emblem
          float dLock = (abs(vLocal.x) + abs(vLocal.y)) / 1.05;
          float lockCore = exp(-(dLock * dLock)) * (0.65 + 0.35 * sin(uTime * 3.4));

          // Dissolve radial wave expanding from center when key unlocks!
          float dissolveHole = smoothstep(uDissolve * 1.25 - 0.18, uDissolve * 1.25, rNorm);
          float dRim = (rNorm - uDissolve * 1.15) / 0.09;
          float dissolveRim = exp(-(dRim * dRim)) * smoothstep(0.0, 0.15, uDissolve) * (1.0 - uDissolve);

          // Locked palette: warm cryptographic amber-crimson-violet; Unlocking: dazzling emerald-cyan!
          vec3 lockedCol = mix(vec3(1.0, 0.36, 0.28), vec3(0.76, 0.34, 1.0), rNorm * 0.7 + 0.2 * sin(uTime * 2.0));
          vec3 unlockCol = vec3(0.22, 1.0, 0.78);
          vec3 baseCol = mix(lockedCol, unlockCol, max(uHasKey * 0.65, smoothstep(0.02, 0.35, uDissolve)));

          float edgeFade = 1.0 - smoothstep(0.84, 1.0, rNorm);
          float membrane = 0.14 + 0.06 * sin(rNorm * 16.0 - uTime * 2.6);
          float intensity = (membrane + gridLine * 0.82 + nodeDot * 0.95 + cipherTicks * 1.25 + lockCore * 1.1) * dissolveHole + dissolveRim * 2.4;

          vec3 col = baseCol * intensity;
          float alpha = clamp(intensity * 0.68 * edgeFade * (1.0 - uDissolve), 0.0, 0.92);
          if (alpha < 0.008) discard;
          gl_FragColor = vec4(col, alpha);
        }
      `,
    });
  }

  public grantLatticeKeys(instantOpen = false): void {
    this.sealDiscovered = true;
    this.hasLatticeKey = true;
    this.sealMat.uniforms.uHasKey.value = 1.0;
    if (instantOpen) {
      this.sealUnlocked = true;
      this.sealDissolve = 1.0;
      this.sealMat.uniforms.uDissolve.value = 1.0;
      this.sealMesh.visible = false;
      this.entranceBeaconLight.color.set('#58e8ff');
    }
  }

  public markSealDiscovered(): void {
    if (this.sealDiscovered) return;
    this.sealDiscovered = true;
    this.onSealDiscovered?.();
  }

  private createMorrisThornePortalMaterial(): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.BackSide,
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uWormholeCenter: { value: this.wormholeWorldPos.clone() },
        uThroatRadius: { value: WORMHOLE_THROAT_RADIUS },
        uBoundRadius: { value: 6.8 },
        // Live Space Level directions (seen directly through the throat l < 0!)
        uKerrDir: { value: new THREE.Vector3(0, 0.04, -1).normalize() },
        uKerrSpinAxis: { value: new THREE.Vector3(-0.18, 0.95, 0.26).normalize() },
        uBbhDir: { value: new THREE.Vector3(0.92, -0.04, -0.37).normalize() },
        uBbhSepAng: { value: 0.08 },
        uBbhPhase: { value: 0.0 },
        uBbhMerged: { value: 0.0 },
        uStarDir0: { value: new THREE.Vector3(-0.9, 0.08, -0.2).normalize() },
        uStarDir1: { value: new THREE.Vector3(-0.82, 0.06, -0.35).normalize() },
        uStarDir2: { value: new THREE.Vector3(-0.75, 0.12, 0.35).normalize() },
        uPortalYaw: { value: WORMHOLE_CAVE_YAW },
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorldPos;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        precision highp float;

        uniform float uTime;
        uniform vec3 uWormholeCenter;
        uniform float uThroatRadius;
        uniform float uBoundRadius;
        uniform vec3 uKerrDir;
        uniform vec3 uKerrSpinAxis;
        uniform vec3 uBbhDir;
        uniform float uBbhSepAng;
        uniform float uBbhPhase;
        uniform float uBbhMerged;
        uniform vec3 uStarDir0;
        uniform vec3 uStarDir1;
        uniform vec3 uStarDir2;
        uniform float uPortalYaw;

        varying vec3 vWorldPos;

        // Exact CIE-based Planck blackbody linear sRGB color from temperature T (K)
        vec3 blackbodyColor(float T) {
          float t = clamp(T, 1000.0, 40000.0) / 100.0;
          float r, g, b;
          if (t <= 66.0) {
            r = 1.0;
            g = clamp(0.390081578769 * log(max(t, 1.0)) - 0.631841443788, 0.0, 1.0);
            b = (t <= 19.0) ? 0.0 : clamp(0.543206789110 * log(max(t - 10.0, 1.0)) - 1.19625408914, 0.0, 1.0);
          } else {
            r = clamp(1.29293618606 * pow(t - 60.0, -0.1332047592), 0.0, 1.0);
            g = clamp(1.12989086089 * pow(t - 60.0, -0.0755148492), 0.0, 1.0);
            b = 1.0;
          }
          return pow(max(vec3(r, g, b), vec3(1e-6)), vec3(1.8)) * step(vec3(1e-5), vec3(r, g, b));
        }

        float hash31(vec3 p) {
          p = fract(p * 0.1031);
          p += dot(p, p.yzx + 33.33);
          return fract((p.x + p.y) * p.z);
        }

        float noise3(vec3 p) {
          vec3 i = floor(p);
          vec3 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x),
                mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
            mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
                mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
            f.z
          );
        }

        float fbm3(vec3 p) {
          float v = 0.0;
          float a = 0.5;
          for (int k = 0; k < 4; k++) {
            v += a * noise3(p);
            p = p * 2.04 + vec3(11.7, 23.1, 7.3);
            a *= 0.5;
          }
          return v;
        }

        // Sample the LIVE Space Level seen through the Morris-Thorne wormhole throat (l < 0)!
        vec3 sampleSpaceUniverse(vec3 dir) {
          vec3 d = normalize(dir);

          // 1. Deep cosmic background + subtle Milky Way dust band
          float gLat = dot(d, normalize(vec3(0.22, 0.86, 0.45))) * 3.6;
          float gal = exp(-(gLat * gLat));
          float neb = fbm3(d * 4.2);
          float neb2 = fbm3(d * 9.0 + vec3(3.1));
          vec3 col = vec3(0.008, 0.011, 0.022);
          col += gal * mix(vec3(0.06, 0.09, 0.20), vec3(0.22, 0.14, 0.28), neb) * (0.45 + 0.75 * neb2);

          // 2. Crisp procedural 3D starfield with blackbody star temperatures
          for (int layer = 0; layer < 2; layer++) {
            float scale = (layer == 0) ? 140.0 : 280.0;
            vec3 cell = floor(d * scale);
            vec3 frac = fract(d * scale) - 0.5;
            float rnd = hash31(cell + float(layer) * 71.3);
            if (rnd > 0.962) {
              vec3 jitter = vec3(
                hash31(cell + vec3(1.3, 4.1, 2.7)),
                hash31(cell + vec3(7.1, 2.9, 5.3)),
                hash31(cell + vec3(3.7, 8.3, 1.9))
              ) - 0.5;
              float dist = length(frac - jitter * 0.65);
              float star = exp(-dist * dist * 58.0);
              float temp = mix(3200.0, 22000.0, hash31(cell + vec3(9.2)));
              float mag = mix(0.6, 2.6, pow((rnd - 0.962) / 0.038, 1.8));
              col += blackbodyColor(temp) * star * mag;
            }
          }

          // 3. Live Spinning Kerr Black Hole + Relativistic Accretion Disk (seen right ahead through throat!)
          float cosK = dot(d, uKerrDir);
          if (cosK > 0.90) {
            vec3 kRight = normalize(cross(uKerrSpinAxis, uKerrDir));
            vec3 kUp = normalize(cross(uKerrDir, kRight));
            vec3 delta = d - uKerrDir * cosK;
            float kx = dot(delta, kRight);
            float ky = dot(delta, kUp);
            float kr = length(vec2(kx, ky));

            // D-shaped Kerr shadow (flattened on prograde left side kx < 0!)
            float shadowR = 0.044 * (1.0 + 0.14 * (kx / max(kr, 0.001)));
            // Equatorial accretion disk + Einstein-lensed upper/lower photon arches
            float dKy = ky / 0.011;
            float dKr = (kr - 0.052) / 0.011;
            float diskPlane = exp(-(dKy * dKy)) * smoothstep(0.040, 0.052, kr) * smoothstep(0.18, 0.065, kr);
            float lensedArch = exp(-(dKr * dKr)) * (0.45 + 0.55 * abs(ky) / max(kr, 0.001));
            // Doppler beaming asymmetry: approaching left side (kx < 0) bright blue-white, receding right side warm orange-red!
            float dopp = clamp(1.0 - kx * 7.2, 0.32, 2.25);
            vec3 diskCol = blackbodyColor(4600.0 * dopp) * pow(dopp, 2.2);
            float kAng = (abs(ky) + abs(kx) > 1e-5) ? atan(ky, kx) : 0.0;
            float swirl = 0.65 + 0.35 * sin(kAng * 3.0 + kr * 90.0 - uTime * 3.5);
            if (kr < shadowR) {
              col = vec3(0.0);
            } else {
              // Subtle photon ring glow
              float dPr = (kr - shadowR * 1.06) / 0.0045;
              float pRing = exp(-(dPr * dPr));
              col += vec3(1.0, 0.90, 0.72) * pRing * 1.65;
            }
            col += diskCol * (diskPlane * 1.9 + lensedArch * 1.25) * swirl;
          }

          // 4. Live 3-Body Star System (Blue Giant, Golden G-Star, Crimson Giant!)
          vec3 sDirs[3];
          sDirs[0] = uStarDir0;
          sDirs[1] = uStarDir1;
          sDirs[2] = uStarDir2;
          float sTemps[3];
          sTemps[0] = 16500.0;
          sTemps[1] = 5800.0;
          sTemps[2] = 3500.0;
          float sRads[3];
          sRads[0] = 0.030;
          sRads[1] = 0.024;
          sRads[2] = 0.032;
          for (int i = 0; i < 3; i++) {
            float ang = acos(clamp(dot(d, sDirs[i]), -1.0, 1.0));
            vec3 sCol = blackbodyColor(sTemps[i]);
            float disc = 1.0 - smoothstep(sRads[i] * 0.85, sRads[i] * 1.05, ang);
            float corona = exp(-ang / (sRads[i] * 2.4)) * 1.15;
            col += sCol * (disc * 3.2 + corona);
          }

          // 5. Live Merging Binary Black Holes (twin shadows + spiral GW plasma glow!)
          float cosB = dot(d, uBbhDir);
          if (cosB > 0.90) {
            vec3 bRight = normalize(cross(vec3(0.0, 1.0, 0.0), uBbhDir));
            vec3 bUp = normalize(cross(uBbhDir, bRight));
            vec3 delta = d - uBbhDir * cosB;
            vec2 bp = vec2(dot(delta, bRight), dot(delta, bUp));
            float sep = uBbhSepAng * (1.0 - uBbhMerged);
            vec2 off = vec2(cos(uBbhPhase), sin(uBbhPhase) * 0.55) * sep * 0.5;
            float r1 = length(bp - off);
            float r2 = length(bp + off);
            float hR = mix(0.022, 0.036, uBbhMerged);
            float dB1 = (r1 - hR * 1.18) / 0.008;
            float dB2 = (r2 - hR * 1.15) / 0.008;
            float ring1 = exp(-(dB1 * dB1));
            float ring2 = exp(-(dB2 * dB2));
            float bAng = (abs(bp.y) + abs(bp.x) > 1e-5) ? atan(bp.y, bp.x) : 0.0;
            float gwWave = 0.5 + 0.5 * sin(length(bp) * 140.0 - uTime * 8.0 + bAng * 2.0);
            col += vec3(0.45, 0.72, 1.0) * (ring1 + ring2 * (1.0 - uBbhMerged * 0.6)) * 1.25;
            col += vec3(0.55, 0.42, 1.0) * exp(-length(bp) * 18.0) * gwWave * 0.45;
            if (r1 < hR || (uBbhMerged < 0.5 && r2 < hR * 0.85)) {
              col *= 0.04;
            }
          }

          return col;
        }

        // Sample the Ocean Cave interior (Universe A) for strongly gravitationally lensed Einstein-ring rays!
        vec3 sampleOceanCaveEnvironment(vec3 dir) {
          vec3 d = normalize(dir);
          // Transform world direction into cave-local direction to show glowing tunnel mouth & crystal walls!
          float cy = cos(uPortalYaw);
          float sy = sin(uPortalYaw);
          vec3 ld = vec3(d.x * cy - d.z * sy, d.y, d.x * sy + d.z * cy);

          float rockN = fbm3(ld * 5.2);
          float strata = 0.5 + 0.5 * sin(ld.y * 14.0 + rockN * 4.0);
          vec3 basalt = mix(vec3(0.06, 0.11, 0.20), vec3(0.16, 0.24, 0.36), strata * 0.7 + rockN * 0.3);

          // Underwater turquoise glow below waterline & vaulted dark roof above
          float uwMask = smoothstep(0.28, -0.18, ld.y);
          vec3 poolGlow = vec3(0.07, 0.44, 0.62) * uwMask * (0.55 + 0.45 * rockN);

          // Glowing turquoise lagoon entrance tunnel along local +Z!
          float tunSpot = smoothstep(0.76, 0.97, dot(ld, normalize(vec3(0.0, -0.22, 1.0))));
          vec3 tunnelCol = vec3(0.24, 0.86, 0.98) * tunSpot * 1.4;

          // Cherenkov violet-cyan cave crystals dotting the walls!
          float cPat = pow(max(0.0, noise3(ld * 11.0 + vec3(0.0, 2.0, 0.0))), 5.0);
          vec3 crystalGlow = vec3(0.45, 0.68, 1.0) * cPat * 3.8;

          return basalt + poolGlow + tunnelCol + crystalGlow;
        }

        // Exact Morris-Thorne / Ellis-Bronnikov Geodesic RHS:
        //   dl/dlambda = p_l
        //   dp_l/dlambda = B^2 * l / (b0^2 + l^2)^2
        //   dphi/dlambda = B / (b0^2 + l^2)
        vec3 mtDeriv(vec3 state, float B, float b0sq) {
          float l = state.x;
          float pl = state.y;
          float r2 = b0sq + l * l;
          return vec3(pl, (B * B * l) / (r2 * r2), B / r2);
        }

        void main() {
          vec3 ro = cameraPosition - uWormholeCenter;
          vec3 rd = normalize(vWorldPos - cameraPosition);

          // Check ray-sphere intersection against bounding sphere (supports camera both outside AND inside!)
          float bProj = dot(ro, rd);
          float cProj = dot(ro, ro) - uBoundRadius * uBoundRadius;
          float disc = bProj * bProj - cProj;
          if (disc < 0.0) discard;

          float sqrtD = sqrt(disc);
          float tEnter = max(0.0, -bProj - sqrtD);
          float tExit = -bProj + sqrtD;
          if (tExit <= 0.0) discard;

          // Exact start point on (or inside) the wormhole influence sphere
          vec3 pStart = ro + rd * tEnter;
          float rStart = max(length(pStart), uThroatRadius + 0.005);

          // Construct exact orbital plane basis (e1 = radial outward, e2 = transverse along ray)
          vec3 e1 = pStart / rStart;
          float n_r = dot(rd, e1);
          vec3 perp = rd - e1 * n_r;
          float n_perp = length(perp);
          vec3 e2 = (n_perp > 1e-5) ? (perp / n_perp) : normalize(cross(e1, abs(e1.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0)));

          // Exact Morris-Thorne initial canonical state at observer/entry radius r(l0) = rStart
          float b0 = uThroatRadius;
          float b0sq = b0 * b0;
          float l0 = sqrt(max(1e-5, rStart * rStart - b0sq));
          float B = rStart * n_perp;      // Exact conserved impact parameter!
          float pl0 = n_r;                // Exact initial radial canonical momentum (unit null ray)

          // Integrate exact null geodesic with 4th-order Runge-Kutta (RK4)!
          vec3 state = vec3(l0, pl0, 0.0); // (l, p_l, phi)
          float lLimit = uBoundRadius * 2.2;
          const int STEPS = 56;
          for (int i = 0; i < STEPS; i++) {
            float rCur = sqrt(b0sq + state.x * state.x);
            // Adaptive affine step: finer near throat l ~ 0 for crisp Einstein photon-sphere rings!
            float h = clamp(0.14 * rCur, 0.10, 0.95);
            vec3 k1 = mtDeriv(state, B, b0sq);
            vec3 k2 = mtDeriv(state + 0.5 * h * k1, B, b0sq);
            vec3 k3 = mtDeriv(state + 0.5 * h * k2, B, b0sq);
            vec3 k4 = mtDeriv(state + h * k3, B, b0sq);
            state += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);

            if (abs(state.x) > lLimit) break;
          }

          float lEnd = state.x;
          float phiEnd = state.z;

          if (lEnd < 0.0) {
            // Ray PASSED THROUGH THE THROAT (l = 0) into Universe B (Relativistic Space Level!)
            // Outgoing unit vector in Universe B mapped smoothly to face Space Level -Z!
            vec3 outDirLocal = normalize(-cos(phiEnd) * e1 + sin(phiEnd) * e2);
            // Rotate so looking straight from cave tunnel (+Z -> -Z) looks directly toward Kerr Black Hole (-Z)!
            float cy = cos(uPortalYaw);
            float sy = sin(uPortalYaw);
            vec3 spaceDir = normalize(vec3(
              outDirLocal.x * cy - outDirLocal.z * sy,
              outDirLocal.y,
              outDirLocal.x * sy + outDirLocal.z * cy
            ));

            vec3 spaceCol = sampleSpaceUniverse(spaceDir);
            // Subtle Cherenkov spacetime-throat caustic shimmer right on the photon sphere edge (B -> b0-)!
            float throatEdge = smoothstep(0.84, 0.995, B / b0);
            spaceCol += vec3(0.42, 0.76, 1.0) * pow(throatEdge, 3.0) * 0.85;
            gl_FragColor = vec4(spaceCol, 1.0);
          } else {
            // Ray remained in Universe A (Ocean Cave) — deflected around photon sphere r = b_0!
            vec3 bentDir = normalize(cos(phiEnd) * e1 + sin(phiEnd) * e2);
            float deflect = acos(clamp(dot(rd, bentDir), -1.0, 1.0));

            // Seamless outer blend: where geodesic deflection approaches zero at outer bounding radius,
            // dissolve alpha cleanly so real 3D cave basalt shows with ZERO sphere edge seam!
            float outerDistFade = 1.0 - smoothstep(uBoundRadius * 0.62, uBoundRadius * 0.98, B);
            float lensAlpha = smoothstep(0.04, 0.34, deflect) * outerDistFade;
            if (lensAlpha < 0.008) discard;

            vec3 caveLensed = sampleOceanCaveEnvironment(bentDir);
            // Delicate Einstein photon-ring glint right outside B = b_0+!
            float dEr = (B - b0 * 1.02) / (b0 * 0.065);
            float einsteinRing = exp(-(dEr * dEr));
            caveLensed += vec3(0.62, 0.86, 1.0) * einsteinRing * 0.95;

            gl_FragColor = vec4(caveLensed, clamp(lensAlpha, 0.0, 1.0));
          }
        }
      `,
    });
  }

  /**
   * Pixel-smooth archipelago exterior + moody Cherenkov-lit volcanic cavern interior shader!
   */
  private createCaveMaterial(): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uSunDir: SharedOceanUniforms.uSunDir,
        uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
        uDeepFogColor: SharedOceanUniforms.uDeepFogColor,
        uSkyFogColor: SharedOceanUniforms.uSkyFogColor,
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
        uCausticsIntensity: SharedOceanUniforms.uCausticsIntensity,
        uPortalPulse: { value: 1.0 },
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
        uniform float uPortalPulse;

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

        float hash31(vec3 p) {
          p = fract(p * 0.1031);
          p += dot(p, p.yzx + 33.33);
          return fract((p.x + p.y) * p.z);
        }

        float noise3(vec3 p) {
          vec3 i = floor(p);
          vec3 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x),
                mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
            mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
                mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
            f.z
          );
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

        vec3 evalCaveLight(vec3 p, vec3 n, vec3 lp, vec3 col, float intensity, float radius) {
          vec3 toL = lp - p;
          float d = length(toL);
          float att = clamp(1.0 - d / radius, 0.0, 1.0);
          att = att * att;
          float ndl = max(dot(n, toL / max(d, 0.001)), 0.0);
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

          // Interior cavern + tunnel mask (100% submerged basalt cathedral below y = -1.6m!)
          float cavernDist = length(vec3(vLocalPos.x / 11.6, (vLocalPos.y + 8.3) / 7.2, (vLocalPos.z + 1.2) / 11.4));
          float inCavern = 1.0 - smoothstep(0.95, 1.25, cavernDist);
          float tunDist = length(vec2((vLocalPos.x + 0.4) / 6.6, (vLocalPos.y + 7.6) / 5.0));
          float inTunnel = (1.0 - smoothstep(0.84, 1.28, tunDist))
            * smoothstep(3.0, 6.8, vLocalPos.z)
            * smoothstep(-1.5, -3.5, vLocalPos.y);
          float interiorMask = clamp(max(inCavern, inTunnel), 0.0, 1.0);

          // Exterior BotW archipelago island shading
          float isLand = smoothstep(-0.25, 0.35, h);
          float depth = max(0.0, -h);
          float rip = sin(vWorldPos.x * 1.35 + vWorldPos.z * 0.85);
          vec3 Nuw = normalize(N + vec3(rip * 0.07, 0.0, rip * 0.05));

          vec3 sandCol = mix(vec3(0.76, 0.68, 0.47), vec3(0.30, 0.55, 0.56), smoothstep(4.5, 14.0, depth));
          sandCol = mix(sandCol, vec3(0.11, 0.25, 0.42), smoothstep(13.0, 23.0, depth));
          vec3 uwSlopeCol = mix(vec3(0.24, 0.38, 0.48), vec3(0.22, 0.52, 0.43), smoothstep(0.16, 0.38, slope + grain * 0.15));
          vec3 uwAlbedo = mix(sandCol, uwSlopeCol, smoothstep(0.12, 0.34, slope));

          vec3 beachCol = mix(vec3(0.66, 0.56, 0.38), vec3(0.92, 0.84, 0.61), smoothstep(0.05, 0.95, h));
          vec3 grassCol = mix(vec3(0.34, 0.69, 0.31), vec3(0.49, 0.78, 0.34), clamp(grain * 0.7 + fineGrain * 0.3, 0.0, 1.0));
          vec3 landTop = mix(beachCol, grassCol, smoothstep(1.35, 2.55, h + (grain - 0.5) * 0.25));
          vec3 rockCol = mix(vec3(0.54, 0.50, 0.46), vec3(0.70, 0.64, 0.56), sin(h * 2.1 + grain * 2.2) * 0.5 + 0.5);
          float rockMask = smoothstep(0.58, 0.82, slope) * smoothstep(1.85, 3.6, h);
          vec3 landAlbedo = mix(landTop, rockCol, rockMask);

          vec3 extAlbedo = mix(uwAlbedo, landAlbedo, isLand);
          vec3 Nuse = normalize(mix(Nuw, N, isLand));
          float ndl = dot(Nuse, L) * 0.5 + 0.5;
          float cel = smoothstep(0.32, 0.42, ndl) * 0.38 + smoothstep(0.68, 0.78, ndl) * 0.16 + 0.44;
          vec3 extCol = extAlbedo * cel;
          vec3 shadowMult = mix(vec3(0.70, 0.88, 1.16), vec3(0.84, 0.91, 1.02), isLand);
          extCol = mix(extCol * shadowMult, extCol, smoothstep(0.32, 0.58, ndl));

          if (h < 0.25) {
            float submerge = smoothstep(0.20, -0.35, h);
            vec2 cUV = vWorldPos.xz - L.xz * (h / max(L.y, 0.25));
            float c1 = caustics(cUV, uTime);
            float c2 = caustics(cUV * 1.48 + vec2(4.2, -1.9), uTime * 1.16);
            float cVal = (c1 * 0.70 + c2 * 0.42) * submerge * exp(-depth * 0.055) * smoothstep(0.2, 0.85, Nuse.y) * uCausticsIntensity;
            extCol += vec3(0.46, 0.90, 0.96) * cVal * 0.54;
          }

          // Interior deep-basalt cosmic cavern shading lit by the Morris-Thorne wormhole & Cherenkov crystals!
          vec3 intCol = extCol;
          if (interiorMask > 0.005) {
            vec3 rp = vLocalPos;
            float nM = fbm3(rp * 0.38);
            float nD = noise3(rp * 2.6 + vec3(nM * 1.4));
            float strataL = smoothstep(0.24, 0.76, sin(rp.y * 2.9 + nM * 4.6) * 0.5 + 0.5);
            vec3 caveAlbedo = mix(vec3(0.16, 0.20, 0.30), vec3(0.34, 0.36, 0.44), strataL * 0.6 + nM * 0.4);
            caveAlbedo += (nD - 0.5) * 0.10;

            vec3 cLight = vec3(0.09, 0.13, 0.24);
            cLight += evalCaveLight(rp, LN, vec3(0.0, -8.2, -1.2), vec3(0.55, 0.78, 1.0), 1.65 * uPortalPulse, 24.0);
            cLight += evalCaveLight(rp, LN, vec3(0.0, -3.5, -1.2), vec3(0.75, 0.62, 1.0), 0.95 * uPortalPulse, 20.0);
            cLight += evalCaveLight(rp, LN, vec3(-0.4, -8.4, 18.5), vec3(0.48, 0.72, 1.0), 1.25 * uPortalPulse, 24.0);
            cLight += evalCaveLight(rp, LN, vec3(-0.8, -8.4, 11.0), vec3(0.36, 0.88, 1.0), 1.05 * uPortalPulse, 19.0);
            intCol = caveAlbedo * cLight;

            if (h < 0.5) {
              float c1 = caustics(vWorldPos.xz * 0.9 + vec2(rp.y * 0.22), uTime);
              intCol += vec3(0.38, 0.72, 1.0) * c1 * smoothstep(0.5, -0.3, h) * 0.25 * uCausticsIntensity;
            }
          }

          vec3 col = mix(extCol, intCol, interiorMask);

          // Dual-regime fog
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

  private findExteriorSurfaceY(lx: number, lz: number): number {
    for (let y = 16.0; y >= 1.0; y -= 0.08) {
      if (evalWormholeCaveSdf(lx, y, lz) <= 0) return y;
    }
    return 8.0;
  }

  public async load(loader: GLTFLoader): Promise<void> {
    const [caveGltf, palmAGltf, sakuraGltf, lanternGltf] = await Promise.all([
      loader.loadAsync('/models/wormhole_cave.glb'),
      loader.loadAsync('/models/palm_tree_a.glb'),
      loader.loadAsync('/models/sakura_tree.glb'),
      loader.loadAsync('/models/stone_lantern.glb'),
    ]);

    const caveScene = caveGltf.scene;
    stylizeModelBotW(caveScene, {
      outlineThickness: 0.0,
      rimStrength: 0.32,
      causticsScale: 0.50,
      castShadow: false,
      receiveShadow: true,
    });

    this.caveMat = this.createCaveMaterial();
    caveScene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        const m = mesh.material as THREE.Material;
        if (m && m.name === 'wormhole_cave_rock') {
          mesh.material = this.caveMat!;
        }
      }
    });
    this.group.add(caveScene);

    // Crown exterior island summit with palms, sakura & lantern matching the archipelago
    const placeSummit = (template: THREE.Object3D, lx: number, lz: number, rotY: number, scale: number, yOff: number) => {
      const clone = template.clone(true);
      stylizeModelBotW(clone, { outlineThickness: 0.02, rimStrength: 0.56, causticsScale: 0.0 });
      clone.position.set(lx, this.findExteriorSurfaceY(lx, lz) + yOff, lz);
      clone.rotation.y = rotY;
      clone.scale.setScalar(scale);
      this.group.add(clone);
    };

    placeSummit(sakuraGltf.scene, 1.5, -2.5, 1.2, 1.08, -0.35);
    placeSummit(palmAGltf.scene, -8.0, 2.0, -0.6, 1.02, -0.35);
    placeSummit(palmAGltf.scene, 8.2, 1.5, 2.1, 0.98, -0.35);
    placeSummit(lanternGltf.scene, -2.8, 5.5, 0.3, 0.95, -0.10);
  }

  public update(dt: number, time: number, physics: RelativisticPhysicsEngine, yukiPos?: THREE.Vector3): void {
    this.lockBounceCooldown = Math.max(0, this.lockBounceCooldown - dt);

    // Trigger natural discovery when Yuki swims close enough to inspect the glowing sealed archway!
    if (!this.sealDiscovered && !this.sealUnlocked && yukiPos) {
      if (yukiPos.distanceTo(this.tunnelMouthWorldPos) < 12.5) {
        this.markSealDiscovered();
      }
    }

    // If Yuki carries DGX Spark's ML-KEM Lattice Crypto Keys and approaches the archway, verify & dissolve the seal!
    if (this.hasLatticeKey && !this.sealUnlocked && yukiPos) {
      if (yukiPos.distanceTo(this.tunnelMouthWorldPos) < 16.5) {
        this.sealUnlocked = true;
        this.entranceBeaconLight.color.set('#58e8ff');
        this.onSealUnlocked?.();
      }
    }

    if (this.sealUnlocked && this.sealDissolve < 1.0) {
      this.sealDissolve = Math.min(1.0, this.sealDissolve + dt * 0.72);
      this.sealMat.uniforms.uDissolve.value = this.sealDissolve;
      if (this.sealDissolve >= 1.0) {
        this.sealMesh.visible = false;
      }
    }

    const pulse = 0.92 + 0.14 * Math.sin(time * 1.9);
    this.throatLight.intensity = 3.2 * pulse;
    this.entranceBeaconLight.intensity = 3.2 * pulse;
    this.tunnelLight.intensity = 2.3 * pulse;
    if (this.caveMat) {
      this.caveMat.uniforms.uPortalPulse.value = pulse;
    }

    // Sync LIVE Space Level astrophysics right into the Morris-Thorne wormhole throat shader!
    const whOrigin = physics.wormhole.center;
    const u = this.wormholeMat.uniforms;
    u.uKerrDir.value.copy(physics.kerr.center).sub(whOrigin).normalize();
    u.uKerrSpinAxis.value.copy(physics.kerr.spinAxis);

    const toBbh = physics.bbh.center.clone().sub(whOrigin);
    const bbhDist = Math.max(toBbh.length(), 1.0);
    u.uBbhDir.value.copy(toBbh).divideScalar(bbhDist);
    u.uBbhSepAng.value = Math.min(0.16, physics.bbh.separation / bbhDist);
    u.uBbhPhase.value = physics.bbh.orbitalPhase;
    u.uBbhMerged.value = physics.bbh.merged ? 1.0 : 0.0;

    u.uStarDir0.value.copy(physics.stars[0].pos).sub(whOrigin).normalize();
    u.uStarDir1.value.copy(physics.stars[1].pos).sub(whOrigin).normalize();
    u.uStarDir2.value.copy(physics.stars[2].pos).sub(whOrigin).normalize();
  }

  public worldToLocal(x: number, z: number): { lx: number; lz: number } {
    const dx = x - WORMHOLE_CAVE_X;
    const dz = z - WORMHOLE_CAVE_Z;
    return {
      lx: dx * this.cosYaw - dz * this.sinYaw,
      lz: dx * this.sinYaw + dz * this.cosYaw,
    };
  }

  public localToWorld(lx: number, lz: number): { x: number; z: number } {
    return {
      x: WORMHOLE_CAVE_X + lx * this.cosYaw + lz * this.sinYaw,
      z: WORMHOLE_CAVE_Z - lx * this.sinYaw + lz * this.cosYaw,
    };
  }

  public isInsideCave(pos: THREE.Vector3): boolean {
    const { lx, lz } = this.worldToLocal(pos.x, pos.z);
    return Math.hypot(lx, lz + 1.2) < 12.0 && pos.y > -16.0 && pos.y < -0.5;
  }

  /**
   * True when Yuki reaches the Morris-Thorne wormhole throat l = 0!
   */
  public isTouchingThroat(pos: THREE.Vector3): boolean {
    return pos.distanceTo(this.wormholeWorldPos) <= this.throatRadius + 0.35;
  }

  /**
   * Safe return spawn position inside the cave facing away from the wormhole toward the open tunnel!
   */
  public getExitSpawnPose(): { pos: THREE.Vector3; yaw: number } {
    const w = this.localToWorld(0.0, 5.2);
    return {
      pos: new THREE.Vector3(w.x, -8.2, w.z),
      yaw: WORMHOLE_CAVE_YAW, // Facing +Z out toward the lagoon!
    };
  }

  public resolveYukiCollision(pos: THREE.Vector3, vel: THREE.Vector3): void {
    const dx = pos.x - WORMHOLE_CAVE_X;
    const dz = pos.z - WORMHOLE_CAVE_Z;
    if (dx * dx + dz * dz > 27.5 * 27.5 || pos.y > 16.5 || pos.y < -30.0) return;

    let { lx, lz } = this.worldToLocal(pos.x, pos.z);
    let ly = pos.y;
    const margin = 0.92;
    let moved = false;

    for (let iter = 0; iter < 2; iter++) {
      const d = evalWormholeCaveSdf(lx, ly, lz);
      if (d >= margin) break;

      const eps = 0.18;
      const gx = evalWormholeCaveSdf(lx + eps, ly, lz) - evalWormholeCaveSdf(lx - eps, ly, lz);
      const gy = evalWormholeCaveSdf(lx, ly + eps, lz) - evalWormholeCaveSdf(lx, ly - eps, lz);
      const gz = evalWormholeCaveSdf(lx, ly, lz + eps) - evalWormholeCaveSdf(lx, ly, lz - eps);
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

    if (moved) {
      const w = this.localToWorld(lx, lz);
      pos.x = w.x;
      pos.y = ly;
      pos.z = w.z;
    }

    // Post-Quantum Lattice Cryptographic Barrier collision:
    // Blocks entrance into the tunnel until Yuki gets the lattice keys from DGX Spark!
    if (!this.sealUnlocked) {
      const cur = this.worldToLocal(pos.x, pos.z);
      if (Math.abs(cur.lx + 0.45) < 6.8 && pos.y < -1.5 && pos.y > -14.5 && cur.lz < 18.9 && cur.lz > 12.0) {
        const w = this.localToWorld(cur.lx, 19.05);
        pos.x = w.x;
        pos.z = w.z;
        // Gently bounce Yuki outward along tunnel normal (+Z local)
        const wnx = this.sinYaw;
        const wnz = this.cosYaw;
        const vn = vel.x * wnx + vel.z * wnz;
        if (vn < 0) {
          vel.x -= wnx * vn * 1.35;
          vel.z -= wnz * vn * 1.35;
        }
        vel.x += wnx * 2.2;
        vel.z += wnz * 2.2;
        if (this.lockBounceCooldown <= 0) {
          this.lockBounceCooldown = 3.2;
          const wasNew = !this.sealDiscovered;
          this.markSealDiscovered();
          if (!wasNew) {
            this.onBlockedBySeal?.();
          }
        }
      }
    }
  }

  public resolveNpcCollision(pos: THREE.Vector3): void {
    const dx = pos.x - WORMHOLE_CAVE_X;
    const dz = pos.z - WORMHOLE_CAVE_Z;
    const r = Math.hypot(dx, dz);
    const minOuterR = 25.5;
    if (r < minOuterR && r > 1e-4) {
      pos.x = WORMHOLE_CAVE_X + (dx / r) * minOuterR;
      pos.z = WORMHOLE_CAVE_Z + (dz / r) * minOuterR;
    }
  }

  public clampCamera(yukiPos: THREE.Vector3, camPos: THREE.Vector3): void {
    const dxY = yukiPos.x - WORMHOLE_CAVE_X;
    const dzY = yukiPos.z - WORMHOLE_CAVE_Z;
    const dxC = camPos.x - WORMHOLE_CAVE_X;
    const dzC = camPos.z - WORMHOLE_CAVE_Z;
    if (dxY * dxY + dzY * dzY > 35 * 35 && dxC * dxC + dzC * dzC > 29 * 29) return;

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
      if (evalWormholeCaveSdf(sx, sy, sz) < margin) {
        bestT = Math.max(0.18, (i - 1) / steps);
        break;
      }
    }

    let clx = a.lx + (b.lx - a.lx) * bestT;
    let cly = ay + (by - ay) * bestT;
    let clz = a.lz + (b.lz - a.lz) * bestT;

    const dFinal = evalWormholeCaveSdf(clx, cly, clz);
    if (dFinal < margin) {
      const eps = 0.16;
      const gx = evalWormholeCaveSdf(clx + eps, cly, clz) - evalWormholeCaveSdf(clx - eps, cly, clz);
      const gy = evalWormholeCaveSdf(clx, cly + eps, clz) - evalWormholeCaveSdf(clx, cly - eps, clz);
      const gz = evalWormholeCaveSdf(clx, cly, clz + eps) - evalWormholeCaveSdf(clx, cly, clz - eps);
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
