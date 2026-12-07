import * as THREE from 'three';

/** Speed of light in simulation coordinate units / second (Outer Wilds interstellar scale). */
export const C_LIGHT = 300.0;
export const C_SQ = C_LIGHT * C_LIGHT;

export interface StarBody {
  name: string;
  spectralClass: string;
  massG: number;      // Gravitational radius GM/c^2 (geometric mass)
  radius: number;     // Photosphere visual radius
  tempK: number;      // Rest-frame Planck blackbody temperature (K)
  baseFreqHz: number; // Rest-frame radio/plasma harmonic frequency (Hz)
  pos: THREE.Vector3; // World coordinate position
  vel: THREE.Vector3; // World coordinate 3-velocity
  acc: THREE.Vector3; // Current 1PN EIH acceleration
}

export interface KerrBlackHoleState {
  center: THREE.Vector3;
  massG: number;         // M = GM/c^2
  spinDimless: number;   // a_* = a / M in (-1, 1)
  a: number;             // a = a_* * M
  rHorizon: number;      // r_+ = M + sqrt(M^2 - a^2)
  rErgosphereEq: number; // 2 M at equator
  rIsco: number;         // Prograde ISCO radius (Bardeen-Press-Teukolsky 1972)
  diskOuterR: number;
  spinAxis: THREE.Vector3;
  /** Orthonormal 3x3 basis with local +Y = spinAxis (rows are local X, Y, Z in world space). */
  basisMatrix: THREE.Matrix3;
}

export type BbhPhase = 'inspiral' | 'chirp' | 'merger' | 'ringdown';

export interface BbhHistorySample {
  t: number;
  separation: number;
  orbitalPhase: number;
  omega: number;
  merged: boolean;
  timeSinceMerger: number;
  gwAmp: number;
  gwFreq: number;
}

export interface BinaryBlackHoleState {
  center: THREE.Vector3;
  m1: number;
  m2: number;
  totalMass: number;
  eta: number;           // Symmetric mass ratio m1*m2 / M^2
  remnantMass: number;   // M_f after ~4.8% radiated GW energy
  remnantSpin: number;   // a_{*,f} ~ 0.686
  separation: number;
  initialSeparation: number;
  mergeRadius: number;
  orbitalPhase: number;
  omega: number;         // Coordinate orbital angular velocity (rad/s)
  phase: BbhPhase;
  merged: boolean;
  timeSinceMerger: number;
  cycleDuration: number;
  pos1: THREE.Vector3;
  pos2: THREE.Vector3;
  vel1: THREE.Vector3;
  vel2: THREE.Vector3;
  orbitNormal: THREE.Vector3;
  basisMatrix: THREE.Matrix3;
  qnmOmega: number;      // Fundamental l=2,m=2 Kerr QNM angular frequency
  qnmTau: number;        // QNM damping time
  qnmDeform: number;     // Current damped quadrupole horizon oscillation amplitude
  gwFreqHz: number;      // Instantaneous gravitational-wave frequency (2 * f_orb or QNM)
  gwStrainScale: number; // Dimensionless peak strain at unit distance
}

export interface WormholePortalState {
  center: THREE.Vector3;
  throatRadius: number; // b_0 in Morris-Thorne metric r(l) = sqrt(b_0^2 + l^2)
  boundingRadius: number;
}

/**
 * State of a monumental Zima Blue ceramic tile following a provably non-falling
 * General Relativistic timelike geodesic (Kerr circular geodesic or Holman-Wiegert
 * stable circumbinary geodesic) with parallel-transported geodesic precession & proper clock!
 */
export interface ZimaTileGeodesicState {
  id: 'kerr' | 'bbh';
  orbitCenter: THREE.Vector3;
  orbitRadius: number;
  orbitNormal: THREE.Vector3;
  orbitBasis: THREE.Matrix3;
  orbitalPhase: number;
  omega: number;             // Exact GR geodesic angular velocity d(phi)/dt
  precessionAngle: number;   // Cumulative de Sitter + Lense-Thirring geodesic spin precession
  halfSize: number;
  properTime: number;        // Tile's own proper clock tau = int (alpha / gamma) dt (drives cleaner bot!)
  lapseAlpha: number;        // Local gravitational lapse sqrt(-g_00) at tile center
  pos: THREE.Vector3;        // Current world coordinate center
  vel: THREE.Vector3;        // Current world coordinate 3-velocity along geodesic
  normal: THREE.Vector3;     // Unit face normal (facing inward/tangentially with geodesic precession)
  right: THREE.Vector3;      // Unit local +X axis along tile face
  up: THREE.Vector3;         // Unit local +Y axis along tile face
}

export interface ObserverRelativityMetrics {
  betaVec: THREE.Vector3;     // v / c
  beta: number;               // |v| / c in [0, 0.996]
  gamma: number;              // 1 / sqrt(1 - beta^2)
  lapseAlpha: number;         // sqrt(-g_00) local gravitational lapse
  gravRedshiftZ: number;      // 1/alpha - 1
  timeDilationRate: number;   // dt / dtau = gamma / alpha
  properTime: number;         // Yuki's onboard clock tau (seconds)
  coordTime: number;          // Distant asymptotic coordinate time t (seconds)
  kretschmann: number;        // Approximate Kretschmann curvature scalar K = R_{abcd} R^{abcd}
  inErgosphere: boolean;      // Inside Kerr black hole ergosphere
  frameDragSpeed: number;     // Local Lense-Thirring frame dragging v_drag / c
  gwStrainPlus: number;       // Retarded h_+ at Yuki's location
  gwStrainCross: number;      // Retarded h_x at Yuki's location
  gwRetardedFreqHz: number;   // Retarded GW frequency arriving at Yuki
  gwRetardedPhase2: number;   // Retarded 2*orbitalPhase arriving at Yuki at t_ret = t - r/c
  gwDopplerFactor: number;    // Exact SR+GR Doppler factor from BBH to Yuki
  nearHorizonWarning: boolean;
  crossedHorizon: boolean;
}

/**
 * Exact Bardeen-Press-Teukolsky (1972) prograde ISCO radius for a Kerr black hole.
 */
export function computeKerrProgradeISCO(M: number, aStar: number): number {
  const a = Math.max(-0.9999, Math.min(0.9999, aStar));
  const oneMinusA2 = Math.max(1e-8, 1.0 - a * a);
  const z1 = 1.0 + Math.cbrt(oneMinusA2) * (Math.cbrt(1.0 + a) + Math.cbrt(1.0 - a));
  const z2 = Math.sqrt(3.0 * a * a + z1 * z1);
  return M * (3.0 + z2 - Math.sqrt(Math.max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2))));
}

/**
 * Build orthonormal basis matrix whose local +Y axis equals `upAxis`.
 */
export function buildBasisFromUp(upAxis: THREE.Vector3): THREE.Matrix3 {
  const y = upAxis.clone().normalize();
  const ref = Math.abs(y.y) < 0.92 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const x = new THREE.Vector3().crossVectors(ref, y).normalize();
  const z = new THREE.Vector3().crossVectors(x, y).normalize();
  const m = new THREE.Matrix3();
  // Rows = local X, Y, Z -> transforms world delta -> local coords via m.applyToVector3
  m.set(x.x, x.y, x.z, y.x, y.y, y.z, z.x, z.y, z.z);
  return m;
}
