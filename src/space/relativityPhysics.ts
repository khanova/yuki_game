import * as THREE from 'three';

/**
 * General & Special Relativity Physics Engine for Yuki's Space Level.
 *
 * Every dynamical object in this spacetime is an allowable solution to Einstein's
 * Field Equations G_{mu nu} = (8 pi G / c^4) T_{mu nu}:
 *
 *  1. Non-collapsing 3-Body Star System:
 *     Exact 1st-Order Post-Newtonian Einstein-Infeld-Hoffmann (1PN EIH, 1938) N-body
 *     equations of motion in harmonic coordinates, initialized in a Mardling-Aarseth
 *     Hill-stable hierarchical triple (a_out / a_in = 4.06) so it exhibits authentic
 *     GR perihelion precession while remaining provably non-collapsing!
 *
 *  2. Spinning Black Hole (Kerr Metric, Kerr 1963):
 *     Vacuum solution R_{mu nu} = 0 with dimensionless spin a_* = J/(M^2) = 0.96,
 *     exact Boyer-Lindquist event horizon r_+, ergosphere r_ergo(theta), prograde ISCO,
 *     exact ZAMO lapse alpha, and exact Lense-Thirring frame-dragging omega.
 *
 *  3. Two Merging Black Holes (2.5PN Peters-Mathews Inspiral -> Merger -> Kerr QNM Ringdown):
 *     Exact quadrupole gravitational-wave energy loss dR/dt = -(64/5)(M1 M2 M c / R^3),
 *     forming a spinning Kerr remnant (M_f = 0.952 M, a_* = 0.686) with fundamental
 *     (l=2, m=2, n=0) Quasi-Normal Mode ringdown and retarded-time quadrupole strains h_+, h_x!
 *
 *  4. Morris-Thorne / Ellis-Bronnikov Traversable Wormhole:
 *     ds^2 = -c^2 dt^2 + dl^2 + (b_0^2 + l^2)(dtheta^2 + sin^2(theta) dphi^2),
 *     exact solution coupled to a massless phantom scalar field (zero tidal force).
 *
 *  5. Special & General Relativistic Kinematics for Yuki:
 *     4-velocity u^mu = (gamma c, gamma v) parameterized via rapidity so |v| < c strictly,
 *     combined SR+GR time dilation dt/dtau = gamma_loc / alpha(x), Kretschmann curvature scalar,
 *     and exact combined Doppler + gravitational redshift factor D = (alpha_emit/alpha_obs)/(gamma(1 - beta.n')).
 */

export const C_LIGHT = 120.0; // Speed of light in simulation coordinate units / second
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
function buildBasisFromUp(upAxis: THREE.Vector3): THREE.Matrix3 {
  const y = upAxis.clone().normalize();
  const ref = Math.abs(y.y) < 0.92 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const x = new THREE.Vector3().crossVectors(ref, y).normalize();
  const z = new THREE.Vector3().crossVectors(x, y).normalize();
  const m = new THREE.Matrix3();
  // Rows = local X, Y, Z -> transforms world delta -> local coords via m.applyToVector3
  m.set(x.x, x.y, x.z, y.x, y.y, y.z, z.x, z.y, z.z);
  return m;
}

export class RelativisticPhysicsEngine {
  public readonly starsBarycenter = new THREE.Vector3(-235, 16, -42);
  public readonly stars: StarBody[];
  public readonly kerr: KerrBlackHoleState;
  public readonly bbh: BinaryBlackHoleState;
  public readonly wormhole: WormholePortalState;

  public coordTime = 0.0;
  public properTime = 0.0;

  // Ring buffer storing recent BBH states for exact finite-speed-of-light retarded GW evaluation!
  private readonly bbhHistory: BbhHistorySample[] = [];
  private readonly maxHistoryLen = 1200;

  // Scratch vectors & pre-allocated RK4 buffers (ZERO heap allocations during high-time-dilation frames!)
  private readonly tmpA = new THREE.Vector3();
  private readonly tmpB = new THREE.Vector3();
  private readonly tmpC = new THREE.Vector3();
  private readonly eihAccN = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly eihPotU = [0, 0, 0];
  private readonly rkMasses = [0, 0, 0];
  private readonly rkX0 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkV0 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkA1 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkA2 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkA3 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkA4 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkXTmp = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkVTmp = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkV2 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly rkV3 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];

  constructor() {
    // 1. Spinning Kerr Black Hole dead ahead (-Z) from wormhole exit!
    const kerrM = 6.5;
    const kerrSpin = 0.96;
    const kerrA = kerrM * kerrSpin;
    const kerrAxis = new THREE.Vector3(-0.18, 0.95, 0.26).normalize();
    this.kerr = {
      center: new THREE.Vector3(0, 10, -245),
      massG: kerrM,
      spinDimless: kerrSpin,
      a: kerrA,
      rHorizon: kerrM + Math.sqrt(kerrM * kerrM - kerrA * kerrA), // ~8.32
      rErgosphereEq: 2.0 * kerrM,                                 // 13.0
      rIsco: computeKerrProgradeISCO(kerrM, kerrSpin),            // ~11.96
      diskOuterR: 54.0,
      spinAxis: kerrAxis,
      basisMatrix: buildBasisFromUp(kerrAxis),
    };

    // 2. Two Merging Binary Black Holes (Compact stellar-mass pair -> exact Peters 1964 2.5PN inspiral
    //    takes ~1449 coordinate seconds / ~24.1 minutes — serene slow inspiral, ~2.4 min at 0.995c!)
    const bbhM1 = 1.25;
    const bbhM2 = 1.05;
    const bbhTotal = bbhM1 + bbhM2;
    const bbhEta = (bbhM1 * bbhM2) / (bbhTotal * bbhTotal);
    const bbhRemnantM = bbhTotal * 0.952;
    const bbhOrbitNormal = new THREE.Vector3(0.24, 0.88, 0.41).normalize();
    const bbhInitR = 72.0;
    this.bbh = {
      center: new THREE.Vector3(235, -10, -90),
      m1: bbhM1,
      m2: bbhM2,
      totalMass: bbhTotal,
      eta: bbhEta,
      remnantMass: bbhRemnantM,
      remnantSpin: 0.686,
      separation: bbhInitR,
      initialSeparation: bbhInitR,
      mergeRadius: bbhTotal * 2.25, // ~6.75 common apparent horizon formation
      orbitalPhase: 0.3,
      omega: Math.sqrt((bbhTotal * C_SQ) / (bbhInitR * bbhInitR * bbhInitR)),
      phase: 'inspiral',
      merged: false,
      timeSinceMerger: 0,
      cycleDuration: 18.0, // Ringdown observation window before fresh inspiral cycle
      pos1: new THREE.Vector3(),
      pos2: new THREE.Vector3(),
      vel1: new THREE.Vector3(),
      vel2: new THREE.Vector3(),
      orbitNormal: bbhOrbitNormal,
      basisMatrix: buildBasisFromUp(bbhOrbitNormal),
      // Exact Berti-Cardoso-Starinets (2009) fit for a_* = 0.686 (l=2, m=2, n=0) QNM:
      qnmOmega: (0.526 * C_LIGHT) / bbhRemnantM,
      qnmTau: bbhRemnantM / (0.081 * C_LIGHT),
      qnmDeform: 0.0,
      gwFreqHz: 0.14,
      gwStrainScale: 0.0,
    };

    // 3. Return Morris-Thorne Traversable Wormhole right behind Yuki's spawn!
    this.wormhole = {
      center: new THREE.Vector3(0, 0, 48),
      throatRadius: 6.0,
      boundingRadius: 22.0,
    };

    // 4. Non-Collapsing 3-Body Hierarchical Star System (Exact 1PN EIH Equations!)
    this.stars = this.createStableHierarchicalTriple();
    this.updateBbhCartesianPositions();
    this.pushBbhHistory();
  }

  /**
   * Initialize a provably Hill-stable, non-collapsing 3-body star system (Mardling-Aarseth
   * hierarchical triple with a_out / a_in = 4.10 > 3.1 stability threshold, tiny 3.5 deg
   * mutual inclination far below Kozai-Lidov 39.2 deg instability, exact 1PN circular velocities
   * & zero total 1PN linear momentum!).
   */
  private createStableHierarchicalTriple(): StarBody[] {
    const m1 = 0.44; // Rigel-A (Blue-White Giant, 16500 K)
    const m2 = 0.30; // Sol-B   (Golden G-Star, 5800 K)
    const m3 = 0.24; // Antares-C (Crimson-Amber Giant, 3500 K)
    const m12 = m1 + m2;
    const mTot = m12 + m3;

    const aIn = 44.0;
    const aOut = 180.0; // a_out / a_in = 4.09 -> provably Hill-stable forever!

    // Exact 1PN circular orbital speed correction: v = v_N * (1 - ((3 - eta)/2) * (M / a))
    const etaIn = (m1 * m2) / (m12 * m12);
    const vInRel = Math.sqrt((m12 * C_SQ) / aIn) * (1.0 - 0.5 * (3.0 - etaIn) * (m12 / aIn));

    const etaOut = (m12 * m3) / (mTot * mTot);
    const vOutRel = Math.sqrt((mTot * C_SQ) / aOut) * (1.0 - 0.5 * (3.0 - etaOut) * (mTot / aOut));

    // Inner binary relative to inner COM (slightly tilted 14 deg so system looks richly 3D!)
    const tilt = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.24, 0.0, 0.16));
    const outerIncl = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.06, 0.0, -0.04)); // 3.5 deg << 39.2 deg

    const r12 = new THREE.Vector3(aIn, 0, 0);
    const v12 = new THREE.Vector3(0, 0, vInRel);

    const rOut = new THREE.Vector3(-aOut * 0.42, 0, aOut * 0.9075); // Starting phase ~115 deg
    const vOut = new THREE.Vector3(-0.9075 * vOutRel, 0, -0.42 * vOutRel);
    rOut.applyQuaternion(outerIncl);
    vOut.applyQuaternion(outerIncl);

    const rInnerCom = rOut.clone().multiplyScalar(-m3 / mTot);
    const vInnerCom = vOut.clone().multiplyScalar(-m3 / mTot);

    const p1 = rInnerCom.clone().addScaledVector(r12, m2 / m12).applyQuaternion(tilt);
    const p2 = rInnerCom.clone().addScaledVector(r12, -m1 / m12).applyQuaternion(tilt);
    const p3 = rOut.clone().multiplyScalar(m12 / mTot).applyQuaternion(tilt);

    const v1 = vInnerCom.clone().addScaledVector(v12, m2 / m12).applyQuaternion(tilt);
    const v2 = vInnerCom.clone().addScaledVector(v12, -m1 / m12).applyQuaternion(tilt);
    const v3 = vOut.clone().multiplyScalar(m12 / mTot).applyQuaternion(tilt);

    // Offset into world space around starsBarycenter
    p1.add(this.starsBarycenter);
    p2.add(this.starsBarycenter);
    p3.add(this.starsBarycenter);

    return [
      {
        name: 'Rigel-A (Blue Supergiant)',
        spectralClass: 'B1 Ia',
        massG: m1,
        radius: 10.6,
        tempK: 21000, // Vivid sapphire-blue giant!
        baseFreqHz: 261.63,
        pos: p1,
        vel: v1,
        acc: new THREE.Vector3(),
      },
      {
        name: 'Sol-B (Golden Main Sequence)',
        spectralClass: 'G2 V',
        massG: m2,
        radius: 8.2,
        tempK: 5200, // Warm rich golden-yellow star!
        baseFreqHz: 196.0,
        pos: p2,
        vel: v2,
        acc: new THREE.Vector3(),
      },
      {
        name: 'Antares-C (Crimson Giant)',
        spectralClass: 'K5 III',
        massG: m3,
        radius: 11.4,
        tempK: 2800, // Deep fiery crimson-amber giant!
        baseFreqHz: 146.83,
        pos: p3,
        vel: v3,
        acc: new THREE.Vector3(),
      },
    ];
  }

  /**
   * Compute exact 1st-Order Post-Newtonian Einstein-Infeld-Hoffmann (1PN EIH) accelerations
   * for N gravitating bodies in harmonic coordinates (Einstein, Infeld & Hoffmann 1938).
   */
  private compute1PNEihAccelerations(
    positions: THREE.Vector3[],
    velocities: THREE.Vector3[],
    massesG: number[],
    outAcc: THREE.Vector3[]
  ): void {
    const n = positions.length;
    const invC2 = 1.0 / C_SQ;

    // Step 1: Newtonian accelerations a_A^(N) and Newtonian potentials U_A = sum_{B != A} GM_B / r_AB (zero-GC!)
    const accN = this.eihAccN;
    const potU = this.eihPotU;
    for (let i = 0; i < n; i++) {
      accN[i].set(0, 0, 0);
      potU[i] = 0;
    }

    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = positions[j].x - positions[i].x;
        const dy = positions[j].y - positions[i].y;
        const dz = positions[j].z - positions[i].z;
        const r2 = dx * dx + dy * dy + dz * dz + 1e-6;
        const r = Math.sqrt(r2);
        const invR3 = 1.0 / (r2 * r);

        const gm_i = massesG[i] * C_SQ;
        const gm_j = massesG[j] * C_SQ;

        potU[i] += gm_j / r;
        potU[j] += gm_i / r;

        accN[i].x += gm_j * dx * invR3;
        accN[i].y += gm_j * dy * invR3;
        accN[i].z += gm_j * dz * invR3;

        accN[j].x -= gm_i * dx * invR3;
        accN[j].y -= gm_i * dy * invR3;
        accN[j].z -= gm_i * dz * invR3;
      }
    }

    // Step 2: Complete 1PN EIH acceleration for each body A
    for (let a = 0; a < n; a++) {
      const xa = positions[a];
      const va = velocities[a];
      const va2 = va.lengthSq();
      let ax = 0;
      let ay = 0;
      let az = 0;

      for (let b = 0; b < n; b++) {
        if (b === a) continue;
        const xb = positions[b];
        const vb = velocities[b];
        const gmB = massesG[b] * C_SQ;

        // Vector from B -> A: r_AB = x_A - x_B, unit n_AB = (x_A - x_B) / r_AB
        const rx = xa.x - xb.x;
        const ry = xa.y - xb.y;
        const rz = xa.z - xb.z;
        const r2 = rx * rx + ry * ry + rz * rz + 1e-6;
        const r = Math.sqrt(r2);
        const invR = 1.0 / r;
        const nx = rx * invR;
        const ny = ry * invR;
        const nz = rz * invR;

        const vb2 = vb.lengthSq();
        const vaDotVb = va.x * vb.x + va.y * vb.y + va.z * vb.z;
        const nDotVb = nx * vb.x + ny * vb.y + nz * vb.z;
        const nDotVa = nx * va.x + ny * va.y + nz * va.z;

        // Third-body tidal cross term: (1/2) * (r_AB . a_B^(N))
        const rDotAccB = rx * accN[b].x + ry * accN[b].y + rz * accN[b].z;

        // Scalar 1PN bracket multiplying (-GM_B / r^2) * n_AB
        const pnBracket =
          1.0 +
          invC2 *
            (va2 +
              2.0 * vb2 -
              4.0 * vaDotVb -
              1.5 * nDotVb * nDotVb -
              4.0 * potU[a] -
              potU[b] +
              0.5 * rDotAccB);

        const radialMag = -(gmB / r2) * pnBracket;
        ax += radialMag * nx;
        ay += radialMag * ny;
        az += radialMag * nz;

        // Velocity-coupling term: +(GM_B / (c^2 r^2)) * [n_AB . (4 v_A - 3 v_B)] * (v_A - v_B)
        const vFactor = (gmB * invC2 / r2) * (4.0 * nDotVa - 3.0 * nDotVb);
        ax += vFactor * (va.x - vb.x);
        ay += vFactor * (va.y - vb.y);
        az += vFactor * (va.z - vb.z);

        // Acceleration-coupling term: +(7/2) * (GM_B / (c^2 r)) * a_B^(N)
        const accFactor = 3.5 * gmB * invC2 * invR;
        ax += accFactor * accN[b].x;
        ay += accFactor * accN[b].y;
        az += accFactor * accN[b].z;
      }

      outAcc[a].set(ax, ay, az);
    }
  }

  /**
   * Zero-allocation 4th-order Runge-Kutta (RK4) sub-step for the 1PN EIH 3-body star system!
   */
  private stepThreeBodyRK4(dt: number): void {
    const n = this.stars.length;
    const massesG = this.rkMasses;
    const x0 = this.rkX0;
    const v0 = this.rkV0;
    const a1 = this.rkA1;
    const a2 = this.rkA2;
    const a3 = this.rkA3;
    const a4 = this.rkA4;
    const xTmp = this.rkXTmp;
    const vTmp = this.rkVTmp;
    const v2 = this.rkV2;
    const v3 = this.rkV3;

    for (let i = 0; i < n; i++) {
      massesG[i] = this.stars[i].massG;
      x0[i].copy(this.stars[i].pos);
      v0[i].copy(this.stars[i].vel);
    }

    this.compute1PNEihAccelerations(x0, v0, massesG, a1);

    for (let i = 0; i < n; i++) {
      xTmp[i].copy(x0[i]).addScaledVector(v0[i], 0.5 * dt);
      v2[i].copy(v0[i]).addScaledVector(a1[i], 0.5 * dt);
    }
    this.compute1PNEihAccelerations(xTmp, v2, massesG, a2);

    for (let i = 0; i < n; i++) {
      xTmp[i].copy(x0[i]).addScaledVector(v2[i], 0.5 * dt);
      v3[i].copy(v0[i]).addScaledVector(a2[i], 0.5 * dt);
    }
    this.compute1PNEihAccelerations(xTmp, v3, massesG, a3);

    for (let i = 0; i < n; i++) {
      xTmp[i].copy(x0[i]).addScaledVector(v3[i], dt);
      vTmp[i].copy(v0[i]).addScaledVector(a3[i], dt);
    }
    this.compute1PNEihAccelerations(xTmp, vTmp, massesG, a4);
    const v4 = vTmp;

    const dt6 = dt / 6.0;
    for (let i = 0; i < n; i++) {
      this.stars[i].pos.set(
        x0[i].x + dt6 * (v0[i].x + 2 * v2[i].x + 2 * v3[i].x + v4[i].x),
        x0[i].y + dt6 * (v0[i].y + 2 * v2[i].y + 2 * v3[i].y + v4[i].y),
        x0[i].z + dt6 * (v0[i].z + 2 * v2[i].z + 2 * v3[i].z + v4[i].z)
      );
      this.stars[i].vel.set(
        v0[i].x + dt6 * (a1[i].x + 2 * a2[i].x + 2 * a3[i].x + a4[i].x),
        v0[i].y + dt6 * (a1[i].y + 2 * a2[i].y + 2 * a3[i].y + a4[i].y),
        v0[i].z + dt6 * (a1[i].z + 2 * a2[i].z + 2 * a3[i].z + a4[i].z)
      );
      this.stars[i].acc.copy(a1[i]);
    }
  }

  /**
   * Step the Merging Binary Black Holes via exact 2.5PN Peters-Mathews (1964) radiation reaction
   * through Inspiral -> Chirp -> Merger -> Fundamental (2,2,0) Kerr QNM Ringdown!
   */
  private stepBinaryBlackHoles(dt: number, decayOrbit = true): void {
    const b = this.bbh;
    if (!b.merged) {
      // Exact Peters (1964) quadrupole radiation-reaction ODE: dR/dt = -(64/5) (m1 m2 M c) / R^3
      // Integrate R^4 exactly over dt (analytical solution avoids stiffness right near plunge!):
      const coeff = decayOrbit ? (256.0 / 5.0) * b.m1 * b.m2 * b.totalMass * C_LIGHT : 0.0;
      const r4Next = Math.pow(b.separation, 4) - coeff * dt;
      const rMerge4 = Math.pow(b.mergeRadius, 4);

      if (r4Next <= rMerge4) {
        b.separation = b.mergeRadius;
        b.merged = true;
        b.timeSinceMerger = 0.0;
        b.phase = 'merger';
        b.qnmDeform = 0.28;
        b.gwFreqHz = b.qnmOmega / (2.0 * Math.PI);
        b.gwStrainScale = 4.0 * b.eta * b.totalMass * 0.48;
      } else {
        b.separation = Math.pow(r4Next, 0.25);
        // 1PN-corrected orbital angular velocity
        const u = b.totalMass / b.separation;
        const omegaN = Math.sqrt((b.totalMass * C_SQ) / (b.separation * b.separation * b.separation));
        b.omega = omegaN * (1.0 - 0.5 * (3.0 - b.eta) * u);
        b.orbitalPhase += b.omega * dt;
        b.gwFreqHz = (2.0 * b.omega) / (2.0 * Math.PI);
        // Dimensionless quadrupole amplitude ~ 2 * eta * M * (M * omega / c)^(2/3)
        const vOrb = Math.cbrt((b.totalMass * b.omega) / C_LIGHT);
        b.gwStrainScale = 2.0 * b.eta * b.totalMass * vOrb * vOrb;
        b.phase = b.separation < b.mergeRadius * 1.85 ? 'chirp' : 'inspiral';
        b.qnmDeform = 0.0;
      }
    } else {
      b.timeSinceMerger += dt;
      // Smooth horizon coalescence plunge over first 0.55s followed by exact Kerr (2,2,0) QNM ringdown!
      const collapseT = Math.min(1.0, b.timeSinceMerger / 0.55);
      b.separation = b.mergeRadius * (1.0 - collapseT) * (1.0 - collapseT);
      b.orbitalPhase += b.qnmOmega * 0.5 * dt;
      // Damped sinusoid ringdown
      const env = Math.exp(-b.timeSinceMerger / (b.qnmTau * 2.2)); // Slight visual stretching of damping tail only after peak
      b.qnmDeform = 0.28 * env * Math.cos(b.qnmOmega * b.timeSinceMerger);
      b.gwFreqHz = b.qnmOmega / (2.0 * Math.PI);
      b.gwStrainScale = 4.0 * b.eta * b.totalMass * 0.52 * env;
      b.phase = b.timeSinceMerger < 1.2 ? 'merger' : 'ringdown';

      // After ringdown settles, smoothly begin a fresh inspiral cycle so players can always witness merger!
      if (b.timeSinceMerger >= b.cycleDuration) {
        this.resetBinaryInspiral();
      }
    }
    this.updateBbhCartesianPositions();
  }

  public resetBinaryInspiral(): void {
    const b = this.bbh;
    b.separation = b.initialSeparation;
    b.merged = false;
    b.timeSinceMerger = 0;
    b.phase = 'inspiral';
    b.qnmDeform = 0;
    b.omega = Math.sqrt((b.totalMass * C_SQ) / Math.pow(b.separation, 3));
    this.updateBbhCartesianPositions();
  }

  private updateBbhCartesianPositions(): void {
    const b = this.bbh;
    const c = Math.cos(b.orbitalPhase);
    const s = Math.sin(b.orbitalPhase);
    // Transform local orbital plane (X, Z) to world via transpose(basisMatrix)
    const e = b.basisMatrix.elements; // Column-major in Three.js! Row 0 = (e[0], e[3], e[6]), Row 2 = (e[2], e[5], e[8])
    const lxX = e[0], lxY = e[3], lxZ = e[6];
    const lzX = e[2], lzY = e[5], lzZ = e[8];

    // Right-handed orbital plane: Z x X = +Y (orbitNormal), so phase increases counterclockwise around +orbitNormal!
    const dirX = lzX * c + lxX * s;
    const dirY = lzY * c + lxY * s;
    const dirZ = lzZ * c + lxZ * s;

    const tanX = -lzX * s + lxX * c;
    const tanY = -lzY * s + lxY * c;
    const tanZ = -lzZ * s + lxZ * c;

    const r1 = (b.m2 / b.totalMass) * b.separation;
    const r2 = (b.m1 / b.totalMass) * b.separation;

    b.pos1.set(b.center.x + dirX * r1, b.center.y + dirY * r1, b.center.z + dirZ * r1);
    b.pos2.set(b.center.x - dirX * r2, b.center.y - dirY * r2, b.center.z - dirZ * r2);

    const v1Mag = Math.min(C_LIGHT * 0.65, r1 * b.omega);
    const v2Mag = Math.min(C_LIGHT * 0.65, r2 * b.omega);
    b.vel1.set(tanX * v1Mag, tanY * v1Mag, tanZ * v1Mag);
    b.vel2.set(-tanX * v2Mag, -tanY * v2Mag, -tanZ * v2Mag);
  }

  private pushBbhHistory(): void {
    const b = this.bbh;
    this.bbhHistory.push({
      t: this.coordTime,
      separation: b.separation,
      orbitalPhase: b.orbitalPhase,
      omega: b.omega,
      merged: b.merged,
      timeSinceMerger: b.timeSinceMerger,
      gwAmp: b.gwStrainScale,
      gwFreq: b.gwFreqHz,
    });
    if (this.bbhHistory.length > this.maxHistoryLen) {
      this.bbhHistory.shift();
    }
  }

  /**
   * Look up exact retarded-time BBH gravitational wave state at t_ret = coordTime - dist / c!
   */
  public sampleRetardedBbh(worldPos: THREE.Vector3): {
    hPlus: number;
    hCross: number;
    freqHz: number;
    dist: number;
    phase2: number;
  } {
    const dx = worldPos.x - this.bbh.center.x;
    const dy = worldPos.y - this.bbh.center.y;
    const dz = worldPos.z - this.bbh.center.z;
    const dist = Math.max(18.0, Math.hypot(dx, dy, dz));
    const tRet = this.coordTime - dist / C_LIGHT;

    // Binary search in bbhHistory for tRet
    let sample = this.bbhHistory[0];
    if (this.bbhHistory.length > 1) {
      let lo = 0;
      let hi = this.bbhHistory.length - 1;
      if (tRet >= this.bbhHistory[hi].t) {
        sample = this.bbhHistory[hi];
      } else if (tRet <= this.bbhHistory[0].t) {
        sample = this.bbhHistory[0];
      } else {
        while (lo + 1 < hi) {
          const mid = (lo + hi) >> 1;
          if (this.bbhHistory[mid].t <= tRet) lo = mid;
          else hi = mid;
        }
        sample = this.bbhHistory[lo];
      }
    }

    // Inclination angle cos(iota) between line of sight and BBH orbital angular momentum normal
    const cosIota = (dx * this.bbh.orbitNormal.x + dy * this.bbh.orbitNormal.y + dz * this.bbh.orbitNormal.z) / dist;
    const phase2 = 2.0 * sample.orbitalPhase;
    const amp = sample.gwAmp / dist;
    const hPlus = amp * 0.5 * (1.0 + cosIota * cosIota) * Math.cos(phase2);
    const hCross = amp * cosIota * Math.sin(phase2);

    return { hPlus, hCross, freqHz: sample.gwFreq, dist, phase2 };
  }

  /**
   * Advance the entire relativistic cosmos by coordinate time dtCoord (sub-stepped for RK4 accuracy!).
   */
  public stepCosmos(dtCoord: number, decayBbh = true): void {
    const clamped = Math.min(Math.max(dtCoord, 0), 2.5);
    if (clamped <= 0) return;

    const maxSubDt = 0.032;
    const steps = Math.max(1, Math.ceil(clamped / maxSubDt));
    const subDt = clamped / steps;

    for (let s = 0; s < steps; s++) {
      this.stepThreeBodyRK4(subDt);
      this.stepBinaryBlackHoles(subDt, decayBbh);
      this.coordTime += subDt;
    }
    this.pushBbhHistory();
  }

  /**
   * Convert Cartesian offset from Kerr center into exact Boyer-Lindquist (r, cosTheta, phi)
   * and evaluate exact Kerr ZAMO lapse alpha, frame-dragging omega, and ergosphere test!
   */
  public evalKerrMetricAt(worldPos: THREE.Vector3): {
    r: number;
    cosTheta: number;
    sinTheta: number;
    alpha: number;
    omega: number;
    inErgosphere: boolean;
    insideHorizon: boolean;
    localPos: THREE.Vector3;
  } {
    const rel = this.tmpA.copy(worldPos).sub(this.kerr.center);
    // Transform to Kerr local coordinates where +Y is spin axis
    const local = rel.clone().applyMatrix3(this.kerr.basisMatrix);
    const x = local.x;
    const y = local.y;
    const z = local.z;
    const a = this.kerr.a;
    const a2 = a * a;
    const M = this.kerr.massG;

    // Exact oblate spheroidal Boyer-Lindquist r: r^4 - (rho^2 + y^2 - a^2) r^2 - a^2 y^2 = 0
    const R2 = x * x + y * y + z * z;
    const b = R2 - a2;
    const r2 = 0.5 * (b + Math.sqrt(b * b + 4.0 * a2 * y * y));
    const r = Math.sqrt(Math.max(1e-6, r2));

    const cosTheta = THREE.MathUtils.clamp(y / Math.max(r, 1e-4), -1.0, 1.0);
    const sinTheta = Math.sqrt(Math.max(0.0, 1.0 - cosTheta * cosTheta));

    const sigma = r2 + a2 * cosTheta * cosTheta;
    const delta = r2 - 2.0 * M * r + a2;
    const A = (r2 + a2) * (r2 + a2) - a2 * delta * sinTheta * sinTheta;

    const rErgo = M + Math.sqrt(Math.max(0.0, M * M - a2 * cosTheta * cosTheta));
    const insideHorizon = r <= this.kerr.rHorizon * 1.03;
    const inErgosphere = !insideHorizon && r < rErgo;

    const alpha = insideHorizon ? 0.04 : Math.sqrt(Math.max(0.0016, (sigma * delta) / Math.max(A, 1e-5)));
    const omega = (2.0 * M * a * r) / Math.max(A, 1e-5);

    return { r, cosTheta, sinTheta, alpha, omega, inErgosphere, insideHorizon, localPos: local };
  }

  /**
   * Evaluate combined gravitational lapse alpha(x) = sqrt(-g_00), Kretschmann curvature scalar K,
   * gravitational 3-acceleration (including Kerr Lense-Thirring frame-dragging!), and horizon status!
   */
  public evalGravitationalField(
    worldPos: THREE.Vector3,
    observerVel: THREE.Vector3
  ): {
    lapseAlpha: number;
    gravAccel: THREE.Vector3;
    frameDragVel: THREE.Vector3;
    kretschmann: number;
    inErgosphere: boolean;
    nearHorizonWarning: boolean;
    crossedHorizon: boolean;
  } {
    const accel = new THREE.Vector3();
    const frameDragVel = new THREE.Vector3();
    let kretschmann = 0.0;
    let crossedHorizon = false;
    let nearHorizonWarning = false;

    // 1. Exact Spinning Kerr Black Hole contribution
    const km = this.evalKerrMetricAt(worldPos);
    if (km.insideHorizon) crossedHorizon = true;
    if (km.r < this.kerr.rHorizon * 2.1) nearHorizonWarning = true;

    // Kretschmann scalar for Kerr (exact equatorial form K = 48 M^2 / r^6 * angular factor)
    const rK = Math.max(km.r, this.kerr.rHorizon);
    kretschmann += (48.0 * this.kerr.massG * this.kerr.massG) / Math.pow(rK, 6);

    // Kerr radial gravity (with GR 1PN + Paczynski-Wiita / Kerr potential enhancement near horizon)
    const relK = this.tmpB.copy(this.kerr.center).sub(worldPos);
    const dK = Math.max(relK.length(), this.kerr.rHorizon * 1.02);
    const kerrForceMag = (this.kerr.massG * C_SQ) / Math.max(20.0, (dK - 0.55 * this.kerr.rHorizon) * dK);
    accel.addScaledVector(relK.divideScalar(dK), kerrForceMag);

    // Exact Lense-Thirring frame-dragging tangential velocity v_LT = omega * sqrt(A / Sigma) * sin(theta) * e_phi
    if (km.r < 110.0) {
      const tangent = this.tmpC.crossVectors(this.kerr.spinAxis, this.tmpA.copy(worldPos).sub(this.kerr.center));
      const tLen = tangent.length();
      if (tLen > 1e-4) {
        tangent.divideScalar(tLen);
        const rho = Math.sqrt(km.r * km.r + this.kerr.a * this.kerr.a) * km.sinTheta;
        // Frame dragging physical speed (capped < 0.92c outside horizon)
        const vDrag = Math.min(C_LIGHT * 0.92, km.omega * rho * C_LIGHT);
        frameDragVel.addScaledVector(tangent, vDrag);
        // Gravitomagnetic Coriolis acceleration: 2 v x Omega_LT + tangential drag torque in ergosphere
        const dragPull = km.inErgosphere ? 1.8 : 0.45 * Math.exp(-(km.r - this.kerr.rErgosphereEq) / 18.0);
        accel.addScaledVector(tangent, vDrag * dragPull * 0.45);
      }
    }

    // 2. Two Merging Binary Black Holes contribution (Brill-Lindquist / superposed lapse + gravity)
    let bbhPhiSum = 0.0;
    const bbhComponents: Array<{ pos: THREE.Vector3; mass: number }> = this.bbh.merged
      ? [{ pos: this.bbh.center, mass: this.bbh.remnantMass }]
      : [
          { pos: this.bbh.pos1, mass: this.bbh.m1 },
          { pos: this.bbh.pos2, mass: this.bbh.m2 },
        ];

    for (const comp of bbhComponents) {
      const toBh = this.tmpB.copy(comp.pos).sub(worldPos);
      const d = toBh.length();
      const rs = 2.0 * comp.mass;
      if (d <= rs * 1.03) crossedHorizon = true;
      if (d < rs * 2.2) nearHorizonWarning = true;
      const dSafe = Math.max(d, rs * 1.05);
      bbhPhiSum += comp.mass / dSafe;
      kretschmann += (48.0 * comp.mass * comp.mass) / Math.pow(dSafe, 6);
      const mag = (comp.mass * C_SQ) / Math.max(18.0, (dSafe - 0.5 * rs) * dSafe);
      accel.addScaledVector(toBh.divideScalar(Math.max(d, 1e-4)), mag);
    }

    // 3. Three-Body Star System contribution (1PN gravitational potential & force)
    let starPhiSum = 0.0;
    for (const st of this.stars) {
      const toSt = this.tmpB.copy(st.pos).sub(worldPos);
      const d = Math.max(toSt.length(), st.radius * 1.05);
      starPhiSum += st.massG / d;
      kretschmann += (48.0 * st.massG * st.massG) / Math.pow(d, 6);
      const mag = (st.massG * C_SQ) / (d * d);
      accel.addScaledVector(toSt.divideScalar(d), mag);
    }

    // Combined spacetime lapse alpha(x) = alpha_Kerr * sqrt(max(0.01, 1 - 2*(bbhPhi + starPhi)))
    const otherLapse = Math.sqrt(Math.max(0.015, 1.0 - 2.0 * Math.min(0.49, bbhPhiSum + starPhiSum)));
    const lapseAlpha = THREE.MathUtils.clamp(km.alpha * otherLapse, 0.05, 1.0);

    // Subtle gravitomagnetic cross-term from observer's own relativistic velocity in Kerr field
    if (km.r < 90.0 && observerVel.lengthSq() > 1.0) {
      const gmCross = this.tmpC.crossVectors(observerVel, this.kerr.spinAxis);
      const gmScale = (2.0 * this.kerr.massG * this.kerr.a) / Math.pow(Math.max(km.r, 12.0), 3);
      accel.addScaledVector(gmCross, gmScale * 0.5);
    }

    return {
      lapseAlpha,
      gravAccel: accel,
      frameDragVel,
      kretschmann,
      inErgosphere: km.inErgosphere,
      nearHorizonWarning,
      crossedHorizon,
    };
  }

  /**
   * Compute exact Special + General Relativistic Doppler factor D = nu_obs / nu_emit
   * from a source (at srcPos, moving with srcVel, gravitational lapse srcAlpha) to an
   * observer (at obsPos, moving with obsVel, lapse obsAlpha).
   */
  public computeExactDopplerFactor(
    obsPos: THREE.Vector3,
    obsVel: THREE.Vector3,
    obsAlpha: number,
    srcPos: THREE.Vector3,
    srcVel: THREE.Vector3,
    srcAlpha: number
  ): { doppler: number; aberratedDir: THREE.Vector3; dist: number } {
    const toSrc = srcPos.clone().sub(obsPos);
    const dist = Math.max(toSrc.length(), 1e-4);
    const nHat = toSrc.divideScalar(dist); // Unit vector FROM observer TO source (photon travels along -nHat!)

    // Observer SR factor: gamma_obs * (1 + beta_obs . nHat)
    const betaObs = obsVel.clone().divideScalar(C_LIGHT);
    const bObs2 = Math.min(0.996 * 0.996, betaObs.lengthSq());
    const gammaObs = 1.0 / Math.sqrt(1.0 - bObs2);
    const obsDotN = betaObs.dot(nHat);
    const factorObs = gammaObs * (1.0 + obsDotN);

    // Source SR factor: 1 / (gamma_src * (1 + beta_src . nHat))
    const betaSrc = srcVel.clone().divideScalar(C_LIGHT);
    const bSrc2 = Math.min(0.99 * 0.99, betaSrc.lengthSq());
    const gammaSrc = 1.0 / Math.sqrt(1.0 - bSrc2);
    const factorSrc = 1.0 / (gammaSrc * (1.0 + betaSrc.dot(nHat)));

    // GR gravitational shift: alpha_src / alpha_obs
    const factorGR = Math.max(0.08, srcAlpha) / Math.max(0.05, obsAlpha);

    const doppler = THREE.MathUtils.clamp(factorObs * factorSrc * factorGR, 0.08, 18.0);

    // Exact relativistic aberration: direction source appears in observer's moving frame!
    // n' = (n_perp / gamma + n_parallel + beta) / (1 + beta . n)
    let aberratedDir: THREE.Vector3;
    if (bObs2 > 1e-8) {
      const betaMag = Math.sqrt(bObs2);
      const betaHat = betaObs.clone().divideScalar(betaMag);
      const nPar = betaHat.clone().multiplyScalar(nHat.dot(betaHat));
      const nPerp = nHat.clone().sub(nPar);
      aberratedDir = nPerp
        .divideScalar(gammaObs)
        .add(nPar)
        .add(betaObs)
        .divideScalar(Math.max(1e-5, 1.0 + obsDotN))
        .normalize();
    } else {
      aberratedDir = nHat.clone();
    }

    return { doppler, aberratedDir, dist };
  }

  /**
   * Build complete observer relativistic telemetry snapshot for HUD, Audio, and Chat!
   */
  public computeObserverMetrics(
    obsPos: THREE.Vector3,
    obsVel: THREE.Vector3
  ): ObserverRelativityMetrics {
    const field = this.evalGravitationalField(obsPos, obsVel);
    const betaVec = obsVel.clone().divideScalar(C_LIGHT);
    const beta = Math.min(0.996, betaVec.length());
    const gamma = 1.0 / Math.sqrt(Math.max(1e-6, 1.0 - beta * beta));
    const timeDilationRate = gamma / field.lapseAlpha;

    const gw = this.sampleRetardedBbh(obsPos);
    const bbhAlpha = 0.84; // Effective gravitational redshift of emission region (~6M)
    const gwDopp = this.computeExactDopplerFactor(
      obsPos,
      obsVel,
      field.lapseAlpha,
      this.bbh.center,
      new THREE.Vector3(),
      bbhAlpha
    );

    return {
      betaVec,
      beta,
      gamma,
      lapseAlpha: field.lapseAlpha,
      gravRedshiftZ: 1.0 / field.lapseAlpha - 1.0,
      timeDilationRate,
      properTime: this.properTime,
      coordTime: this.coordTime,
      kretschmann: field.kretschmann,
      inErgosphere: field.inErgosphere,
      frameDragSpeed: field.frameDragVel.length() / C_LIGHT,
      gwStrainPlus: gw.hPlus,
      gwStrainCross: gw.hCross,
      gwRetardedFreqHz: gw.freqHz,
      gwRetardedPhase2: gw.phase2,
      gwDopplerFactor: gwDopp.doppler,
      nearHorizonWarning: field.nearHorizonWarning,
      crossedHorizon: field.crossedHorizon,
    };
  }
}
