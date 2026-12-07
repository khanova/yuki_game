import * as THREE from 'three';
import {
  C_LIGHT,
  C_SQ,
  BbhHistorySample,
  BinaryBlackHoleState,
  buildBasisFromUp,
} from './relativityTypes';

/**
 * 2.5PN Peters-Mathews (1964) Merging Binary Black Holes Solver + Retarded GW Ring Buffer.
 *
 * Integrates exact quadrupole gravitational-wave radiation reaction through:
 *   Inspiral (~24.1 min coord time) -> Chirp -> Merger -> Fundamental (l=2, m=2, n=0) Kerr QNM Ringdown!
 */
export class BinaryBlackHoleSolver {
  public readonly state: BinaryBlackHoleState;
  private readonly history: BbhHistorySample[] = [];
  private readonly maxHistoryLen = 1200;

  // Scratch buffers for zero-GC retarded 3D TT quadrupole strain tensor evaluation
  private readonly tmpKLoc = new THREE.Vector3();
  private readonly tmpBasisT = new THREE.Matrix3();
  private readonly tmpHLoc = new THREE.Matrix3();
  private readonly tmpMul = new THREE.Matrix3();

  constructor() {
    // Outer Wilds-scaled stellar-mass binary pair: exact Peters 1964 inspiral takes ~1334 coord seconds
    // (~22.2 min — matching Outer Wilds' iconic 22-minute cosmic cycle, or ~2.2 min at 0.995c!)
    const m1 = 4.4;
    const m2 = 3.7;
    const total = m1 + m2;
    const eta = (m1 * m2) / (total * total);
    const remnantMass = total * 0.952;
    const orbitNormal = new THREE.Vector3(0.24, 0.88, 0.41).normalize();
    const initR = 228.0;

    this.state = {
      center: new THREE.Vector3(1650, -70, -750),
      m1,
      m2,
      totalMass: total,
      eta,
      remnantMass,
      remnantSpin: 0.686,
      separation: initR,
      initialSeparation: initR,
      mergeRadius: total * 2.25,
      orbitalPhase: 0.3,
      omega: Math.sqrt((total * C_SQ) / (initR * initR * initR)),
      phase: 'inspiral',
      merged: false,
      timeSinceMerger: 0,
      cycleDuration: 22.0,
      pos1: new THREE.Vector3(),
      pos2: new THREE.Vector3(),
      vel1: new THREE.Vector3(),
      vel2: new THREE.Vector3(),
      orbitNormal,
      basisMatrix: buildBasisFromUp(orbitNormal),
      // Exact Berti-Cardoso-Starinets (2009) fit for a_* = 0.686 (l=2, m=2, n=0) QNM
      qnmOmega: (0.526 * C_LIGHT) / remnantMass,
      qnmTau: remnantMass / (0.081 * C_LIGHT),
      qnmDeform: 0.0,
      gwFreqHz: 0.14,
      gwStrainScale: 0.0,
    };

    this.updateCartesianPositions();
    this.pushHistory(0);
  }

  public step(dt: number, decayOrbit = true): void {
    const b = this.state;
    if (!b.merged) {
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
        const u = b.totalMass / b.separation;
        const omegaN = Math.sqrt((b.totalMass * C_SQ) / (b.separation * b.separation * b.separation));
        b.omega = omegaN * (1.0 - 0.5 * (3.0 - b.eta) * u);
        b.orbitalPhase += b.omega * dt;
        b.gwFreqHz = (2.0 * b.omega) / (2.0 * Math.PI);
        const vOrb = Math.cbrt((b.totalMass * b.omega) / C_LIGHT);
        b.gwStrainScale = 2.0 * b.eta * b.totalMass * vOrb * vOrb;
        b.phase = b.separation < b.mergeRadius * 1.85 ? 'chirp' : 'inspiral';
        b.qnmDeform = 0.0;
      }
    } else {
      b.timeSinceMerger += dt;
      const collapseT = Math.min(1.0, b.timeSinceMerger / 0.55);
      b.separation = b.mergeRadius * (1.0 - collapseT) * (1.0 - collapseT);
      b.orbitalPhase += b.qnmOmega * 0.5 * dt;
      const env = Math.exp(-b.timeSinceMerger / (b.qnmTau * 2.2));
      b.qnmDeform = 0.28 * env * Math.cos(b.qnmOmega * b.timeSinceMerger);
      b.gwFreqHz = b.qnmOmega / (2.0 * Math.PI);
      b.gwStrainScale = 4.0 * b.eta * b.totalMass * 0.52 * env;
      b.phase = b.timeSinceMerger < 1.2 ? 'merger' : 'ringdown';

      if (b.timeSinceMerger >= b.cycleDuration) {
        this.resetInspiral();
      }
    }
    this.updateCartesianPositions();
  }

  public resetInspiral(): void {
    const b = this.state;
    b.separation = b.initialSeparation;
    b.merged = false;
    b.timeSinceMerger = 0;
    b.phase = 'inspiral';
    b.qnmDeform = 0;
    b.omega = Math.sqrt((b.totalMass * C_SQ) / Math.pow(b.separation, 3));
    this.updateCartesianPositions();
  }

  public configureParams(m1: number, m2: number, initialSep: number, orbitalPhase = 0.65, coordTime = 0): void {
    const b = this.state;
    b.m1 = m1;
    b.m2 = m2;
    b.totalMass = m1 + m2;
    b.eta = (m1 * m2) / (b.totalMass * b.totalMass);
    b.remnantMass = b.totalMass * 0.952;
    b.initialSeparation = initialSep;
    b.separation = initialSep;
    b.mergeRadius = b.totalMass * 2.25;
    b.orbitalPhase = orbitalPhase;
    b.merged = false;
    b.timeSinceMerger = 0;
    b.phase = 'inspiral';
    b.qnmDeform = 0;
    b.qnmOmega = (0.526 * C_LIGHT) / b.remnantMass;
    b.qnmTau = b.remnantMass / (0.081 * C_LIGHT);
    b.omega = Math.sqrt((b.totalMass * C_SQ) / Math.pow(b.separation, 3));
    const vOrb = Math.cbrt((b.totalMass * b.omega) / C_LIGHT);
    b.gwFreqHz = (2.0 * b.omega) / (2.0 * Math.PI);
    b.gwStrainScale = 2.0 * b.eta * b.totalMass * vOrb * vOrb;
    this.updateCartesianPositions();
    this.history.length = 0;
    this.pushHistory(coordTime);
  }

  private updateCartesianPositions(): void {
    const b = this.state;
    const c = Math.cos(b.orbitalPhase);
    const s = Math.sin(b.orbitalPhase);
    const e = b.basisMatrix.elements;
    const lxX = e[0], lxY = e[3], lxZ = e[6];
    const lzX = e[2], lzY = e[5], lzZ = e[8];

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

  public pushHistory(coordTime: number): void {
    const b = this.state;
    this.history.push({
      t: coordTime,
      separation: b.separation,
      orbitalPhase: b.orbitalPhase,
      omega: b.omega,
      merged: b.merged,
      timeSinceMerger: b.timeSinceMerger,
      gwAmp: b.gwStrainScale,
      gwFreq: b.gwFreqHz,
    });
    if (this.history.length > this.maxHistoryLen) {
      this.history.shift();
    }
  }

  private sampleHistoryAt(tRet: number): BbhHistorySample {
    let sample = this.history[0];
    if (this.history.length > 1) {
      let lo = 0;
      let hi = this.history.length - 1;
      if (tRet >= this.history[hi].t) {
        sample = this.history[hi];
      } else if (tRet <= this.history[0].t) {
        sample = this.history[0];
      } else {
        while (lo + 1 < hi) {
          const mid = (lo + hi) >> 1;
          if (this.history[mid].t <= tRet) lo = mid;
          else hi = mid;
        }
        sample = this.history[lo];
      }
    }
    return sample;
  }

  public sampleRetarded(
    worldPos: THREE.Vector3,
    coordTime: number
  ): { hPlus: number; hCross: number; freqHz: number; dist: number; phase2: number } {
    const b = this.state;
    const dx = worldPos.x - b.center.x;
    const dy = worldPos.y - b.center.y;
    const dz = worldPos.z - b.center.z;
    const dist = Math.max(70.0, Math.hypot(dx, dy, dz));
    const sample = this.sampleHistoryAt(coordTime - dist / C_LIGHT);

    const cosIota = (dx * b.orbitNormal.x + dy * b.orbitNormal.y + dz * b.orbitNormal.z) / dist;
    const phase2 = 2.0 * sample.orbitalPhase;
    const amp = sample.gwAmp / dist;
    const hPlus = amp * 0.5 * (1.0 + cosIota * cosIota) * Math.cos(phase2);
    const hCross = amp * cosIota * Math.sin(phase2);

    return { hPlus, hCross, freqHz: sample.gwFreq, dist, phase2 };
  }

  /**
   * Compute the exact retarded-time 3D Transverse-Traceless (TT-gauge) quadrupole spatial strain
   * matrix M_world = I + 0.5 * h_scale * h^TT_world at `worldPos`, strictly volume-preserving
   * (Tr(h^TT) == 0), symmetric, transverse (h^TT * k == 0), and pole-free across all inclinations!
   */
  public computeRetardedGwStrainMatrix3(
    worldPos: THREE.Vector3,
    coordTime: number,
    outMat3: THREE.Matrix3
  ): THREE.Matrix3 {
    const b = this.state;
    const dx = worldPos.x - b.center.x;
    const dy = worldPos.y - b.center.y;
    const dz = worldPos.z - b.center.z;
    const distRaw = Math.hypot(dx, dy, dz);
    if (distRaw >= 1100.0 || distRaw < 1e-4) {
      return outMat3.identity();
    }

    const dist = Math.max(90.0, distRaw);
    const sample = this.sampleHistoryAt(coordTime - dist / C_LIGHT);
    const tFade = THREE.MathUtils.clamp((1100.0 - distRaw) / (1100.0 - 160.0), 0.0, 1.0);
    const distFade = tFade * tFade * (3.0 - 2.0 * tFade);
    const hScale = Math.min(0.11, (sample.gwAmp / dist) * 18.0) * distFade;
    if (hScale < 1e-6) {
      return outMat3.identity();
    }

    this.tmpKLoc.set(dx / distRaw, dy / distRaw, dz / distRaw).applyMatrix3(b.basisMatrix).normalize();
    const kx = this.tmpKLoc.x;
    const ky = this.tmpKLoc.y;
    const kz = this.tmpKLoc.z;

    const phase2 = 2.0 * sample.orbitalPhase;
    const c2 = Math.cos(phase2);
    const s2 = Math.sin(phase2);
    const aKx = c2 * kx - s2 * kz;
    const aKz = -s2 * kx - c2 * kz;
    const trPA = -(kx * aKx + kz * aKz);
    const halfH = 0.5 * hScale;

    // Column 0: e_x = (1, 0, 0)
    const vp0x = 1.0 - kx * kx, vp0y = -ky * kx, vp0z = -kz * kx;
    const a0x = c2 * vp0x - s2 * vp0z, a0z = -s2 * vp0x - c2 * vp0z;
    const ka0 = kx * a0x + kz * a0z;
    const m00 = 1.0 + halfH * ((a0x - kx * ka0) - 0.5 * trPA * vp0x);
    const m10 =       halfH * ((    - ky * ka0) - 0.5 * trPA * vp0y);
    const m20 =       halfH * ((a0z - kz * ka0) - 0.5 * trPA * vp0z);

    // Column 1: e_y = (0, 1, 0)
    const vp1x = -kx * ky, vp1y = 1.0 - ky * ky, vp1z = -kz * ky;
    const a1x = c2 * vp1x - s2 * vp1z, a1z = -s2 * vp1x - c2 * vp1z;
    const ka1 = kx * a1x + kz * a1z;
    const m01 =       halfH * ((a1x - kx * ka1) - 0.5 * trPA * vp1x);
    const m11 = 1.0 + halfH * ((    - ky * ka1) - 0.5 * trPA * vp1y);
    const m21 =       halfH * ((a1z - kz * ka1) - 0.5 * trPA * vp1z);

    // Column 2: e_z = (0, 0, 1)
    const vp2x = -kx * kz, vp2y = -ky * kz, vp2z = 1.0 - kz * kz;
    const a2x = c2 * vp2x - s2 * vp2z, a2z = -s2 * vp2x - c2 * vp2z;
    const ka2 = kx * a2x + kz * a2z;
    const m02 =       halfH * ((a2x - kx * ka2) - 0.5 * trPA * vp2x);
    const m12 =       halfH * ((    - ky * ka2) - 0.5 * trPA * vp2y);
    const m22 = 1.0 + halfH * ((a2z - kz * ka2) - 0.5 * trPA * vp2z);

    this.tmpHLoc.set(m00, m01, m02, m10, m11, m12, m20, m21, m22);
    this.tmpBasisT.copy(b.basisMatrix).transpose();
    this.tmpMul.multiplyMatrices(this.tmpHLoc, b.basisMatrix);
    return outMat3.multiplyMatrices(this.tmpBasisT, this.tmpMul);
  }
}
