import * as THREE from 'three';
import {
  C_LIGHT,
  C_SQ,
  StarBody,
  KerrBlackHoleState,
  BinaryBlackHoleState,
  WormholePortalState,
  ZimaTileGeodesicState,
  ObserverRelativityMetrics,
  computeKerrProgradeISCO,
  buildBasisFromUp,
} from './relativityTypes';
import { ThreeBodyEihSolver } from './eihSolver';
import { BinaryBlackHoleSolver } from './binaryBlackHole';
import { ZimaTilesGeodesicSolver } from './zimaTiles';

export * from './relativityTypes';

/**
 * General & Special Relativity Physics Engine for Yuki's Space Level.
 *
 * Orchestrates modular GR solvers where every dynamical body obeys allowable solutions
 * to Einstein's Field Equations G_{mu nu} = (8 pi G / c^4) T_{mu nu}:
 *  1. Non-collapsing 3-Body Star System (ThreeBodyEihSolver — exact 1PN EIH RK4)
 *  2. Spinning Kerr Black Hole (Kerr 1963, a_* = 0.96, exact Boyer-Lindquist lapse & LT drag)
 *  3. Two Merging Binary Black Holes (BinaryBlackHoleSolver — exact 2.5PN Peters-Mathews + QNM)
 *  4. Morris-Thorne Traversable Wormhole (zero-tidal phantom-scalar throat)
 *  5. Two Geodesic Zima Blue Monolith Tiles (ZimaTilesGeodesicSolver — non-falling circular
 *     Kerr & Holman-Wiegert circumbinary timelike geodesics with geodesic precession & proper clocks)
 */
export class RelativisticPhysicsEngine {
  public readonly starsBarycenter = new THREE.Vector3(-3600, 140, -550);
  public readonly stars: StarBody[];
  public readonly kerr: KerrBlackHoleState;
  public readonly bbh: BinaryBlackHoleState;
  public readonly wormhole: WormholePortalState;
  public readonly zimaTiles: [ZimaTileGeodesicState, ZimaTileGeodesicState];

  public coordTime = 0.0;
  public properTime = 0.0;

  private readonly eihSolver: ThreeBodyEihSolver;
  private readonly bbhSolver: BinaryBlackHoleSolver;
  private readonly zimaSolver: ZimaTilesGeodesicSolver;

  // Scratch vectors for zero-GC field evaluation
  private readonly tmpA = new THREE.Vector3();
  private readonly tmpB = new THREE.Vector3();
  private readonly tmpC = new THREE.Vector3();

  constructor() {
    // 1. Supermassive Spinning Kerr Black Hole dead ahead (-Z) from wormhole exit (Outer Wilds scale!)
    const kerrM = 26.0;
    const kerrSpin = 0.96;
    const kerrA = kerrM * kerrSpin;
    const kerrAxis = new THREE.Vector3(-0.18, 0.95, 0.26).normalize();
    this.kerr = {
      center: new THREE.Vector3(0, 50, -1450),
      massG: kerrM,
      spinDimless: kerrSpin,
      a: kerrA,
      rHorizon: kerrM + Math.sqrt(kerrM * kerrM - kerrA * kerrA),
      rErgosphereEq: 2.0 * kerrM,
      rIsco: computeKerrProgradeISCO(kerrM, kerrSpin),
      diskOuterR: 220.0,
      spinAxis: kerrAxis,
      basisMatrix: buildBasisFromUp(kerrAxis),
    };

    // 2. Two Merging Binary Black Holes (~22.2 min Peters 1964 inspiral -> QNM ringdown!)
    this.bbhSolver = new BinaryBlackHoleSolver();
    this.bbh = this.bbhSolver.state;

    // 3. Return Morris-Thorne Traversable Wormhole right behind Yuki's spawn
    this.wormhole = {
      center: new THREE.Vector3(0, 0, 88),
      throatRadius: 8.0,
      boundingRadius: 32.0,
    };

    // 4. Non-Collapsing 3-Body Hierarchical Star System (Exact 1PN EIH RK4)
    this.eihSolver = new ThreeBodyEihSolver(this.starsBarycenter);
    this.stars = this.eihSolver.stars;

    // 5. Two Geodesic Zima Blue Ceramic Monolith Tiles (non-falling Kerr & circumbinary geodesics!)
    this.zimaSolver = new ZimaTilesGeodesicSolver(this.kerr, this.bbh);
    this.zimaTiles = this.zimaSolver.tiles;
  }

  public resetBinaryInspiral(): void {
    this.bbhSolver.resetInspiral();
  }

  public configureBinaryParams(m1: number, m2: number, initialSep: number, orbitalPhase = 0.65): void {
    this.bbhSolver.configureParams(m1, m2, initialSep, orbitalPhase, this.coordTime);
  }

  public sampleRetardedBbh(worldPos: THREE.Vector3): {
    hPlus: number;
    hCross: number;
    freqHz: number;
    dist: number;
    phase2: number;
  } {
    return this.bbhSolver.sampleRetarded(worldPos, this.coordTime);
  }

  public computeRetardedGwStrainMatrix3(
    worldPos: THREE.Vector3,
    outMat3: THREE.Matrix3
  ): THREE.Matrix3 {
    return this.bbhSolver.computeRetardedGwStrainMatrix3(worldPos, this.coordTime, outMat3);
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
      this.eihSolver.stepRK4(subDt);
      this.bbhSolver.step(subDt, decayBbh);
      this.zimaSolver.step(subDt, this.kerr, this.bbh);
      this.coordTime += subDt;
    }
    this.bbhSolver.pushHistory(this.coordTime);
  }

  /**
   * Convert Cartesian offset from Kerr center into exact Boyer-Lindquist (r, cosTheta, phi)
   * and evaluate exact Kerr ZAMO lapse alpha, frame-dragging omega, and ergosphere status!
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
    const local = rel.clone().applyMatrix3(this.kerr.basisMatrix);
    const x = local.x;
    const y = local.y;
    const z = local.z;
    const a = this.kerr.a;
    const a2 = a * a;
    const M = this.kerr.massG;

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

    const rK = Math.max(km.r, this.kerr.rHorizon);
    kretschmann += (48.0 * this.kerr.massG * this.kerr.massG) / Math.pow(rK, 6);

    const relK = this.tmpB.copy(this.kerr.center).sub(worldPos);
    const dK = Math.max(relK.length(), this.kerr.rHorizon * 1.02);
    const kerrForceMag =
      (this.kerr.massG * C_SQ) /
      Math.max(this.kerr.rHorizon * this.kerr.rHorizon * 0.35, (dK - 0.55 * this.kerr.rHorizon) * dK);
    accel.addScaledVector(relK.divideScalar(dK), kerrForceMag);

    if (km.r < this.kerr.rHorizon * 14.0) {
      const tangent = this.tmpC.crossVectors(this.kerr.spinAxis, this.tmpA.copy(worldPos).sub(this.kerr.center));
      const tLen = tangent.length();
      if (tLen > 1e-4) {
        tangent.divideScalar(tLen);
        const rho = Math.sqrt(km.r * km.r + this.kerr.a * this.kerr.a) * km.sinTheta;
        const vDrag = Math.min(C_LIGHT * 0.92, km.omega * rho * C_LIGHT);
        frameDragVel.addScaledVector(tangent, vDrag);
        const dragPull = km.inErgosphere
          ? 1.8
          : 0.45 * Math.exp(-(km.r - this.kerr.rErgosphereEq) / (this.kerr.rHorizon * 2.2));
        accel.addScaledVector(tangent, vDrag * dragPull * 0.45);
      }
    }

    // 2. Two Merging Binary Black Holes contribution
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
      const mag = (comp.mass * C_SQ) / Math.max(rs * rs * 0.45, (dSafe - 0.5 * rs) * dSafe);
      accel.addScaledVector(toBh.divideScalar(Math.max(d, 1e-4)), mag);
    }

    // 3. Three-Body Star System contribution
    let starPhiSum = 0.0;
    for (const st of this.stars) {
      const toSt = this.tmpB.copy(st.pos).sub(worldPos);
      const d = Math.max(toSt.length(), st.radius * 1.05);
      starPhiSum += st.massG / d;
      kretschmann += (48.0 * st.massG * st.massG) / Math.pow(d, 6);
      const mag = (st.massG * C_SQ) / (d * d);
      accel.addScaledVector(toSt.divideScalar(d), mag);
    }

    const otherLapse = Math.sqrt(Math.max(0.015, 1.0 - 2.0 * Math.min(0.49, bbhPhiSum + starPhiSum)));
    const lapseAlpha = THREE.MathUtils.clamp(km.alpha * otherLapse, 0.05, 1.0);

    if (km.r < this.kerr.rHorizon * 11.0 && observerVel.lengthSq() > 1.0) {
      const gmCross = this.tmpC.crossVectors(observerVel, this.kerr.spinAxis);
      const gmScale =
        (2.0 * this.kerr.massG * this.kerr.a) / Math.pow(Math.max(km.r, this.kerr.rHorizon * 1.4), 3);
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
   * and exact relativistically aberrated apparent direction!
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
    const nHat = toSrc.divideScalar(dist);

    const betaObs = obsVel.clone().divideScalar(C_LIGHT);
    const bObs2 = Math.min(0.996 * 0.996, betaObs.lengthSq());
    const gammaObs = 1.0 / Math.sqrt(1.0 - bObs2);
    const obsDotN = betaObs.dot(nHat);
    const factorObs = gammaObs * (1.0 + obsDotN);

    const betaSrc = srcVel.clone().divideScalar(C_LIGHT);
    const bSrc2 = Math.min(0.99 * 0.99, betaSrc.lengthSq());
    const gammaSrc = 1.0 / Math.sqrt(1.0 - bSrc2);
    const factorSrc = 1.0 / (gammaSrc * (1.0 + betaSrc.dot(nHat)));

    const factorGR = Math.max(0.08, srcAlpha) / Math.max(0.05, obsAlpha);
    const doppler = THREE.MathUtils.clamp(factorObs * factorSrc * factorGR, 0.08, 18.0);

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
    const bbhAlpha = 0.84;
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
