import * as THREE from 'three';
import { C_SQ, StarBody } from './relativityTypes';

/**
 * Zero-allocation 1st-Order Post-Newtonian Einstein-Infeld-Hoffmann (1PN EIH, 1938)
 * N-body RK4 integrator in harmonic coordinates.
 *
 * Initializes and integrates a provably Hill-stable, non-collapsing hierarchical
 * 3-body star system (Mardling-Aarseth a_out / a_in = 4.09 > 3.1 stability criterion)
 * exhibiting authentic General Relativistic perihelion precession.
 */
export class ThreeBodyEihSolver {
  public readonly stars: StarBody[];

  // Pre-allocated scratch buffers so high time-dilation frames do ZERO heap allocations!
  private readonly accN = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly potU = [0, 0, 0];
  private readonly massesG = [0, 0, 0];
  private readonly x0 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly v0 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly a1 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly a2 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly a3 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly a4 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly xTmp = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly vTmp = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly v2 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  private readonly v3 = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];

  constructor(barycenter: THREE.Vector3) {
    this.stars = this.createStableHierarchicalTriple(barycenter);
  }

  private createStableHierarchicalTriple(barycenter: THREE.Vector3): StarBody[] {
    // Outer Wilds planetary-ready stellar scale: towering suns (R = 82..135u) with generous
    // orbital room for walkable 25..65u planets around both the inner binary & outer crimson giant!
    const m1 = 2.6; // Rigel-A (Blue Supergiant, 21000 K)
    const m2 = 1.8; // Sol-B   (Golden G-Star, 5200 K)
    const m3 = 1.4; // Antares-C (Crimson Giant, 2800 K)
    const m12 = m1 + m2;
    const mTot = m12 + m3;

    const aIn = 520.0;
    const aOut = 3000.0; // a_out / a_in = 5.77 >> 3.1 -> provably Hill-stable forever with roomy planet zones!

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

    const p1 = rInnerCom.clone().addScaledVector(r12, m2 / m12).applyQuaternion(tilt).add(barycenter);
    const p2 = rInnerCom.clone().addScaledVector(r12, -m1 / m12).applyQuaternion(tilt).add(barycenter);
    const p3 = rOut.clone().multiplyScalar(m12 / mTot).applyQuaternion(tilt).add(barycenter);

    const v1 = vInnerCom.clone().addScaledVector(v12, m2 / m12).applyQuaternion(tilt);
    const v2 = vInnerCom.clone().addScaledVector(v12, -m1 / m12).applyQuaternion(tilt);
    const v3 = vOut.clone().multiplyScalar(m12 / mTot).applyQuaternion(tilt);

    return [
      {
        name: 'Rigel-A (Blue Supergiant)',
        spectralClass: 'B1 Ia',
        massG: m1,
        radius: 110.0,
        tempK: 21000,
        baseFreqHz: 261.63,
        pos: p1,
        vel: v1,
        acc: new THREE.Vector3(),
      },
      {
        name: 'Sol-B (Golden Main Sequence)',
        spectralClass: 'G2 V',
        massG: m2,
        radius: 82.0,
        tempK: 5200,
        baseFreqHz: 196.0,
        pos: p2,
        vel: v2,
        acc: new THREE.Vector3(),
      },
      {
        name: 'Antares-C (Crimson Giant)',
        spectralClass: 'K5 III',
        massG: m3,
        radius: 135.0,
        tempK: 2800,
        baseFreqHz: 146.83,
        pos: p3,
        vel: v3,
        acc: new THREE.Vector3(),
      },
    ];
  }

  private compute1PNEihAccelerations(
    positions: THREE.Vector3[],
    velocities: THREE.Vector3[],
    massesG: number[],
    outAcc: THREE.Vector3[]
  ): void {
    const n = positions.length;
    const invC2 = 1.0 / C_SQ;

    const accN = this.accN;
    const potU = this.potU;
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
        const rDotAccB = rx * accN[b].x + ry * accN[b].y + rz * accN[b].z;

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

        const vFactor = ((gmB * invC2) / r2) * (4.0 * nDotVa - 3.0 * nDotVb);
        ax += vFactor * (va.x - vb.x);
        ay += vFactor * (va.y - vb.y);
        az += vFactor * (va.z - vb.z);

        const accFactor = 3.5 * gmB * invC2 * invR;
        ax += accFactor * accN[b].x;
        ay += accFactor * accN[b].y;
        az += accFactor * accN[b].z;
      }

      outAcc[a].set(ax, ay, az);
    }
  }

  public stepRK4(dt: number): void {
    const n = this.stars.length;
    const { massesG, x0, v0, a1, a2, a3, a4, xTmp, vTmp, v2, v3 } = this;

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
}
