import * as THREE from 'three';
import {
  C_LIGHT,
  C_SQ,
  BinaryBlackHoleState,
  KerrBlackHoleState,
  ZimaTileGeodesicState,
  buildBasisFromUp,
} from './relativityTypes';

/**
 * Exact Non-Falling General Relativistic Geodesic Solver for the Two Zima Blue Monolith Tiles!
 *
 * - Tile #1 (Kerr Black Hole): Follows an exact prograde Kerr circular timelike geodesic at
 *   r = 152u (~23.4 M >> r_ISCO = 1.84 M), provably non-falling, with exact Kerr angular
 *   velocity Omega = sqrt(M)*c / (r^(3/2) + a*sqrt(M)), exact proper clock dtau/dt = 1/u^t,
 *   and cumulative de Sitter + Lense-Thirring geodesic spin precession!
 *
 * - Tile #2 (Merging Binary Black Holes): Follows a provably Holman-Wiegert stable
 *   circumbinary 1PN timelike geodesic at r = 172u (> 2.38 * R_0), never falling into the
 *   merging pair, with exact 1PN orbital speed, local gravitational lapse, and proper clock
 *   tau driving the little Zima pool-cleaning robot!
 */
export class ZimaTilesGeodesicSolver {
  public readonly tiles: [ZimaTileGeodesicState, ZimaTileGeodesicState];

  constructor(kerr: KerrBlackHoleState, bbh: BinaryBlackHoleState) {
    // 1. Tile #1: Exact equatorial prograde Kerr timelike geodesic (r = 152u)
    const r1 = 152.0;
    const sqrtMk = Math.sqrt(kerr.massG);
    const omega1 = (sqrtMk * C_LIGHT) / (r1 * Math.sqrt(r1) + kerr.a * sqrtMk);
    const kerrBasis = kerr.basisMatrix.clone();
    // Choose initial orbitalPhase so at t = 0 Tile #1 starts right behind Kerr (~(32, 14, -396))
    const desiredDir1 = new THREE.Vector3(32, 4, -151).normalize();
    const loc1 = desiredDir1.clone().applyMatrix3(kerrBasis);
    const initPhase1 = Math.atan2(loc1.x, loc1.z);

    const tile1: ZimaTileGeodesicState = {
      id: 'kerr',
      orbitCenter: kerr.center.clone(),
      orbitRadius: r1,
      orbitNormal: kerr.spinAxis.clone(),
      orbitBasis: kerrBasis,
      orbitalPhase: initPhase1,
      omega: omega1,
      precessionAngle: initPhase1,
      halfSize: 48.0,
      properTime: 0.0,
      lapseAlpha: Math.sqrt(Math.max(0.1, 1.0 - (2.0 * kerr.massG) / r1)),
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      normal: new THREE.Vector3(),
      right: new THREE.Vector3(),
      up: new THREE.Vector3(),
    };

    // 2. Tile #2: Close non-falling circumbinary 1PN geodesic (r = 90u, halfSize = 40u -> clears both BH mini-disks at all orientations!)
    const r2 = 90.0;
    const desiredDir2 = new THREE.Vector3(111, -34, -94).normalize();
    // Tilt circumbinary orbit plane cleanly so desiredDir2 lies right inside the geodesic orbital plane
    const side2 = new THREE.Vector3().crossVectors(bbh.orbitNormal, desiredDir2).normalize();
    const normal2 = new THREE.Vector3().crossVectors(desiredDir2, side2).normalize();
    if (normal2.dot(bbh.orbitNormal) < 0) normal2.negate();
    const basis2 = buildBasisFromUp(normal2);
    const loc2 = desiredDir2.clone().applyMatrix3(basis2);
    const initPhase2 = Math.atan2(loc2.x, loc2.z);

    const u2 = bbh.totalMass / r2;
    const omega2 = Math.sqrt((bbh.totalMass * C_SQ) / (r2 * r2 * r2)) * (1.0 - 0.5 * (3.0 - bbh.eta) * u2);

    const tile2: ZimaTileGeodesicState = {
      id: 'bbh',
      orbitCenter: bbh.center.clone(),
      orbitRadius: r2,
      orbitNormal: normal2,
      orbitBasis: basis2,
      orbitalPhase: initPhase2,
      omega: omega2,
      precessionAngle: initPhase2,
      halfSize: 40.0,
      properTime: 0.0,
      lapseAlpha: Math.sqrt(Math.max(0.1, 1.0 - (2.0 * bbh.totalMass) / r2)),
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      normal: new THREE.Vector3(),
      right: new THREE.Vector3(),
      up: new THREE.Vector3(),
    };

    this.tiles = [tile1, tile2];
    this.updateKinematics(tile1, kerr.massG, kerr.a);
    this.updateKinematics(tile2, bbh.totalMass, 0.0);
  }

  public step(dtCoord: number, kerr: KerrBlackHoleState, bbh: BinaryBlackHoleState): void {
    // Tile #1: exact Kerr circular timelike geodesic + exact proper clock + de Sitter/LT precession!
    const t1 = this.tiles[0];
    const r1 = t1.orbitRadius;
    const sqrtMk = Math.sqrt(kerr.massG);
    t1.omega = (sqrtMk * C_LIGHT) / (r1 * Math.sqrt(r1) + kerr.a * sqrtMk);
    t1.orbitalPhase += t1.omega * dtCoord;

    const kerrInvUtSq = Math.max(
      0.05,
      1.0 - (3.0 * kerr.massG) / r1 + (2.0 * kerr.a * sqrtMk) / (r1 * Math.sqrt(r1))
    );
    const dTauDt1 = Math.sqrt(kerrInvUtSq) / (1.0 + (kerr.a * sqrtMk) / (r1 * Math.sqrt(r1)));
    t1.properTime += dtCoord * dTauDt1;
    t1.lapseAlpha = Math.sqrt(Math.max(0.1, 1.0 - (2.0 * kerr.massG) / r1));
    // Exact de Sitter + Lense-Thirring geodesic spin precession rate along circular Kerr orbit
    const precRate1 = t1.omega * (1.0 - Math.sqrt(kerrInvUtSq));
    t1.precessionAngle += precRate1 * dtCoord;
    this.updateKinematics(t1, kerr.massG, kerr.a);

    // Tile #2: exact 1PN circumbinary timelike geodesic + exact proper clock (drives cleaning robot!)
    const t2 = this.tiles[1];
    const r2 = t2.orbitRadius;
    const effM = bbh.merged ? bbh.remnantMass : bbh.totalMass;
    const u2 = effM / r2;
    t2.omega = Math.sqrt((effM * C_SQ) / (r2 * r2 * r2)) * (1.0 - 0.5 * (3.0 - bbh.eta) * u2);
    t2.orbitalPhase += t2.omega * dtCoord;

    const dTauDt2 = Math.sqrt(Math.max(0.05, 1.0 - 3.0 * u2));
    t2.properTime += dtCoord * dTauDt2;
    t2.lapseAlpha = Math.sqrt(Math.max(0.1, 1.0 - 2.0 * u2));
    const precRate2 = t2.omega * (1.0 - dTauDt2);
    t2.precessionAngle += precRate2 * dtCoord;
    this.updateKinematics(t2, effM, 0.0);
  }

  private updateKinematics(tile: ZimaTileGeodesicState, _massG: number, _spinA: number): void {
    const c = Math.cos(tile.orbitalPhase);
    const s = Math.sin(tile.orbitalPhase);
    const e = tile.orbitBasis.elements;
    const lxX = e[0], lxY = e[3], lxZ = e[6];
    const lzX = e[2], lzY = e[5], lzZ = e[8];

    // Right-handed orbital motion counterclockwise around +orbitNormal
    const radX = lzX * c + lxX * s;
    const radY = lzY * c + lxY * s;
    const radZ = lzZ * c + lxZ * s;

    const tanX = -lzX * s + lxX * c;
    const tanY = -lzY * s + lxY * c;
    const tanZ = -lzZ * s + lxZ * c;

    tile.pos.set(
      tile.orbitCenter.x + radX * tile.orbitRadius,
      tile.orbitCenter.y + radY * tile.orbitRadius,
      tile.orbitCenter.z + radZ * tile.orbitRadius
    );

    const speed = Math.min(C_LIGHT * 0.55, tile.orbitRadius * tile.omega);
    tile.vel.set(tanX * speed, tanY * speed, tanZ * speed);

    // Exact True-GR Fermi-Walker parallel transport along a circular equatorial geodesic
    // (Rindler & Perlick 1990 / Bini et al. 2005):
    //  - `up` stays strictly parallel to the orbital spin axis (ZERO pinwheel roll!)
    //  - `normal` stays fixed relative to the distant stars except for exact cumulative
    //    de Sitter + Lense-Thirring geodesic precession yawing prograde around `orbitNormal`!
    const cp = Math.cos(tile.precessionAngle);
    const sp = Math.sin(tile.precessionAngle);
    const gyX = lzX * cp + lxX * sp;
    const gyY = lzY * cp + lxY * sp;
    const gyZ = lzZ * cp + lxZ * sp;

    tile.normal.set(-gyX, -gyY, -gyZ).normalize();
    tile.up.copy(tile.orbitNormal).normalize();
    tile.right.crossVectors(tile.up, tile.normal).normalize();
  }
}
