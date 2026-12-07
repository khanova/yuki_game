import * as THREE from 'three';
import { YukiController } from './entities/yukiController';
import { WormholeCave } from './world/wormholeCave';
import { RelativisticPhysicsEngine } from './space/relativityPhysics';

export interface ViewPresetDeps {
  yuki: YukiController;
  wormholeCave: WormholeCave;
  physics: RelativisticPhysicsEngine;
  applyLevelSwitch: (toSpace: boolean) => void;
  aimCameraAt: (target: THREE.Vector3) => void;
  onStartFromPreset: () => void;
}

/**
 * Applies optional URL query-parameter view presets (`?view=wormhole | locked-cave |
 * space | kerr | bbh | stars | relspeed | seam-check | timedilation`) for direct
 * inspection and photography of Ocean & Space landmarks.
 */
export function applyViewPreset(viewParam: string | null, deps: ViewPresetDeps): void {
  if (!viewParam) return;
  const { yuki, wormholeCave, physics, applyLevelSwitch, aimCameraAt, onStartFromPreset } = deps;

  const startOverlay = document.getElementById('title-overlay');
  const hudLayer = document.getElementById('hud-layer');
  if (startOverlay) startOverlay.classList.add('hidden');
  if (hudLayer) hudLayer.style.display = 'block';
  onStartFromPreset();
  yuki.setControlActive(true);

  if (viewParam === 'wormhole') {
    wormholeCave.grantLatticeKeys(true);
    const p = wormholeCave.localToWorld(0, 5.4);
    const targetYaw = Math.atan2(
      wormholeCave.wormholeWorldPos.x - p.x,
      wormholeCave.wormholeWorldPos.z - p.z
    );
    yuki.setSpaceMode(false, new THREE.Vector3(p.x, -8.2, p.z), targetYaw);
    aimCameraAt(wormholeCave.wormholeWorldPos);
    yuki.camPitch = 0.04;
  } else if (viewParam === 'locked-cave') {
    // Outside the grand submerged Wormhole Cave archway showing the locked Post-Quantum Lattice Seal!
    const p = wormholeCave.localToWorld(-0.4, 24.5);
    const mouth = wormholeCave.localToWorld(-0.45, 17.6);
    const targetYaw = Math.atan2(mouth.x - p.x, mouth.z - p.z);
    yuki.setSpaceMode(false, new THREE.Vector3(p.x, -7.6, p.z), targetYaw);
    aimCameraAt(new THREE.Vector3(mouth.x, -7.6, mouth.z));
    yuki.camPitch = 0.04;
  } else if (viewParam === 'space') {
    wormholeCave.grantLatticeKeys(true);
    applyLevelSwitch(true);
  } else if (viewParam === 'kerr') {
    wormholeCave.grantLatticeKeys(true);
    applyLevelSwitch(true);
    const k = physics.kerr.center;
    yuki.setSpaceMode(true, new THREE.Vector3(k.x, k.y + 85, k.z + 360), Math.PI);
    aimCameraAt(k);
  } else if (viewParam === 'bbh') {
    wormholeCave.grantLatticeKeys(true);
    applyLevelSwitch(true);
    // Fast-forward slightly into graceful inspiral (full Peters 1964 inspiral takes ~22.2 min!)
    physics.stepCosmos(95.0);
    const b = physics.bbh.center;
    const tile2 = physics.zimaTiles[1];
    // Position Yuki cleanly opposite Tile #2 across the Merging Black Holes so both BHs frame the orbiting tile & robot!
    const toTile = tile2.pos.clone().sub(b).normalize();
    const spawnPos = b
      .clone()
      .addScaledVector(toTile, -395)
      .addScaledVector(physics.bbh.orbitNormal, 130);
    const yaw = Math.atan2(b.x - spawnPos.x, b.z - spawnPos.z);
    yuki.setSpaceMode(true, spawnPos, yaw);
    aimCameraAt(b);
  } else if (viewParam === 'bbh-edge') {
    // Dead edge-on orbital-plane view of the Merging Binary Black Holes (~720u away!)
    wormholeCave.grantLatticeKeys(true);
    applyLevelSwitch(true);
    const b = physics.bbh.center;
    const e = physics.bbh.basisMatrix.elements;
    // Local Z axis in world space lies strictly in the BBH orbital plane (loc.y === 0!)
    const inPlaneDir = new THREE.Vector3(e[2], e[5], e[8]).normalize();
    const spawnPos = b.clone().addScaledVector(inPlaneDir, 720);
    const yaw = Math.atan2(b.x - spawnPos.x, b.z - spawnPos.z);
    yuki.setSpaceMode(true, spawnPos, yaw);
    aimCameraAt(b);
  } else if (viewParam === 'stars') {
    wormholeCave.grantLatticeKeys(true);
    applyLevelSwitch(true);
    const s = physics.starsBarycenter;
    yuki.setSpaceMode(true, new THREE.Vector3(s.x + 1850, s.y + 850, s.z + 2400), -Math.PI * 0.75);
    aimCameraAt(s);
  } else if (viewParam === 'relspeed') {
    wormholeCave.grantLatticeKeys(true);
    applyLevelSwitch(true);
    yuki.setSpaceMode(true, new THREE.Vector3(-420, 120, 480), Math.PI * 0.95);
    yuki.geodesicFreeFall = true;
    yuki.fourVelSpatial.set(-0.65, 0.08, -3.55); // beta = 0.963c, gamma = 3.74!
    aimCameraAt(new THREE.Vector3(-850, 120, -1450));
  } else if (viewParam === 'seam-check') {
    // High-speed distant angle looking directly across KERR_BOUND toward the 3-Body Star System
    wormholeCave.grantLatticeKeys(true);
    applyLevelSwitch(true);
    yuki.setSpaceMode(true, new THREE.Vector3(1200, 140, -2800), 0.55);
    yuki.geodesicFreeFall = true;
    yuki.fourVelSpatial.set(-2.9, 0.1, -1.9); // beta = 0.959c!
    aimCameraAt(physics.starsBarycenter);
  } else if (viewParam === 'timedilation') {
    // Hovering steadily inside Kerr's Ergosphere (r ~ 48.5 -> GR 1/alpha ~ 3.5x gravitational time dilation & blueshift!)
    wormholeCave.grantLatticeKeys(true);
    applyLevelSwitch(true);
    const k = physics.kerr.center;
    yuki.setSpaceMode(true, new THREE.Vector3(k.x + 47.2, k.y + 2.4, k.z + 9.6), Math.PI);
    aimCameraAt(physics.starsBarycenter);
  }
}
