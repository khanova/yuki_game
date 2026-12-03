import * as THREE from 'three';
import {
  RelativisticPhysicsEngine,
  ObserverRelativityMetrics,
  C_LIGHT,
} from './relativityPhysics';
import { createRelativisticSpaceMaterial } from './relativisticSpaceShader';

export interface SpaceBeaconScreenPos {
  id: 'kerr' | 'stars' | 'bbh' | 'wormhole';
  label: string;
  sublabel: string;
  x: number; // Normalized screen X in [0, 1]
  y: number; // Normalized screen Y in [0, 1]
  visible: boolean;
  distance: number;
  color: string;
}

/**
 * Convert Planck temperature T (K) to Three.js RGB color so dynamic lighting on Yuki's
 * 3D spacesuit genuinely shifts color under Special & General Relativistic Doppler shifts!
 */
function blackbodyToThreeColor(T: number, out: THREE.Color): THREE.Color {
  const t = Math.max(1000, Math.min(45000, T)) / 100.0;
  let r: number;
  let g: number;
  let b: number;
  if (t <= 66.0) {
    r = 1.0;
    g = Math.max(0, Math.min(1, 0.390081578769 * Math.log(Math.max(t, 1.0)) - 0.631841443788));
    b = t <= 19.0 ? 0.0 : Math.max(0, Math.min(1, 0.54320678911 * Math.log(Math.max(t - 10.0, 1.0)) - 1.19625408914));
  } else {
    r = Math.max(0, Math.min(1, 1.29293618606 * Math.pow(t - 60.0, -0.1332047592)));
    g = Math.max(0, Math.min(1, 1.12989086089 * Math.pow(t - 60.0, -0.0755148492)));
    b = 1.0;
  }
  return out.setRGB(r, g, b);
}

/**
 * Space Level Scene & Relativistic Ray-Tracer Manager!
 *
 * Renders:
 *  1. Full-screen exact WebGL2 GR+SR ray-traced cosmos (behind Yuki's 3D spacesuit):
 *     Spinning Kerr Black Hole, Two Merging Binary Black Holes + GW Ripples,
 *     Non-Collapsing 1PN EIH 3-Body Star System, Return Morris-Thorne Wormhole,
 *     and exact Planck blackbody Doppler-shifted + aberrated Starfield & Einstein Starbow!
 *  2. Dynamic Doppler-shifted 3D lighting rig illuminating Yuki's spacesuit & glass helmet.
 *  3. Cherenkov Ion-Drive exhaust plumes trailing Yuki's dorsal PLSS jetpack nozzles!
 *  4. Relativistically-aberrated 3D -> 2D HUD beacon projections so labels lock accurately
 *     onto the aberrated visual positions of every celestial object even at 0.995c!
 */
export class SpaceLevelManager {
  public readonly bgScene = new THREE.Scene();
  public readonly bgCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  public readonly foregroundGroup = new THREE.Group();

  public readonly spaceMat: THREE.ShaderMaterial;

  // Dynamic Doppler-shifted lights illuminating Spacesuit Yuki in the 3D scene
  private readonly starKeyLight = new THREE.DirectionalLight('#fff2da', 2.4);
  private readonly kerrRimLight = new THREE.DirectionalLight('#ffb86c', 1.6);
  private readonly bbhAccentLight = new THREE.DirectionalLight('#7fa4ff', 1.1);
  private readonly spaceAmbient = new THREE.HemisphereLight('#5c82c2', '#1c2440', 0.95);
  private readonly helmetGlowLight = new THREE.PointLight('#d8f4ff', 1.15, 6.5, 1.6);

  // Twin Cherenkov relativistic plasma jet plumes attached in world space behind Yuki
  private readonly plumeLeft: THREE.Mesh;
  private readonly plumeRight: THREE.Mesh;
  private readonly plumeMat: THREE.ShaderMaterial;

  // Expanding light-speed radio sonar wave state (strictly propagates in coordinate time t at speed c!)
  private pingActive = false;
  private pingOrigin = new THREE.Vector3();
  private pingEmitCoordTime = 0;

  public readonly currentGwStrainMat = new THREE.Matrix3();

  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpVel = new THREE.Vector3();
  private readonly tmpPlumeBase = new THREE.Vector3();
  private readonly tmpProjPt = new THREE.Vector3();
  private readonly zeroVec = new THREE.Vector3(0, 0, 0);
  private readonly tmpCol = new THREE.Color();

  constructor() {
    // 1. Full-screen ray-traced cosmos quad
    this.spaceMat = createRelativisticSpaceMaterial();
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.spaceMat);
    quad.frustumCulled = false;
    this.bgScene.add(quad);

    // 2. Relativistic 3D lighting rig for Yuki's spacesuit
    this.foregroundGroup.add(this.starKeyLight);
    this.foregroundGroup.add(this.starKeyLight.target);
    this.foregroundGroup.add(this.kerrRimLight);
    this.foregroundGroup.add(this.kerrRimLight.target);
    this.foregroundGroup.add(this.bbhAccentLight);
    this.foregroundGroup.add(this.bbhAccentLight.target);
    this.foregroundGroup.add(this.spaceAmbient);
    this.foregroundGroup.add(this.helmetGlowLight);

    // 3. Twin glowing Cherenkov ion-drive plasma exhaust cones
    this.plumeMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uThrust: { value: 0.2 },
        uBeta: { value: 0.0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform float uThrust;
        uniform float uBeta;
        varying vec2 vUv;
        void main() {
          // vUv.y = 1 at nozzle base, 0 at exhaust tail tip
          float vy = clamp(vUv.y, 0.0, 1.0);
          float core = pow(max(vy, 1e-4), 1.45) * step(1e-3, vy);
          float flick = 0.80 + 0.20 * sin(uTime * 34.0 - vy * 14.0);
          vec3 cyanIon = vec3(0.28, 0.88, 1.0);
          vec3 cherenkovViolet = vec3(0.68, 0.52, 1.0);
          vec3 whiteCore = vec3(0.95, 0.99, 1.0);
          vec3 col = mix(cyanIon, cherenkovViolet, clamp(uBeta * 1.15, 0.0, 1.0));
          col = mix(col, whiteCore, (vy * vy * vy) * 0.85);
          float alpha = core * flick * clamp(uThrust, 0.05, 1.35) * 0.88;
          gl_FragColor = vec4(col * (1.2 + uBeta * 1.4), alpha);
        }
      `,
    });

    const plumeGeo = new THREE.ConeGeometry(0.11, 1.0, 14, 1, true);
    // Point cone tip along -Z (rearward from Yuki's jetpack!) with base at z = 0
    plumeGeo.rotateX(-Math.PI / 2);
    plumeGeo.translate(0, 0, -0.5);

    this.plumeLeft = new THREE.Mesh(plumeGeo, this.plumeMat);
    this.plumeRight = new THREE.Mesh(plumeGeo, this.plumeMat);
    this.plumeLeft.frustumCulled = false;
    this.plumeRight.frustumCulled = false;
    this.foregroundGroup.add(this.plumeLeft);
    this.foregroundGroup.add(this.plumeRight);

    this.foregroundGroup.visible = false;
  }

  public setActive(active: boolean): void {
    this.foregroundGroup.visible = active;
  }

  public setQualityScale(scale: number): void {
    this.spaceMat.uniforms.uQualityScale.value = scale;
  }

  public triggerRadioSonarPing(origin: THREE.Vector3, emitCoordTime: number): void {
    this.pingActive = true;
    this.pingOrigin.copy(origin);
    this.pingEmitCoordTime = emitCoordTime;
  }

  public resize(width: number, height: number): void {
    this.spaceMat.uniforms.uAspect.value = width / Math.max(1, height);
  }

  /**
   * Synchronize all relativistic ray-tracer uniforms, Doppler-shifted 3D spacesuit lighting,
   * and ion-drive exhaust plumes every frame!
   */
  public update(
    _dtProper: number,
    camera: THREE.PerspectiveCamera,
    yukiGroup: THREE.Object3D,
    yukiPos: THREE.Vector3,
    yukiThrust: number,
    physics: RelativisticPhysicsEngine,
    metrics: ObserverRelativityMetrics
  ): void {
    // 1. Update camera orthonormal basis & FOV for exact pixel ray generation
    camera.updateMatrixWorld();
    const m = camera.matrixWorld.elements;
    this.tmpRight.set(m[0], m[1], m[2]).normalize();
    this.tmpUp.set(m[4], m[5], m[6]).normalize();
    this.tmpFwd.set(-m[8], -m[9], -m[10]).normalize();

    const u = this.spaceMat.uniforms;
    u.uCamPos.value.copy(camera.position);
    u.uCamRight.value.copy(this.tmpRight);
    u.uCamUp.value.copy(this.tmpUp);
    u.uCamForward.value.copy(this.tmpFwd);
    u.uTanHalfFov.value = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
    u.uAspect.value = camera.aspect;
    u.uCoordTime.value = physics.coordTime;
    u.uProperTime.value = physics.properTime;

    u.uBeta.value.copy(metrics.betaVec);
    u.uGamma.value = metrics.gamma;
    u.uObsAlpha.value = metrics.lapseAlpha;
    u.uCLight.value = C_LIGHT;

    // 2. Spinning Kerr Black Hole uniforms
    u.uKerrCenter.value.copy(physics.kerr.center);
    u.uKerrM.value = physics.kerr.massG;
    u.uKerrA.value = physics.kerr.a;
    u.uKerrRHorizon.value = physics.kerr.rHorizon;
    u.uKerrRIsco.value = physics.kerr.rIsco;
    u.uKerrDiskOuter.value = physics.kerr.diskOuterR;
    u.uKerrBasis.value.copy(physics.kerr.basisMatrix);

    // 3. Merging Binary Black Holes uniforms
    u.uBbhCenter.value.copy(physics.bbh.center);
    u.uBbhPos1.value.copy(physics.bbh.pos1);
    u.uBbhPos2.value.copy(physics.bbh.pos2);
    u.uBbhVel1.value.copy(physics.bbh.vel1);
    u.uBbhVel2.value.copy(physics.bbh.vel2);
    u.uBbhM1.value = physics.bbh.m1;
    u.uBbhM2.value = physics.bbh.m2;
    u.uBbhMerged.value = physics.bbh.merged ? 1.0 : 0.0;
    u.uBbhQnmDeform.value = physics.bbh.qnmDeform;
    u.uBbhPhase.value = physics.bbh.orbitalPhase;
    u.uBbhGwAmp.value = physics.bbh.gwStrainScale;
    u.uBbhGwOmega.value = Math.max(0.2, physics.bbh.gwFreqHz * 2.0 * Math.PI);
    u.uBbhBasis.value.copy(physics.bbh.basisMatrix);

    // 4. 3-Body Non-Collapsing Star System (1PN EIH) uniforms
    u.uStarPos0.value.copy(physics.stars[0].pos);
    u.uStarPos1.value.copy(physics.stars[1].pos);
    u.uStarPos2.value.copy(physics.stars[2].pos);
    u.uStarVel0.value.copy(physics.stars[0].vel);
    u.uStarVel1.value.copy(physics.stars[1].vel);
    u.uStarVel2.value.copy(physics.stars[2].vel);
    u.uStarRadii.value.set(physics.stars[0].radius, physics.stars[1].radius, physics.stars[2].radius);
    u.uStarTemps.value.set(physics.stars[0].tempK, physics.stars[1].tempK, physics.stars[2].tempK);
    u.uStarMasses.value.set(physics.stars[0].massG, physics.stars[1].massG, physics.stars[2].massG);

    // 5. Return Morris-Thorne Wormhole uniforms
    u.uWhCenter.value.copy(physics.wormhole.center);
    u.uWhThroat.value = physics.wormhole.throatRadius;
    u.uWhBound.value = physics.wormhole.boundingRadius;

    // 5B. Two Geodesic Zima Blue Monolith Tile uniforms (non-falling GR orbits + local proper time!)
    const z1 = physics.zimaTiles[0];
    u.uZima1Pos.value.copy(z1.pos);
    u.uZima1Vel.value.copy(z1.vel);
    u.uZima1Normal.value.copy(z1.normal);
    u.uZima1Right.value.copy(z1.right);
    u.uZima1Up.value.copy(z1.up);
    u.uZima1Half.value = z1.halfSize;
    u.uZima1Tau.value = z1.properTime;

    const z2 = physics.zimaTiles[1];
    u.uZima2Pos.value.copy(z2.pos);
    u.uZima2Vel.value.copy(z2.vel);
    u.uZima2Normal.value.copy(z2.normal);
    u.uZima2Right.value.copy(z2.right);
    u.uZima2Up.value.copy(z2.up);
    u.uZima2Half.value = z2.halfSize;
    u.uZima2Tau.value = z2.properTime;

    // 6. Expanding light-speed radio sonar wave (strictly r(t) = c * (t_coord - t_emit) under time dilation!)
    if (this.pingActive) {
      const coordAge = Math.max(0, physics.coordTime - this.pingEmitCoordTime);
      const radius = coordAge * C_LIGHT;
      const strength = Math.max(0, 1.0 - coordAge / 5.5);
      u.uPingOrigin.value.copy(this.pingOrigin);
      u.uPingRadius.value = radius;
      u.uPingStrength.value = strength * strength;
      if (strength <= 0.001) {
        this.pingActive = false;
        u.uPingStrength.value = 0;
      }
    }

    // 7. Update Dynamic Relativistic Doppler-Shifted 3D Lights on Yuki's Spacesuit!
    // Light 1: Brightest / nearest of the 3 stars (with exact SR+GR Doppler color & aberrated direction!)
    let bestStar = physics.stars[0];
    let bestScore = -1;
    for (const st of physics.stars) {
      const sc = st.tempK / Math.max(30, st.pos.distanceTo(yukiPos));
      if (sc > bestScore) {
        bestScore = sc;
        bestStar = st;
      }
    }
    this.tmpVel.copy(metrics.betaVec).multiplyScalar(C_LIGHT);
    const starDopp = physics.computeExactDopplerFactor(
      yukiPos,
      this.tmpVel,
      metrics.lapseAlpha,
      bestStar.pos,
      bestStar.vel,
      0.98
    );
    this.starKeyLight.target.position.copy(yukiPos);
    this.starKeyLight.position.copy(yukiPos).addScaledVector(starDopp.aberratedDir, 25);
    this.starKeyLight.target.updateMatrixWorld();
    blackbodyToThreeColor(bestStar.tempK * starDopp.doppler, this.tmpCol);
    this.starKeyLight.color.copy(this.tmpCol);
    this.starKeyLight.intensity = THREE.MathUtils.clamp(2.2 * Math.pow(starDopp.doppler, 0.7), 0.75, 4.4);

    // Light 2: Warm-gold / blueshifted Kerr Black Hole accretion disk rim light!
    const kerrDopp = physics.computeExactDopplerFactor(
      yukiPos,
      this.tmpVel,
      metrics.lapseAlpha,
      physics.kerr.center,
      this.zeroVec,
      0.86
    );
    this.kerrRimLight.target.position.copy(yukiPos);
    this.kerrRimLight.position.copy(yukiPos).addScaledVector(kerrDopp.aberratedDir, 25);
    this.kerrRimLight.target.updateMatrixWorld();
    blackbodyToThreeColor(4800 * kerrDopp.doppler, this.tmpCol);
    this.kerrRimLight.color.copy(this.tmpCol);
    this.kerrRimLight.intensity = THREE.MathUtils.clamp(1.65 * Math.pow(kerrDopp.doppler, 0.65), 0.5, 3.6);

    // Light 3: Electric blue-violet accent from the Merging Binary Black Holes!
    const bbhDopp = physics.computeExactDopplerFactor(
      yukiPos,
      this.tmpVel,
      metrics.lapseAlpha,
      physics.bbh.center,
      this.zeroVec,
      0.86
    );
    this.bbhAccentLight.target.position.copy(yukiPos);
    this.bbhAccentLight.position.copy(yukiPos).addScaledVector(bbhDopp.aberratedDir, 25);
    this.bbhAccentLight.target.updateMatrixWorld();
    this.bbhAccentLight.intensity = THREE.MathUtils.clamp(1.1 * Math.pow(bbhDopp.doppler, 0.6), 0.35, 2.5);

    // Soft interior helmet warm-cyan face light so Yuki's adorable expression ALWAYS reads clearly in deep space!
    const headFwd = this.tmpDir.set(0, 0.25, 1.35).applyQuaternion(yukiGroup.quaternion);
    this.helmetGlowLight.position.copy(yukiPos).add(headFwd);

    // 8. Position & animate Twin Cherenkov Ion-Drive Plasma Exhaust Plumes right behind Yuki's PLSS nozzles
    //    (applying exact retarded TT quadrupole GW tidal strain so nozzles stay flush on Yuki's backpack!)
    physics.computeRetardedGwStrainMatrix3(yukiPos, this.currentGwStrainMat);

    this.plumeMat.uniforms.uTime.value = physics.properTime;
    this.plumeMat.uniforms.uThrust.value = 0.22 + yukiThrust * 1.1 + metrics.beta * 0.75;
    this.plumeMat.uniforms.uBeta.value = metrics.beta;
    const plumeLen = 0.42 + yukiThrust * 1.15 + metrics.beta * 1.85;
    const plumeRad = 0.85 + yukiThrust * 0.35 + metrics.beta * 0.35;

    yukiGroup.updateMatrixWorld();
    const attachPlume = (mesh: THREE.Mesh, localX: number) => {
      this.tmpPlumeBase.set(localX, 0.69, -0.35).applyMatrix4(yukiGroup.matrixWorld);
      this.tmpPlumeBase.sub(yukiPos).applyMatrix3(this.currentGwStrainMat).add(yukiPos);
      mesh.position.copy(this.tmpPlumeBase);
      mesh.quaternion.copy(yukiGroup.quaternion);
      mesh.scale.set(plumeRad, plumeRad, plumeLen);
    };
    attachPlume(this.plumeLeft, 0.21);
    attachPlume(this.plumeRight, -0.21);
  }

  /**
   * Compute relativistically-aberrated 2D HUD beacon positions for all 4 major Space Level
   * landmarks so labels track their EXACT Lorentz-aberrated screen locations even at 0.995c!
   */
  public computeAberratedBeacons(
    camera: THREE.PerspectiveCamera,
    physics: RelativisticPhysicsEngine,
    metrics: ObserverRelativityMetrics
  ): SpaceBeaconScreenPos[] {
    this.tmpVel.copy(metrics.betaVec).multiplyScalar(C_LIGHT);
    const items: Array<{
      id: SpaceBeaconScreenPos['id'];
      label: string;
      sublabel: string;
      pos: THREE.Vector3;
      color: string;
    }> = [
      {
        id: 'kerr',
        label: 'Kerr Black Hole',
        sublabel: `a* = ${physics.kerr.spinDimless.toFixed(2)}`,
        pos: physics.kerr.center,
        color: '#ffcf7d',
      },
      {
        id: 'stars',
        label: '3-Body Star System',
        sublabel: '1PN EIH Stable',
        pos: physics.starsBarycenter,
        color: '#9ee8ff',
      },
      {
        id: 'bbh',
        label: 'Merging Black Holes',
        sublabel: physics.bbh.phase.toUpperCase(),
        pos: physics.bbh.center,
        color: '#c29eff',
      },
      {
        id: 'wormhole',
        label: 'Morris-Thorne Wormhole',
        sublabel: 'Return to Ocean',
        pos: physics.wormhole.center,
        color: '#6df7d8',
      },
    ];

    const out: SpaceBeaconScreenPos[] = [];

    for (const item of items) {
      const dopp = physics.computeExactDopplerFactor(
        camera.position,
        this.tmpVel,
        metrics.lapseAlpha,
        item.pos,
        this.zeroVec,
        1.0
      );
      // Place projected marker along the EXACT aberrated apparent direction!
      this.tmpProjPt.copy(camera.position).addScaledVector(dopp.aberratedDir, 100.0);
      this.tmpProjPt.project(camera);

      const inFront = this.tmpProjPt.z >= -1.0 && this.tmpProjPt.z <= 1.0;
      const sx = (this.tmpProjPt.x + 1.0) * 0.5;
      const sy = (1.0 - this.tmpProjPt.y) * 0.5;
      const onScreen = inFront && sx > 0.04 && sx < 0.96 && sy > 0.06 && sy < 0.90;

      out.push({
        id: item.id,
        label: item.label,
        sublabel: item.sublabel,
        x: sx,
        y: sy,
        visible: onScreen && dopp.dist > 28,
        distance: dopp.dist,
        color: item.color,
      });
    }
    return out;
  }
}
