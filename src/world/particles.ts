import * as THREE from 'three';
import { SharedOceanUniforms } from '../shaders/toonMaterial';

interface BubbleParticle {
  active: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  age: number;
  life: number;
  size: number;
  kind: 'bubble' | 'splash' | 'ink';
}

interface SonarRing {
  mesh: THREE.Mesh;
  age: number;
  life: number;
  active: boolean;
}

export class OceanParticles {
  public readonly group = new THREE.Group();

  private readonly maxParticles = 520;
  private readonly particles: BubbleParticle[] = [];
  private readonly bubbleInst: THREE.InstancedMesh;
  private readonly splashInst: THREE.InstancedMesh;
  private readonly inkInst: THREE.InstancedMesh;
  private readonly planktonPoints: THREE.Points;
  private readonly sonarRings: SonarRing[] = [];
  private readonly dummy = new THREE.Object3D();

  constructor() {
    // 1. Ambient luminous drifting plankton / marine snow motes (950 motes wrapping around Yuki!)
    const pCount = 1150;
    const pPos = new Float32Array(pCount * 3);
    const pPhase = new Float32Array(pCount);
    for (let i = 0; i < pCount; i++) {
      pPos[i * 3 + 0] = (Math.random() - 0.5) * 110;
      pPos[i * 3 + 1] = -Math.random() * 38 - 0.5;
      pPos[i * 3 + 2] = (Math.random() - 0.5) * 110;
      pPhase[i] = Math.random() * Math.PI * 2;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    pGeo.setAttribute('aPhase', new THREE.BufferAttribute(pPhase, 1));

    const pMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: SharedOceanUniforms.uTime,
        uCenter: { value: new THREE.Vector3() },
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
      },
      vertexShader: /* glsl */ `
        attribute float aPhase;
        uniform float uTime;
        uniform vec3 uCenter;
        varying float vAlpha;
        void main() {
          vec3 p = position;
          // Wrap cleanly around player in 90m box
          p.x = mod(p.x - uCenter.x + 45.0, 90.0) - 45.0 + uCenter.x;
          p.z = mod(p.z - uCenter.z + 45.0, 90.0) - 45.0 + uCenter.z;
          p.x += sin(uTime * 0.45 + aPhase) * 0.8;
          p.y += cos(uTime * 0.32 + aPhase * 1.3) * 0.5;
          p.z += cos(uTime * 0.40 + aPhase * 0.8) * 0.8;

          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          float dist = length(mv.xyz);
          gl_PointSize = clamp((135.0 / max(dist, 1.5)) * (0.65 + 0.35 * sin(uTime * 1.8 + aPhase)), 1.5, 9.0);
          vAlpha = smoothstep(46.0, 10.0, dist) * smoothstep(0.0, -0.8, p.y) * (0.45 + 0.35 * sin(uTime * 1.4 + aPhase));
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uCameraUnderWater;
        varying float vAlpha;
        void main() {
          float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
          if (uwMix < 0.01) discard;
          vec2 uv = gl_PointCoord - 0.5;
          float d = length(uv);
          if (d > 0.5) discard;
          float glow = smoothstep(0.5, 0.08, d);
          vec3 col = mix(vec3(0.45, 0.94, 1.0), vec3(1.0, 0.96, 0.78), glow * 0.45);
          gl_FragColor = vec4(col, glow * vAlpha * 0.65 * uwMix);
        }
      `,
    });
    this.planktonPoints = new THREE.Points(pGeo, pMat);
    this.planktonPoints.frustumCulled = false;
    this.group.add(this.planktonPoints);

    // 2. Pooled dynamic 3D Bubble, Splash Spray & Octopus Ink Puff InstancedMeshes!
    const sphereGeo = new THREE.SphereGeometry(1, 10, 8);

    const bubbleMat = new THREE.MeshToonMaterial({
      color: '#d8fbff',
      emissive: '#6ce8ff',
      emissiveIntensity: 0.45,
      transparent: true,
      opacity: 0.72,
      fog: false,
    });
    const splashMat = new THREE.MeshBasicMaterial({
      color: '#cceeff',
      transparent: true,
      opacity: 0.76,
      fog: false,
    });
    const inkMat = new THREE.MeshToonMaterial({
      color: '#1b1638',
      emissive: '#26184c',
      emissiveIntensity: 0.25,
      transparent: true,
      opacity: 0.82,
      fog: false,
    });

    this.bubbleInst = new THREE.InstancedMesh(sphereGeo, bubbleMat, this.maxParticles);
    this.splashInst = new THREE.InstancedMesh(sphereGeo, splashMat, this.maxParticles);
    this.inkInst = new THREE.InstancedMesh(sphereGeo, inkMat, 96);

    for (const inst of [this.bubbleInst, this.splashInst, this.inkInst]) {
      inst.frustumCulled = false;
      inst.count = 0;
      this.group.add(inst);
    }

    for (let i = 0; i < this.maxParticles; i++) {
      this.particles.push({
        active: false,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        age: 0,
        life: 1,
        size: 0.1,
        kind: 'bubble',
      });
    }

    // 3. Expanding glowing BotW Sonar-Bark Rings!
    const ringGeo = new THREE.TorusGeometry(1.0, 0.045, 10, 48);
    for (let i = 0; i < 4; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: '#88f8ff',
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        fog: false,
      });
      const mesh = new THREE.Mesh(ringGeo, mat);
      mesh.visible = false;
      this.group.add(mesh);
      this.sonarRings.push({ mesh, age: 0, life: 1.4, active: false });
    }
  }

  private spawn(
    kind: 'bubble' | 'splash' | 'ink',
    pos: THREE.Vector3,
    vel: THREE.Vector3,
    size: number,
    life: number
  ): void {
    for (let i = 0; i < this.maxParticles; i++) {
      const p = this.particles[i];
      if (!p.active) {
        p.active = true;
        p.kind = kind;
        p.pos.copy(pos);
        p.vel.copy(vel);
        p.size = size;
        p.age = 0;
        p.life = life;
        return;
      }
    }
  }

  public spawnBubble(pos: THREE.Vector3, vel?: THREE.Vector3, size = 0.09, life = 2.4): void {
    const v = vel
      ? vel.clone()
      : new THREE.Vector3((Math.random() - 0.5) * 0.6, 0.9 + Math.random() * 1.1, (Math.random() - 0.5) * 0.6);
    this.spawn('bubble', pos, v, size, life);
  }

  public spawnSplashBurst(pos: THREE.Vector3, intensity = 1.0): void {
    const count = Math.round(20 * intensity);
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = (1.6 + Math.random() * 4.2) * intensity;
      const vel = new THREE.Vector3(
        Math.cos(ang) * spd,
        (2.8 + Math.random() * 4.4) * intensity,
        Math.sin(ang) * spd
      );
      const p = pos.clone();
      p.y = Math.max(p.y, 0.08);
      this.spawn('splash', p, vel, (0.045 + Math.random() * 0.065) * Math.min(intensity, 1.25), 0.65 + Math.random() * 0.5);
    }
    // Underwater bubble cascade below splash
    const bCount = Math.round(14 * intensity);
    for (let i = 0; i < bCount; i++) {
      const p = pos.clone();
      p.x += (Math.random() - 0.5) * 1.8;
      p.y = -0.3 - Math.random() * 1.4;
      p.z += (Math.random() - 0.5) * 1.8;
      this.spawnBubble(p, new THREE.Vector3((Math.random() - 0.5) * 1.4, -1.2 + Math.random() * 0.8, (Math.random() - 0.5) * 1.4), 0.08 + Math.random() * 0.1, 1.8 + Math.random());
    }
  }

  public spawnInkCloud(pos: THREE.Vector3): void {
    for (let i = 0; i < 22; i++) {
      const dir = new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).normalize();
      const vel = dir.multiplyScalar(0.8 + Math.random() * 2.2);
      this.spawn('ink', pos.clone(), vel, 0.18 + Math.random() * 0.28, 2.2 + Math.random() * 1.3);
    }
  }

  public spawnSonarRing(pos: THREE.Vector3, lookDir: THREE.Vector3, colorHex = '#7cf8ff'): void {
    for (const r of this.sonarRings) {
      if (!r.active) {
        r.active = true;
        r.age = 0;
        r.life = 1.35;
        r.mesh.visible = true;
        r.mesh.position.copy(pos);
        r.mesh.lookAt(pos.clone().add(lookDir));
        r.mesh.scale.setScalar(0.4);
        (r.mesh.material as THREE.MeshBasicMaterial).color.set(colorHex);
        return;
      }
    }
  }

  public update(dt: number, playerPos: THREE.Vector3, cameraPos?: THREE.Vector3): void {
    (this.planktonPoints.material as THREE.ShaderMaterial).uniforms.uCenter.value.copy(playerPos);

    let bCount = 0;
    let sCount = 0;
    let iCount = 0;

    for (let i = 0; i < this.maxParticles; i++) {
      const p = this.particles[i];
      if (!p.active) continue;
      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }
      const u = p.age / p.life;

      if (p.kind === 'bubble') {
        p.vel.y += (2.4 - p.vel.y) * dt * 1.8;
        p.vel.x *= Math.exp(-dt * 1.6);
        p.vel.z *= Math.exp(-dt * 1.6);
        p.pos.addScaledVector(p.vel, dt);
        p.pos.x += Math.sin(p.age * 7.0 + i) * dt * 0.25;
        if (p.pos.y > -0.05) {
          p.active = false;
          continue;
        }
        const sc = p.size * Math.sin(Math.min(u * 4.5, 1.0) * Math.PI * 0.5) * (1.0 - Math.max(0, u - 0.75) * 4.0);
        this.dummy.position.copy(p.pos);
        this.dummy.scale.setScalar(Math.max(sc, 0.001));
        this.dummy.updateMatrix();
        this.bubbleInst.setMatrixAt(bCount++, this.dummy.matrix);
      } else if (p.kind === 'splash') {
        p.vel.y -= 14.5 * dt;
        p.pos.addScaledVector(p.vel, dt);
        if (p.pos.y < -0.2 && p.vel.y < 0) {
          p.active = false;
          continue;
        }
        // Never let a giant splash droplet block the camera lens!
        if (cameraPos && p.pos.distanceToSquared(cameraPos) < 4.8) {
          continue;
        }
        const sc = p.size * (1.0 - u * 0.72);
        this.dummy.position.copy(p.pos);
        this.dummy.scale.set(sc * 0.85, sc * 1.25, sc * 0.85);
        this.dummy.updateMatrix();
        this.splashInst.setMatrixAt(sCount++, this.dummy.matrix);
      } else if (p.kind === 'ink' && iCount < 96) {
        p.vel.multiplyScalar(Math.exp(-dt * 1.4));
        p.vel.y += dt * 0.15;
        p.pos.addScaledVector(p.vel, dt);
        const sc = p.size * (0.6 + u * 2.2) * (1.0 - u * u);
        this.dummy.position.copy(p.pos);
        this.dummy.scale.setScalar(Math.max(sc, 0.001));
        this.dummy.updateMatrix();
        this.inkInst.setMatrixAt(iCount++, this.dummy.matrix);
      }
    }

    this.bubbleInst.count = bCount;
    this.bubbleInst.instanceMatrix.needsUpdate = true;
    this.splashInst.count = sCount;
    this.splashInst.instanceMatrix.needsUpdate = true;
    this.inkInst.count = iCount;
    this.inkInst.instanceMatrix.needsUpdate = true;

    // Update sonar rings
    for (const r of this.sonarRings) {
      if (!r.active) continue;
      r.age += dt;
      if (r.age >= r.life) {
        r.active = false;
        r.mesh.visible = false;
        continue;
      }
      const u = r.age / r.life;
      const sc = 0.5 + u * 18.0;
      r.mesh.scale.setScalar(sc);
      const mat = r.mesh.material as THREE.MeshBasicMaterial;
      mat.opacity = Math.sin(u * Math.PI) * 0.75 * (1.0 - u * 0.5);
    }
  }

  public setLowPowerMode(enabled: boolean): void {
    this.planktonPoints.geometry.setDrawRange(0, enabled ? 650 : 1150);
  }
}
