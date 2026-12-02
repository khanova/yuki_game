import * as THREE from 'three';
import { SharedOceanUniforms } from '../shaders/toonMaterial';

export class SkyAndLights {
  public readonly group = new THREE.Group();
  public readonly sunLight: THREE.DirectionalLight;
  public readonly hemiLight: THREE.HemisphereLight;
  public readonly skyMesh: THREE.Mesh;
  private readonly cloudGroup = new THREE.Group();
  private readonly cloudMat: THREE.MeshToonMaterial;
  private readonly horizonIslandsGroup = new THREE.Group();

  constructor(scene: THREE.Scene) {
    // 1. BotW Stylized Anime Sky Dome (gradient zenith -> turquoise horizon + glowing sun disc!)
    const skyGeo = new THREE.SphereGeometry(420, 40, 24);
    const skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        uSunDir: SharedOceanUniforms.uSunDir,
        uTime: SharedOceanUniforms.uTime,
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
        uUnderwaterFogColor: SharedOceanUniforms.uUnderwaterFogColor,
        uDeepFogColor: SharedOceanUniforms.uDeepFogColor,
      },
      vertexShader: /* glsl */ `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          vec4 wp = modelMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uSunDir;
        uniform float uTime;
        uniform float uCameraUnderWater;
        uniform vec3 uUnderwaterFogColor;
        uniform vec3 uDeepFogColor;
        varying vec3 vDir;

        void main() {
          vec3 d = normalize(vDir);
          vec3 L = normalize(uSunDir);

          // 1. Vibrant Zelda BotW Daytime Anime Sky!
          float h = clamp(d.y, 0.0, 1.0);
          vec3 zenith = vec3(0.06, 0.34, 0.84);
          vec3 midSky = vec3(0.18, 0.62, 0.94);
          vec3 horizon = vec3(0.50, 0.82, 0.97);
          vec3 belowHoriz = vec3(0.06, 0.38, 0.66);

          vec3 aboveCol = mix(horizon, midSky, smoothstep(0.0, 0.30, h));
          aboveCol = mix(aboveCol, zenith, smoothstep(0.24, 0.85, h));
          if (d.y < 0.0) {
            aboveCol = mix(horizon, belowHoriz, smoothstep(0.0, -0.15, d.y));
          }

          // Warm sunlit anime horizon glow + crisp bright sun disc
          float sdot = max(dot(d, L), 0.0);
          aboveCol += vec3(1.0, 0.90, 0.68) * pow(sdot, 12.0) * 0.28;
          aboveCol += vec3(1.0, 0.98, 0.88) * smoothstep(0.995, 0.9988, sdot) * 1.35;

          // 2. Luminous Shallow-Matched Underwater Surround Dome (matches uUnderwaterFogColor at horizon,
          //    deepening smoothly downward toward uDeepFogColor instead of snapping to dark navy!)
          vec3 uwZenith = uUnderwaterFogColor * 1.32 + vec3(0.05, 0.14, 0.16);
          vec3 uwCol = d.y >= 0.0
            ? mix(uUnderwaterFogColor, uwZenith, smoothstep(0.0, 0.65, d.y))
            : mix(uUnderwaterFogColor, uDeepFogColor, smoothstep(0.0, -0.55, d.y));
          float sunH = pow(sdot, 8.0);
          uwCol += vec3(0.28, 0.72, 0.80) * sunH * 0.42;

          vec3 col = mix(aboveCol, uwCol, clamp(uCameraUnderWater, 0.0, 1.0));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    this.skyMesh = new THREE.Mesh(skyGeo, skyMat);
    this.group.add(this.skyMesh);

    // 2. Fluffy Painterly Anime Cumulus Clouds ringing the sunlit horizon!
    this.cloudMat = new THREE.MeshToonMaterial({
      color: '#ffffff',
      emissive: '#d8f0ff',
      emissiveIntensity: 0.25,
      transparent: true,
      opacity: 1.0,
      fog: false,
    });
    const cloudMat = this.cloudMat;
    const puffGeo = new THREE.SphereGeometry(1, 14, 10);
    for (let i = 0; i < 18; i++) {
      const ang = (i / 18) * Math.PI * 2 + (i % 3) * 0.14;
      const dist = 210 + (i % 4) * 32;
      const y = 38 + (i % 5) * 12;
      const cluster = new THREE.Group();
      cluster.position.set(Math.cos(ang) * dist, y, Math.sin(ang) * dist);
      cluster.lookAt(0, y, 0);

      const puffCount = 5 + (i % 3);
      for (let p = 0; p < puffCount; p++) {
        const m = new THREE.Mesh(puffGeo, cloudMat);
        const rx = 10 + ((i * 7 + p * 11) % 9);
        const ry = rx * (0.52 + (p % 2) * 0.18);
        const rz = rx * 0.65;
        m.scale.set(rx, ry, rz);
        m.position.set((p - (puffCount - 1) * 0.5) * 9.5, (p === Math.floor(puffCount / 2) ? 4.5 : 0) + (p % 2) * 2.2, (p % 3 - 1) * 3.0);
        cluster.add(m);
      }
      this.cloudGroup.add(cluster);
    }
    this.group.add(this.cloudGroup);

    // 3. Distant Misty Japanese Archipelago Mountain-Island Silhouettes on the Far Horizon!
    // Low-slung organic multi-peak volcanic ridges that dissolve softly into horizon sea-haze!
    const mountainMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: true,
      uniforms: {
        uSunDir: SharedOceanUniforms.uSunDir,
        uSkyFogColor: SharedOceanUniforms.uSkyFogColor,
        uCameraUnderWater: SharedOceanUniforms.uCameraUnderWater,
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorldPos;
        varying vec3 vNormal;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vNormal = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uSunDir;
        uniform vec3 uSkyFogColor;
        uniform float uCameraUnderWater;
        varying vec3 vWorldPos;
        varying vec3 vNormal;
        void main() {
          vec3 N = normalize(vNormal);
          vec3 L = normalize(uSunDir);
          float ndl = dot(N, L) * 0.5 + 0.5;
          // Painterly misty BotW distant mountain palette (soft cerulean-teal shadow -> warm sunlit ridge)
          vec3 shadowCol = vec3(0.32, 0.59, 0.77);
          vec3 litCol    = vec3(0.46, 0.75, 0.88);
          vec3 col = mix(shadowCol, litCol, smoothstep(0.38, 0.62, ndl));
          // Vertical coastal sea-mist gradient: base melts softly into the bright horizon haze!
          float mistBase = 1.0 - smoothstep(-0.5, 11.5, vWorldPos.y);
          vec3 horizonMist = mix(uSkyFogColor, vec3(0.62, 0.87, 0.97), 0.45);
          col = mix(col, horizonMist, mistBase * 0.78 + 0.22);
          float alpha = smoothstep(-1.5, 1.2, vWorldPos.y) * 0.88 * (1.0 - clamp(uCameraUnderWater, 0.0, 1.0));
          gl_FragColor = vec4(col, alpha);
        }
      `,
    });

    const buildDistantRidgeGeo = (seed: number, peaks: Array<{ u: number; h: number; w: number }>): THREE.BufferGeometry => {
      // Elongated organic multi-peak coastal mountain island (centered at origin, resting cleanly at y = -2)
      const segX = 40;
      const segZ = 16;
      const geo = new THREE.PlaneGeometry(2.0, 1.0, segX, segZ);
      geo.rotateX(-Math.PI / 2);
      const pa = geo.attributes.position;
      for (let i = 0; i < pa.count; i++) {
        const ux = pa.getX(i); // [-1, +1] along island length
        const uz = pa.getZ(i) * 2.0; // [-1, +1] across island width
        const radial = Math.min(1, Math.hypot(ux, uz));
        const edgeEnv = Math.pow(Math.max(0, 1 - radial * radial), 1.15);
        let elev = 0;
        for (const p of peaks) {
          const dx = (ux - p.u) / p.w;
          const dz = uz / 0.72;
          elev += p.h * Math.exp(-(dx * dx + dz * dz));
        }
        // Subtle organic ridge crinkles
        elev += 0.08 * Math.sin(ux * 9.0 + seed) * Math.cos(uz * 5.0 + seed * 0.7) * edgeEnv;
        const y = Math.max(-0.15, elev * edgeEnv - 0.06);
        pa.setY(i, y);
      }
      geo.computeVertexNormals();
      return geo;
    };

    const ridgeConfigs = [
      {
        ang: 0.42, dist: 320, sx: 68, sy: 19, sz: 42,
        peaks: [{ u: -0.32, h: 0.78, w: 0.38 }, { u: 0.18, h: 1.0, w: 0.34 }, { u: 0.56, h: 0.45, w: 0.28 }],
      },
      {
        ang: 1.95, dist: 345, sx: 82, sy: 24, sz: 48,
        peaks: [{ u: -0.42, h: 0.62, w: 0.34 }, { u: 0.02, h: 1.0, w: 0.36 }, { u: 0.45, h: 0.68, w: 0.32 }],
      },
      {
        ang: 3.55, dist: 330, sx: 64, sy: 17, sz: 38,
        peaks: [{ u: -0.25, h: 0.95, w: 0.42 }, { u: 0.32, h: 0.65, w: 0.35 }],
      },
      {
        ang: 5.05, dist: 340, sx: 76, sy: 21, sz: 44,
        peaks: [{ u: -0.45, h: 0.55, w: 0.30 }, { u: -0.05, h: 0.92, w: 0.36 }, { u: 0.42, h: 0.78, w: 0.34 }],
      },
    ];

    ridgeConfigs.forEach((rc, idx) => {
      const geo = buildDistantRidgeGeo(idx * 3.1 + 1.0, rc.peaks);
      const m = new THREE.Mesh(geo, mountainMat);
      m.position.set(Math.cos(rc.ang) * rc.dist, -1.2, Math.sin(rc.ang) * rc.dist);
      m.rotation.y = -rc.ang + Math.PI * 0.5;
      m.scale.set(rc.sx, rc.sy, rc.sz);
      this.horizonIslandsGroup.add(m);
    });
    this.group.add(this.horizonIslandsGroup);

    // 4. Primary Sun Directional Light with crisp 2048x2048 Shadow Map following Yuki!
    this.sunLight = new THREE.DirectionalLight('#fff2d4', 2.05);
    this.sunLight.position.copy(SharedOceanUniforms.uSunDir.value).multiplyScalar(75);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 5;
    this.sunLight.shadow.camera.far = 180;
    const d = 48;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0018;
    this.sunLight.shadow.normalBias = 0.08;
    scene.add(this.sunLight);
    scene.add(this.sunLight.target);

    // 5. Ocean-Sky Hemisphere Ambient Fill Light
    this.hemiLight = new THREE.HemisphereLight('#7ce2ff', '#164c72', 0.95);
    scene.add(this.hemiLight);

    scene.add(this.group);
  }

  public update(
    cameraPos: THREE.Vector3,
    playerPos: THREE.Vector3,
    dt: number,
    camUnder: number,
    camDepth: number
  ): void {
    // Keep sky dome centered on camera
    this.skyMesh.position.copy(cameraPos);
    // Gently drift clouds
    this.cloudGroup.rotation.y += dt * 0.0055;

    // Fade surface-only sky elements (clouds & distant horizon ridges) smoothly out ONLY once
    // the camera genuinely submerges below the live ocean wave surface — zero sudden popping!
    const surfaceVis = 1.0 - THREE.MathUtils.clamp(camUnder, 0, 1);
    this.cloudMat.opacity = surfaceVis;
    const showSurfaceSky = surfaceVis > 0.005;
    this.cloudGroup.visible = showSurfaceSky;
    this.horizonIslandsGroup.visible = showSurfaceSky;

    // Keep shadow frustum tightly centered around Yuki for ultra-sharp shadows on GB10!
    this.sunLight.target.position.set(playerPos.x, Math.min(playerPos.y, 0), playerPos.z);
    this.sunLight.position
      .copy(this.sunLight.target.position)
      .addScaledVector(SharedOceanUniforms.uSunDir.value, 72);
    this.sunLight.target.updateMatrixWorld();

    // Smoothly interpolate light intensity across the live waterline & ocean depth
    const atten = Math.exp(-Math.max(0, camDepth) * 0.025);
    this.sunLight.intensity = THREE.MathUtils.lerp(2.15, 1.55 + 0.55 * atten, camUnder);
    this.hemiLight.intensity = THREE.MathUtils.lerp(0.92, 0.88 + 0.22 * atten, camUnder);
  }
}
