import * as THREE from 'three';

/**
 * Full-Screen Exact Morris-Thorne Geodesic Throat Traversal Renderer!
 *
 * When Yuki swims into the traversable wormhole throat (l: +L -> 0 -> -L for Ocean -> Space,
 * or l: -L -> 0 -> +L for Space -> Ocean), this overlay integrates the exact Ellis-Bronnikov /
 * Morris-Thorne null geodesic equations per pixel with camera proper radial coordinate l_cam
 * continuously sweeping through l = 0!
 *
 * Visually, you literally watch the Ocean Cave wrap behind you into a shrinking Einstein-ring
 * sphere while the Relativistic Space Universe expands ahead of you to encompass 360 degrees!
 */
export class WormholeTransitionOverlay {
  public readonly scene = new THREE.Scene();
  public readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  private readonly mat: THREE.ShaderMaterial;
  private active = false;
  private warmedUp = false;
  private progress = 0; // 0 -> 1 over duration
  private duration = 1.45;
  private direction: 'to-space' | 'to-ocean' = 'to-space';
  private midpointFired = false;
  private onMidpoint: (() => void) | null = null;
  private onComplete: (() => void) | null = null;

  constructor() {
    this.mat = new THREE.ShaderMaterial({
      transparent: true,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uTime: { value: 0 },
        uAspect: { value: window.innerWidth / Math.max(1, window.innerHeight) },
        uCameraL: { value: 7.0 }, // Proper radial coordinate l sweeping smoothly through 0!
        uThroatB0: { value: 2.35 },
        uAlpha: { value: 0.0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = vec4(position.xy, 0.0, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        precision highp float;
        varying vec2 vUv;
        uniform float uTime;
        uniform float uAspect;
        uniform float uCameraL;
        uniform float uThroatB0;
        uniform float uAlpha;

        float hash31(vec3 p) {
          p = fract(p * 0.1031);
          p += dot(p, p.yzx + 33.33);
          return fract((p.x + p.y) * p.z);
        }
        float noise3(vec3 p) {
          vec3 i = floor(p);
          vec3 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x),
                mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
            mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
                mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
            f.z
          );
        }

        vec3 mtDeriv(vec3 st, float B, float b0sq) {
          float l = st.x;
          float r2 = b0sq + l * l;
          return vec3(st.y, (B * B * l) / (r2 * r2), B / r2);
        }

        vec3 sampleOceanSide(vec3 d) {
          float n = noise3(d * 6.0);
          vec3 rock = mix(vec3(0.05, 0.11, 0.22), vec3(0.16, 0.30, 0.45), n);
          float pool = smoothstep(0.25, -0.35, d.y);
          vec3 aqua = vec3(0.12, 0.65, 0.85) * pool * 0.85;
          float crystals = pow(max(1e-5, noise3(d * 11.0)), 4.2);
          return rock + aqua + vec3(0.45, 0.78, 1.0) * crystals * 2.8;
        }

        vec3 sampleSpaceSide(vec3 d) {
          vec3 col = vec3(0.005, 0.009, 0.024);
          float gDot = dot(d, normalize(vec3(0.24, 0.84, 0.48))) * 3.8;
          float gal = exp(-(gDot * gDot));
          col += gal * vec3(0.14, 0.16, 0.30) * (0.4 + 0.6 * noise3(d * 5.0));
          vec3 cell = floor(d * 140.0);
          vec3 f = fract(d * 140.0) - 0.5;
          float r = hash31(cell);
          if (r > 0.945) {
            float star = exp(-dot(f, f) * 44.0);
            col += mix(vec3(1.0, 0.78, 0.55), vec3(0.65, 0.85, 1.0), hash31(cell + vec3(4.1))) * star * 2.4;
          }
          // Glowing distant Kerr disk hint dead ahead (-Z)!
          float kAng = acos(clamp(dot(d, vec3(0.0, 0.04, -0.999)), -1.0, 1.0));
          col += vec3(1.0, 0.74, 0.40) * exp(-kAng * 12.0) * 1.1;
          return col;
        }

        void main() {
          if (uAlpha <= 0.005) discard;
          vec2 p = (vUv * 2.0 - 1.0) * vec2(uAspect, 1.0);
          float fovScale = 0.62;
          // Camera travels straight along -Z through the throat!
          vec3 rd = normalize(vec3(p.x * fovScale, p.y * fovScale, -1.0));

          float b0 = uThroatB0;
          float b0sq = b0 * b0;
          float l0 = uCameraL;
          float r0 = sqrt(b0sq + l0 * l0);

          // Radial vector e1 = +Z, transverse e2 in XY plane
          vec3 e1 = vec3(0.0, 0.0, 1.0);
          float n_r = rd.z;
          vec2 perp2 = rd.xy;
          float n_perp = length(perp2);
          vec3 e2 = (n_perp > 1e-5) ? vec3(perp2 / n_perp, 0.0) : vec3(1.0, 0.0, 0.0);

          float B = r0 * n_perp;
          vec3 st = vec3(l0, n_r, 0.0);
          for (int i = 0; i < 44; i++) {
            float rCur = sqrt(b0sq + st.x * st.x);
            float h = clamp(0.18 * rCur, 0.14, 1.6);
            vec3 k1 = mtDeriv(st, B, b0sq);
            vec3 k2 = mtDeriv(st + 0.5 * h * k1, B, b0sq);
            vec3 k3 = mtDeriv(st + 0.5 * h * k2, B, b0sq);
            vec3 k4 = mtDeriv(st + h * k3, B, b0sq);
            st += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            if (abs(st.x) > 22.0) break;
          }

          vec3 col;
          if (st.x < 0.0) {
            vec3 dSpace = normalize(-cos(st.z) * e1 + sin(st.z) * e2);
            col = sampleSpaceSide(dSpace);
          } else {
            vec3 dOcean = normalize(cos(st.z) * e1 + sin(st.z) * e2);
            col = sampleOceanSide(dOcean);
          }

          // Bright relativistic Cherenkov Einstein ring right at the throat photon sphere B = b0!
          float eDiff = (B - b0) / (b0 * 0.075);
          float einstein = exp(-(eDiff * eDiff));
          float throatFlash = exp(-uCameraL * uCameraL * 0.25) * 0.22;
          col += vec3(0.56, 0.86, 1.0) * (einstein * 1.45 + throatFlash);
          if (any(isnan(col)) || any(isinf(col))) col = vec3(0.02, 0.05, 0.10);

          gl_FragColor = vec4(clamp(col, vec3(0.0), vec3(10.0)), uAlpha);
        }
      `,
    });

    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.mat);
    quad.frustumCulled = false;
    this.scene.add(quad);
  }

  public isActive(): boolean {
    return this.active;
  }

  /**
   * Asynchronously pre-compile & cache the Morris-Thorne wormhole traversal shader offscreen
   * so triggering the wormhole never stalls the main render loop.
   */
  public async warmUp(renderer: THREE.WebGLRenderer): Promise<void> {
    if (this.warmedUp) return;
    this.warmedUp = true;
    const prevAlpha = this.mat.uniforms.uAlpha.value;
    this.mat.uniforms.uAlpha.value = 1.0;
    try {
      if (typeof renderer.compileAsync === 'function') {
        await renderer.compileAsync(this.scene, this.camera);
      } else {
        renderer.compile(this.scene, this.camera);
      }
      const prevTarget = renderer.getRenderTarget();
      const prevAutoClear = renderer.autoClear;
      const rt = new THREE.WebGLRenderTarget(4, 4, { depthBuffer: false, stencilBuffer: false });
      try {
        renderer.setRenderTarget(rt);
        renderer.autoClear = true;
        renderer.render(this.scene, this.camera);
      } finally {
        renderer.setRenderTarget(prevTarget);
        renderer.autoClear = prevAutoClear;
        rt.dispose();
      }
    } finally {
      this.mat.uniforms.uAlpha.value = prevAlpha;
    }
  }

  public start(
    direction: 'to-space' | 'to-ocean',
    onMidpoint: () => void,
    onComplete?: () => void
  ): void {
    if (this.active) return;
    this.active = true;
    this.direction = direction;
    this.progress = 0;
    this.midpointFired = false;
    this.onMidpoint = onMidpoint;
    this.onComplete = onComplete ?? null;
  }

  public resize(width: number, height: number): void {
    this.mat.uniforms.uAspect.value = width / Math.max(1, height);
  }

  public update(dt: number, elapsed: number): void {
    if (!this.active) return;
    this.progress += dt / this.duration;
    this.mat.uniforms.uTime.value = elapsed;

    // Smoothly sweep camera proper radial coordinate l across l = 0!
    const t = Math.min(1.0, this.progress);
    const smoothT = t * t * (3.0 - 2.0 * t);
    const lSpan = 8.5;
    const camL =
      this.direction === 'to-space'
        ? THREE.MathUtils.lerp(lSpan, -lSpan, smoothT)
        : THREE.MathUtils.lerp(-lSpan, lSpan, smoothT);
    this.mat.uniforms.uCameraL.value = camL;

    // Smooth opacity envelope: quick clean fade-in (0..0.16), full opaque across throat l=0 (0.16..0.82), smooth fade-out (0.82..1.0)!
    const fadeIn = Math.min(1.0, t / 0.16);
    const fadeOut = Math.min(1.0, (1.0 - t) / 0.20);
    this.mat.uniforms.uAlpha.value = Math.max(0.0, Math.min(fadeIn, fadeOut));

    if (!this.midpointFired && t >= 0.5) {
      this.midpointFired = true;
      this.onMidpoint?.();
    }

    if (t >= 1.0) {
      this.active = false;
      this.mat.uniforms.uAlpha.value = 0.0;
      const done = this.onComplete;
      this.onMidpoint = null;
      this.onComplete = null;
      done?.();
    }
  }

  public render(renderer: THREE.WebGLRenderer): void {
    if (!this.active) return;
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.render(this.scene, this.camera);
    renderer.autoClear = prevAutoClear;
  }
}
