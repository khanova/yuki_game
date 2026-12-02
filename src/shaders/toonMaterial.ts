import * as THREE from 'three';

/**
 * Shared global shader uniforms updated every frame so every cel-shaded object,
 * underwater creature, coral, ruin, and terrain shares synchronized sun direction,
 * animated caustics, and smooth surface/underwater atmospheric depth fog.
 */
export const SharedOceanUniforms = {
  uTime: { value: 0 },
  uSunDir: { value: new THREE.Vector3(0.45, 0.78, 0.42).normalize() },
  uSunColor: { value: new THREE.Color('#fff5dc') },
  uShadowTint: { value: new THREE.Color('#3b6fa0') },
  uRimColor: { value: new THREE.Color('#9df7ff') },
  uUnderwaterFogColor: { value: new THREE.Color('#0c6884') },
  uDeepFogColor: { value: new THREE.Color('#042244') },
  uSkyFogColor: { value: new THREE.Color('#80d4f5') },
  uCameraUnderWater: { value: 1.0 }, // 1.0 when camera below surface, 0.0 when above
  uCausticsIntensity: { value: 0.75 },
  uHeightMap: { value: null as THREE.DataTexture | null },
  uWorldSize: { value: 440.0 },
};

let cachedGradientMap: THREE.DataTexture | null = null;

/**
 * Smooth-stepped Zelda BotW 4-tone cel-shading ramp (slightly feathered band transitions
 * so organic curves look painterly rather than harsh binary cartoons).
 */
export function getBotWGradientMap(): THREE.DataTexture {
  if (cachedGradientMap) return cachedGradientMap;
  const width = 64;
  const data = new Uint8Array(width * 4);
  for (let i = 0; i < width; i++) {
    const t = i / (width - 1);
    let val: number;
    if (t < 0.28) {
      val = 0.46 + (t / 0.28) * 0.06;
    } else if (t < 0.36) {
      // Soft feathered shadow terminator
      const f = (t - 0.28) / 0.08;
      const sm = f * f * (3 - 2 * f);
      val = 0.52 + sm * 0.26;
    } else if (t < 0.74) {
      val = 0.78 + ((t - 0.36) / 0.38) * 0.09;
    } else if (t < 0.82) {
      const f = (t - 0.74) / 0.08;
      const sm = f * f * (3 - 2 * f);
      val = 0.87 + sm * 0.13;
    } else {
      val = 1.0;
    }
    const byte = Math.round(Math.min(1, Math.max(0, val)) * 255);
    data[i * 4 + 0] = byte;
    data[i * 4 + 1] = byte;
    data[i * 4 + 2] = byte;
    data[i * 4 + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, width, 1, THREE.RGBAFormat);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  cachedGradientMap = tex;
  return tex;
}

export interface BotWMaterialOptions {
  rimStrength?: number;
  rimPower?: number;
  causticsScale?: number;
  fishSwimAmp?: number;
  fishSwimSpeed?: number;
  fishLength?: number;
  windSwayAmp?: number;
  isEye?: boolean;
  tintColor?: THREE.ColorRepresentation;
  emissiveBoost?: number;
}

/**
 * Upgrade any loaded glTF MeshStandardMaterial into a lush Zelda BotW anime cel-shaded
 * material with world-space animated underwater caustics, Fresnel sunlight rim glow,
 * cool cerulean shadows, optional GPU swimming tail undulation (for instanced fishes!),
 * and smooth underwater depth fog.
 */
export function upgradeToBotWToon(
  srcMat: THREE.Material,
  opts: BotWMaterialOptions = {}
): THREE.MeshToonMaterial {
  const std = srcMat as THREE.MeshStandardMaterial;
  const isEye = opts.isEye ?? (std.name?.includes('eye') || std.name?.includes('nose'));
  const rimStrength = opts.rimStrength ?? (isEye ? 0.18 : 0.62);
  const rimPower = opts.rimPower ?? 2.6;
  const causticsScale = opts.causticsScale ?? (isEye ? 0.12 : 0.72);
  const fishSwimAmp = opts.fishSwimAmp ?? 0.0;
  const fishSwimSpeed = opts.fishSwimSpeed ?? 8.5;
  const fishLength = opts.fishLength ?? 0.5;
  const windSwayAmp = opts.windSwayAmp ?? 0.0;

  const color = opts.tintColor ? new THREE.Color(opts.tintColor) : std.color ? std.color.clone() : new THREE.Color(0xffffff);
  if (std.map) {
    std.map.colorSpace = THREE.SRGBColorSpace;
  }

  const toon = new THREE.MeshToonMaterial({
    name: std.name,
    color,
    map: std.map ?? null,
    gradientMap: getBotWGradientMap(),
    emissive: std.emissive ? std.emissive.clone() : new THREE.Color(0x000000),
    emissiveIntensity: opts.emissiveBoost ?? (std.emissive && std.emissive.getHex() > 0 ? 1.25 : 0.0),
    side: std.side,
    transparent: std.transparent,
    opacity: std.opacity,
    fog: false, // We apply custom stylized dual-regime underwater/sky fog inside the shader!
  });

  const shaderKey = `botw_toon_${fishSwimAmp > 0 ? 'fish' : windSwayAmp > 0 ? 'wind' : 'std'}_${isEye ? 'eye' : 'body'}`;
  toon.customProgramCacheKey = () => shaderKey;

  toon.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = SharedOceanUniforms.uTime;
    shader.uniforms.uSunDir = SharedOceanUniforms.uSunDir;
    shader.uniforms.uShadowTint = SharedOceanUniforms.uShadowTint;
    shader.uniforms.uRimColor = SharedOceanUniforms.uRimColor;
    shader.uniforms.uUnderwaterFogColor = SharedOceanUniforms.uUnderwaterFogColor;
    shader.uniforms.uDeepFogColor = SharedOceanUniforms.uDeepFogColor;
    shader.uniforms.uSkyFogColor = SharedOceanUniforms.uSkyFogColor;
    shader.uniforms.uCameraUnderWater = SharedOceanUniforms.uCameraUnderWater;
    shader.uniforms.uCausticsIntensity = SharedOceanUniforms.uCausticsIntensity;
    shader.uniforms.uRimStrength = { value: rimStrength };
    shader.uniforms.uRimPower = { value: rimPower };
    shader.uniforms.uCausticsScale = { value: causticsScale };
    shader.uniforms.uFishSwimAmp = { value: fishSwimAmp };
    shader.uniforms.uFishSwimSpeed = { value: fishSwimSpeed };
    shader.uniforms.uFishLength = { value: fishLength };
    shader.uniforms.uWindSwayAmp = { value: windSwayAmp };

    // Vertex shader: pass world position & world normal + optional GPU fish swimming or island breeze sway
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform float uFishSwimAmp;
        uniform float uFishSwimSpeed;
        uniform float uFishLength;
        uniform float uWindSwayAmp;
        varying vec3 vBotwWorldPos;
        varying vec3 vBotwWorldNormal;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        if (uFishSwimAmp > 0.0001) {
          float instPhase = 0.0;
          #ifdef USE_INSTANCING
            instPhase = instanceMatrix[3][0] * 0.37 + instanceMatrix[3][2] * 0.53 + instanceMatrix[3][1] * 0.71;
          #endif
          // Fish faces +Z, tail is toward -Z -> bend X more near tail!
          float tailFactor = clamp((uFishLength * 0.45 - transformed.z) / max(uFishLength, 0.1), 0.0, 1.4);
          float wave = sin(uTime * uFishSwimSpeed + instPhase + transformed.z * (5.2 / max(uFishLength, 0.1)));
          transformed.x += wave * uFishSwimAmp * tailFactor * tailFactor;
        }
        if (uWindSwayAmp > 0.0001) {
          float heightMask = clamp((transformed.y - 2.0) / 7.0, 0.0, 1.3);
          float sway = sin(uTime * 1.45 + transformed.x * 0.45 + transformed.z * 0.35);
          transformed.x += sway * uWindSwayAmp * heightMask;
          transformed.z += cos(uTime * 1.15 + transformed.x * 0.3) * uWindSwayAmp * 0.55 * heightMask;
        }`
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vec4 botwWp = vec4( transformed, 1.0 );
        #ifdef USE_INSTANCING
          botwWp = instanceMatrix * botwWp;
        #endif
        botwWp = modelMatrix * botwWp;
        vBotwWorldPos = botwWp.xyz;

        vec3 botwWn = objectNormal;
        #ifdef USE_INSTANCING
          botwWn = mat3( instanceMatrix ) * botwWn;
        #endif
        vBotwWorldNormal = normalize( mat3( modelMatrix ) * botwWn );`
      );

    // Fragment shader: BotW shadow tinting, crisp Fresnel rim glow, live animated underwater caustics,
    // and dual-regime underwater/sky anime depth fog!
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform vec3 uShadowTint;
        uniform vec3 uRimColor;
        uniform vec3 uUnderwaterFogColor;
        uniform vec3 uDeepFogColor;
        uniform vec3 uSkyFogColor;
        uniform float uCameraUnderWater;
        uniform float uCausticsIntensity;
        uniform float uRimStrength;
        uniform float uRimPower;
        uniform float uCausticsScale;
        varying vec3 vBotwWorldPos;
        varying vec3 vBotwWorldNormal;

        // Crisp stylized anime underwater caustic light network (fast analytical wave interference)
        float botwCaustics(vec2 p, float t) {
          vec2 p1 = p * 0.38 + vec2(t * 0.14, t * 0.09);
          vec2 p2 = p * 0.46 - vec2(t * 0.11, -t * 0.13);
          float a = sin(p1.x * 2.1 + sin(p1.y * 1.7 + t * 0.85));
          float b = sin(p2.y * 2.3 + cos(p2.x * 1.9 - t * 0.72));
          float c = sin((p1.x + p2.y) * 1.6 - t * 0.65);
          float v = abs(a + b + c * 0.6);
          return pow(clamp(1.0 - v * 0.52, 0.0, 1.0), 3.2);
        }`
      )
      .replace(
        '#include <dithering_fragment>',
        `
        float faceSign = gl_FrontFacing ? 1.0 : -1.0;
        vec3 N = normalize(vBotwWorldNormal) * faceSign;
        vec3 V = normalize(cameraPosition - vBotwWorldPos);
        vec3 L = normalize(uSunDir);

        // 1. Cool anime shadow tinting (prevents dull grey shadows, gives lush BotW cerulean shadow fill!)
        float ndl = dot(N, L);
        float shadowBand = 1.0 - smoothstep(-0.15, 0.25, ndl);
        gl_FragColor.rgb = mix(gl_FragColor.rgb, gl_FragColor.rgb * (uShadowTint * 1.45) + uShadowTint * 0.14, shadowBand * 0.42);

        // 2. Crisp BotW Anime Rim Light (modulated by sun/top hemisphere for iconic sunlit edges!)
        float fresnel = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), uRimPower);
        float sunRimMask = smoothstep(-0.25, 0.65, dot(N, normalize(L + vec3(0.0, 0.65, 0.0))));
        float rimBand = smoothstep(0.28, 0.68, fresnel) * sunRimMask;
        vec3 rimTint = mix(vec3(1.0, 0.96, 0.85), uRimColor, clamp(-vBotwWorldPos.y * 0.15 + 0.35, 0.0, 1.0));
        gl_FragColor.rgb += rimTint * rimBand * uRimStrength * 0.72;

        // 3. Animated World-Space Underwater Caustics (only below water surface y < 0.2!)
        if (vBotwWorldPos.y < 0.3 && uCausticsScale > 0.01) {
          float submerge = smoothstep(0.25, -0.5, vBotwWorldPos.y);
          float depthFade = exp(-max(0.0, -vBotwWorldPos.y) * 0.036);
          float upFace = smoothstep(0.05, 0.75, N.y);
          // Project along slanted sun direction onto horizontal caustic plane
          vec2 cUV = vBotwWorldPos.xz - L.xz * (vBotwWorldPos.y / max(L.y, 0.25));
          float c1 = botwCaustics(cUV, uTime);
          float c2 = botwCaustics(cUV * 1.45 + vec2(3.7, -2.1), uTime * 1.18);
          float caust = (c1 * 0.68 + c2 * 0.42) * submerge * depthFade * upFace * uCausticsIntensity * uCausticsScale;
          gl_FragColor.rgb += vec3(0.68, 0.98, 1.0) * caust * 0.58;
        }

        // 4. Stylized Dual-Regime Atmospheric Depth Fog (smoothly blended across the live wave surface!)
        float dist = length(cameraPosition - vBotwWorldPos);
        float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
        float skyFogFactor = 1.0 - exp(-pow(dist * 0.0042, 1.55));
        vec3 aboveFogged = mix(gl_FragColor.rgb, uSkyFogColor, clamp(skyFogFactor, 0.0, 0.85));

        float depthRatio = clamp((-vBotwWorldPos.y - 2.0) / 36.0, 0.0, 1.0);
        vec3 uwFog = mix(uUnderwaterFogColor, uDeepFogColor, depthRatio);
        // Subtle sunlit cyan scatter toward sun direction
        float sunScatter = pow(max(dot(-V, L), 0.0), 4.0) * 0.35 * exp(-max(0.0, -cameraPosition.y) * 0.05);
        uwFog += vec3(0.22, 0.56, 0.64) * sunScatter;
        float uwFogFactor = 1.0 - exp(-pow(dist * 0.0128, 1.48));
        vec3 underFogged = mix(gl_FragColor.rgb, uwFog, clamp(uwFogFactor, 0.0, 0.94));

        gl_FragColor.rgb = mix(aboveFogged, underFogged, uwMix);

        #include <dithering_fragment>`
      );
  };

  return toon;
}

/**
 * Create a smooth inverted-hull anime ink outline material that supports BOTH
 * static meshes and SkinnedMeshes (sharing the skeleton cleanly!) with distance-faded
 * ink thickness so distant silhouettes dissolve gracefully into ocean mist!
 */
export function createAnimeOutlineMaterial(
  thickness: number = 0.014,
  inkColor: THREE.ColorRepresentation = '#152946'
): THREE.MeshLambertMaterial {
  const col = new THREE.Color(inkColor);
  const mat = new THREE.MeshLambertMaterial({
    color: col,
    side: THREE.BackSide,
    fog: false,
  });

  mat.customProgramCacheKey = () => `botw_anime_outline_${thickness.toFixed(4)}_${col.getHexString()}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uOutlineWidth = { value: thickness };
    shader.uniforms.uInkColor = { value: col };
    shader.uniforms.uUnderwaterFogColor = SharedOceanUniforms.uUnderwaterFogColor;
    shader.uniforms.uDeepFogColor = SharedOceanUniforms.uDeepFogColor;
    shader.uniforms.uSkyFogColor = SharedOceanUniforms.uSkyFogColor;
    shader.uniforms.uCameraUnderWater = SharedOceanUniforms.uCameraUnderWater;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uOutlineWidth;
        varying vec3 vOutlineWorldPos;`
      )
      .replace(
        '#include <skinning_vertex>',
        `#include <skinning_vertex>
        // Both transformed and objectNormal are now in identical post-skinning local space!
        transformed += normalize(objectNormal) * uOutlineWidth;`
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vec4 olWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          olWp = instanceMatrix * olWp;
        #endif
        vOutlineWorldPos = (modelMatrix * olWp).xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uInkColor;
        uniform vec3 uUnderwaterFogColor;
        uniform vec3 uDeepFogColor;
        uniform vec3 uSkyFogColor;
        uniform float uCameraUnderWater;
        varying vec3 vOutlineWorldPos;`
      )
      .replace(
        '#include <opaque_fragment>',
        `
        vec3 inkRgb = uInkColor;
        float dist = length(cameraPosition - vOutlineWorldPos);
        float uwMix = clamp(uCameraUnderWater, 0.0, 1.0);
        float skyFog = 1.0 - exp(-pow(dist * 0.0046, 1.55));
        vec3 aboveInk = mix(inkRgb, uSkyFogColor, clamp(skyFog, 0.0, 0.88));
        float depthRatio = clamp((-vOutlineWorldPos.y - 2.0) / 36.0, 0.0, 1.0);
        vec3 uwFog = mix(uUnderwaterFogColor, uDeepFogColor, depthRatio);
        float uwFogF = 1.0 - exp(-pow(dist * 0.0138, 1.48));
        vec3 underInk = mix(inkRgb, uwFog, clamp(uwFogF, 0.0, 0.96));
        inkRgb = mix(aboveInk, underInk, uwMix);
        gl_FragColor = vec4(inkRgb, 1.0);`
      );
  };

  return mat;
}

/**
 * Traverse a loaded GLTF scene, upgrade all meshes to BotW cel-shaded toon materials,
 * enable crisp shadows, and optionally attach smooth inverted-hull anime ink outlines
 * (fully supporting SkinnedMesh bones!).
 */
export function stylizeModelBotW(
  root: THREE.Object3D,
  options: {
    outlineThickness?: number;
    inkColor?: THREE.ColorRepresentation;
    rimStrength?: number;
    causticsScale?: number;
    tintColor?: THREE.ColorRepresentation;
    castShadow?: boolean;
    receiveShadow?: boolean;
  } = {}
): void {
  const {
    outlineThickness = 0.014,
    inkColor = '#142a4a',
    rimStrength = 0.62,
    causticsScale = 0.72,
    tintColor,
    castShadow = true,
    receiveShadow = true,
  } = options;

  const outlinePairs: Array<{ mesh: THREE.Mesh; parent: THREE.Object3D }> = [];

  root.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      mesh.castShadow = castShadow;
      mesh.receiveShadow = receiveShadow;
      mesh.frustumCulled = false; // Important for SkinnedMeshes animating bones!

      const origMat = mesh.material;
      if (Array.isArray(origMat)) {
        mesh.material = origMat.map((m) =>
          upgradeToBotWToon(m, { rimStrength, causticsScale, tintColor })
        );
      } else {
        const mName = origMat.name || '';
        const isGlow =
          mName.includes('rune') ||
          mName.includes('glow') ||
          mName.includes('flame') ||
          mName.includes('chochin');
        const isEyeOrAccent =
          isGlow ||
          mName.includes('eye') ||
          mName.includes('nose') ||
          mName.includes('whisker') ||
          mName.includes('gold');
        const isFoliage = mName.includes('frond') || mName.includes('blossom');
        mesh.material = upgradeToBotWToon(origMat, {
          rimStrength: isEyeOrAccent ? 0.24 : isFoliage ? 0.20 : rimStrength,
          causticsScale: isEyeOrAccent ? 0.08 : causticsScale,
          isEye: isEyeOrAccent,
          windSwayAmp: isFoliage ? 0.24 : 0.0,
          emissiveBoost: isGlow ? 1.85 : undefined,
          tintColor: isEyeOrAccent ? undefined : tintColor,
        });

        // Add subtle anime ink outline only to primary organic/architectural surfaces (not tiny whiskers/eyes/foliage/glow)
        if (
          outlineThickness > 0 &&
          !mName.includes('eye') &&
          !mName.includes('whisker') &&
          !mName.includes('nose') &&
          !mName.includes('sucker') &&
          !isGlow &&
          !isFoliage &&
          mesh.parent
        ) {
          outlinePairs.push({ mesh, parent: mesh.parent });
        }
      }
    }
  });

  if (outlineThickness > 0 && outlinePairs.length > 0) {
    const outlineMat = createAnimeOutlineMaterial(outlineThickness, inkColor);
    for (const { mesh, parent } of outlinePairs) {
      let outlineMesh: THREE.Mesh;
      if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) {
        const skinned = mesh as THREE.SkinnedMesh;
        const skOutline = new THREE.SkinnedMesh(skinned.geometry, outlineMat);
        skOutline.bind(skinned.skeleton, skinned.bindMatrix);
        skOutline.frustumCulled = false;
        outlineMesh = skOutline;
      } else {
        outlineMesh = new THREE.Mesh(mesh.geometry, outlineMat);
      }
      outlineMesh.name = `${mesh.name}_outline`;
      outlineMesh.position.copy(mesh.position);
      outlineMesh.rotation.copy(mesh.rotation);
      outlineMesh.scale.copy(mesh.scale);
      outlineMesh.castShadow = false;
      outlineMesh.receiveShadow = false;
      parent.add(outlineMesh);
    }
  }
}
