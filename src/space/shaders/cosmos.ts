/**
 * Procedural relativistic background cosmos:
 * Milky Way dust band, Headlight beaming, Rainbow Einstein Starbow, and 3-layer blackbody stars.
 */
export const COSMOS_GLSL = /* glsl */ `
// ============================================================================
// 5. PROCEDURAL RELATIVISTIC STARFIELD, MILKY WAY & EINSTEIN STARBOW!
// ============================================================================

vec3 sampleRelativisticCosmos(vec3 dir, float dopplerSky) {
  vec3 d = safeNormalize(dir, vec3(0.0, 0.0, -1.0));
  vec3 col = vec3(0.0022, 0.0034, 0.0078);

  // 1. Subtle Milky Way Galactic Plane & Dark Dust Rift (spectrally Doppler shifted!)
  vec3 galNormal = normalize(vec3(0.24, 0.84, 0.48));
  float galLat = abs(dot(d, galNormal));
  float galBand = exp(-sq(galLat * 4.4));
  if (galBand > 0.01) {
    float n1 = fbm3(d * 4.6);
    float n2 = (uQualityScale < 0.50) ? (0.3 + 0.65 * n1) : fbm3(d * 10.5 + vec3(2.4, -1.7, 5.1));
    float dustRift = smoothstep(0.32, 0.68, n2) * exp(-sq(galLat * 11.0));
    vec3 mwRaw = mix(vec3(0.050, 0.075, 0.165), vec3(0.18, 0.12, 0.24), n1) * (0.45 + 0.85 * n2);
    mwRaw *= (1.0 - 0.62 * dustRift) * galBand;
    col += dopplerShiftRGB(mwRaw, dopplerSky);
  }

  // 2. Relativistic Beaming ("Headlight Effect") & Rainbow Einstein Starbow!
  float rearDim = smoothstep(0.10, 0.85, dopplerSky);
  col *= rearDim;

  float headBeam = pow(clamp(dopplerSky, 0.08, 7.0), 3.4);
  float compressedHead = 0.34 * (headBeam / (headBeam + 32.0));
  vec3 diffuseStarlight = blackbodyLinearRGB(4200.0 * dopplerSky) * compressedHead * 0.55;
  float starbowBand = smoothstep(1.3, 2.6, dopplerSky) * smoothstep(7.2, 3.4, dopplerSky);
  vec3 irDustStarbow = blackbodyLinearRGB(1080.0 * dopplerSky) * starbowBand * 0.16;
  col += diffuseStarlight + irDustStarbow;

  // 3. Multi-Layer High-Resolution Procedural Blackbody Starfield (with IR & UV stars!)
  int starLayers = (uQualityScale < 0.48) ? 2 : 3;
  for (int layer = 0; layer < 3; layer++) {
    if (layer >= starLayers) break;
    float scale = (layer == 0) ? 115.0 : (layer == 1 ? 235.0 : 390.0);
    float thresh = (layer == 0) ? 0.968 : (layer == 1 ? 0.958 : 0.945);
    vec3 p = d * scale;
    vec3 cell = floor(p);
    vec3 f = fract(p) - 0.5;
    float rnd = hash31(cell + vec3(float(layer) * 43.1, 17.3, 9.7));
    if (rnd > thresh) {
      vec3 jit = vec3(
        hash31(cell + vec3(1.7, 4.3, 2.9)),
        hash31(cell + vec3(6.1, 2.3, 8.7)),
        hash31(cell + vec3(3.1, 7.9, 1.3))
      ) - 0.5;
      float dist = length(f - jit * 0.68);
      float sharp = (layer == 0) ? 46.0 : (layer == 1 ? 68.0 : 95.0);
      float starDot = exp(-dist * dist * sharp);
      if (starDot > 0.004) {
        float tRnd = hash31(cell + vec3(11.3, 5.7, 19.1));
        float tempEmit = (tRnd < 0.18)
          ? mix(1100.0, 2100.0, tRnd / 0.18)
          : (tRnd < 0.85 ? mix(3000.0, 17000.0, (tRnd - 0.18) / 0.67)
                         : mix(22000.0, 44000.0, (tRnd - 0.85) / 0.15));
        float lum = mix(0.45, 2.4, pow(max(1e-5, (rnd - thresh) / (1.0 - thresh)), 1.9));
        float tObs = tempEmit * dopplerSky;
        float beam = cube(clamp(dopplerSky, 0.10, 4.4));
        col += blackbodyLinearRGB(tObs) * starDot * lum * beam;
      }
    }
  }

  return col;
}
`;
