/**
 * Return Morris-Thorne Traversable Wormhole (exact RK4 (l, p_l, phi) null geodesic solver).
 */
export const WORMHOLE_GLSL = /* glsl */ `
// ============================================================================
// 1. RETURN MORRIS-THORNE TRAVERSABLE WORMHOLE (EXACT RK4 GEODESIC SOLVER!)
// ============================================================================

vec3 mtDeriv(vec3 st, float B, float b0sq) {
  float l = st.x;
  float r2 = b0sq + l * l;
  return vec3(st.y, (B * B * l) / (r2 * r2), B / r2);
}

vec3 sampleOceanCaveThroughWormhole(vec3 dir) {
  vec3 d = normalize(dir);
  float rockN = fbm3(d * 4.8);
  float strata = 0.5 + 0.5 * sin(d.y * 12.0 + rockN * 4.2);
  vec3 basalt = mix(vec3(0.06, 0.11, 0.22), vec3(0.16, 0.26, 0.38), strata * 0.65 + rockN * 0.35);
  float tunSpot = smoothstep(0.72, 0.96, dot(d, normalize(vec3(0.0, -0.10, 1.0))));
  vec3 lagoon = vec3(0.24, 0.88, 1.0) * tunSpot * 1.5;
  float cPat = pow(max(1e-5, noise3(d * 10.0 + vec3(0.0, 2.0, 0.0))), 4.8);
  vec3 crystals = vec3(0.45, 0.72, 1.0) * cPat * 3.4;
  return basalt + lagoon + crystals;
}

bool traceMorrisThorneWormhole(
  inout vec3 ro,
  inout vec3 rd,
  float tEnter,
  float dopplerSky,
  inout vec3 accumLight,
  inout float transmittance,
  out vec3 oceanCol,
  out bool ranStrong
) {
  oceanCol = vec3(0.0);
  ranStrong = false;
  vec3 pStart = (ro + rd * tEnter) - uWhCenter;
  float rStart = max(length(pStart), uWhThroat + 0.01);

  vec3 e1 = pStart / rStart;
  float n_r = dot(rd, e1);
  // If ray is already moving AWAY from the wormhole outside the throat region, no strong-field throat crossing!
  if (n_r >= 0.0 && rStart > uWhThroat * 1.8) {
    return false;
  }
  ranStrong = true;

  vec3 perp = rd - e1 * n_r;
  float n_perp = length(perp);
  vec3 e2 = (n_perp > 1e-5) ? (perp / n_perp) : normalize(cross(e1, abs(e1.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0)));

  float b0 = uWhThroat;
  float b0sq = b0 * b0;
  float l0 = sqrt(max(1e-5, rStart * rStart - b0sq));
  float B = rStart * n_perp;
  vec3 st = vec3(l0, n_r, 0.0);
  float lMax = uWhBound * 1.35;
  float minAbsL = abs(l0);

  int maxWhSteps = max(22, int(46.0 * clamp(uQualityScale, 0.40, 1.0)));
  float whStepMul = mix(1.65, 1.0, clamp((uQualityScale - 0.38) / 0.52, 0.0, 1.0));
  for (int i = 0; i < 46; i++) {
    if (i >= maxWhSteps) break;
    float rCur = sqrt(b0sq + st.x * st.x);
    float h = clamp(0.15 * whStepMul * rCur, b0 * 0.024 * whStepMul, b0 * 0.45 * whStepMul);
    vec3 k1 = mtDeriv(st, B, b0sq);
    vec3 k2 = mtDeriv(st + 0.5 * h * k1, B, b0sq);
    vec3 k3 = mtDeriv(st + 0.5 * h * k2, B, b0sq);
    vec3 k4 = mtDeriv(st + h * k3, B, b0sq);
    st += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    if (any(isnan(st)) || any(isinf(st))) return false;
    minAbsL = min(minAbsL, abs(st.x));
    if (abs(st.x) > lMax) break;
  }

  if (st.x < 0.0) {
    vec3 outDir = safeNormalize(-cos(st.z) * e1 + sin(st.z) * e2, rd);
    vec3 caveRaw = sampleOceanCaveThroughWormhole(outDir);
    float edgeGlow = cube(smoothstep(0.84, 0.996, B / b0));
    caveRaw += vec3(0.45, 0.80, 1.0) * edgeGlow * 0.85;
    oceanCol = dopplerShiftRGB(caveRaw, dopplerSky);
    return true;
  } else {
    // EXACT Morris-Thorne null-geodesic exit tangent in (e_r, e_phi) — ZERO boundary jump!
    float rEnd = sqrt(b0sq + st.x * st.x);
    vec3 er = cos(st.z) * e1 + sin(st.z) * e2;
    vec3 ephi = -sin(st.z) * e1 + cos(st.z) * e2;
    float drdl = (st.x / max(rEnd, 1e-4)) * st.y;
    vec3 bentDir = safeNormalize(er * drdl + ephi * (B / max(rEnd, 1e-4)), rd);
    // ONLY emit the photon-sphere Einstein ring for rays that actually skimmed the throat (minAbsL < 0.65 * b0)!
    if (minAbsL < b0 * 0.65 && n_r < 0.0) {
      float einsteinRing = exp(-sq((B - b0 * 1.02) / (b0 * 0.075)));
      accumLight += transmittance * dopplerShiftRGB(vec3(0.48, 0.82, 1.0) * einsteinRing * 0.90, dopplerSky);
    }
    ro = uWhCenter + er * rEnd;
    rd = bentDir;
    return false;
  }
}
`;
