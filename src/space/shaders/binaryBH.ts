/**
 * Two Merging Binary Black Holes — Brill-Lindquist / Superposed RK4 null geodesic
 * ray-tracer with mini-disks, tidal plasma bridge, circumbinary disk & QNM ringdown.
 */
export const BINARY_BH_GLSL = /* glsl */ `
// ============================================================================
// 3. TWO MERGING BINARY BLACK HOLES (BRILL-LINDQUIST / SUPERPOSED NULL GEODESICS + QNM!)
// ============================================================================

vec3 bbhNullAccel(vec3 p, vec3 v) {
  vec3 acc = vec3(0.0);
  if (uBbhMerged < 0.5) {
    vec3 r1 = p - uBbhPos1;
    float d1Sq = max(dot(r1, r1), 36.0);
    float d1 = sqrt(d1Sq);
    vec3 L1 = cross(r1, v);
    acc -= (3.0 * uBbhM1 * dot(L1, L1) / (d1Sq * d1Sq * d1)) * r1;

    vec3 r2 = p - uBbhPos2;
    float d2Sq = max(dot(r2, r2), 36.0);
    float d2 = sqrt(d2Sq);
    vec3 L2 = cross(r2, v);
    acc -= (3.0 * uBbhM2 * dot(L2, L2) / (d2Sq * d2Sq * d2)) * r2;
  } else {
    vec3 r = p - uBbhCenter;
    float dSq = max(dot(r, r), 64.0);
    float d = sqrt(dSq);
    float Mf = (uBbhM1 + uBbhM2) * 0.952;
    vec3 L = cross(r, v);
    vec3 rLoc = uBbhBasis * r;
    float phiA = safeAtan(rLoc.x, rLoc.z);
    float qnmMod = 1.0 + uBbhQnmDeform * 0.45 * cos(2.0 * phiA - uBbhPhase * 2.0) * exp(-d / 115.0);
    acc -= (3.0 * Mf * qnmMod * dot(L, L) / (dSq * dSq * d)) * r;
  }
  return acc;
}

vec4 evalBbhCircumbinaryEmission(vec3 hitWorld, vec3 rayDir, float dopplerObsOverAlpha) {
  vec3 loc = uBbhBasis * (hitWorld - uBbhCenter);
  float r = length(loc.xz);
  float Mtot = uBbhM1 + uBbhM2;
  float curSep = length(uBbhPos2 - uBbhPos1);
  float innerR = mix(max(65.0, curSep * 0.68), 34.0, uBbhMerged);
  float outerR = 285.0;

  // Seam-free rotated circumbinary spiral arms (clean dark cavity + silky multi-scale plasma fade!)
  float rotAng = -uBbhPhase * 1.0 + 3.4 * log(max(r, 22.0) / 44.0);
  float ca = cos(rotAng);
  float sa = sin(rotAng);
  vec2 sXZ = vec2(loc.x * ca - loc.z * sa, loc.x * sa + loc.z * ca);
  float turb1 = fbm3(vec3(sXZ * 0.030, uCoordTime * 0.25));
  float turb2 = (uQualityScale < 0.50)
    ? (0.35 + 0.5 * turb1)
    : fbm3(vec3(sXZ * 0.075 + vec2(3.7, -5.1), r * 0.055 - uCoordTime * 0.14));
  float turb = 0.65 * turb1 + 0.35 * turb2;
  float spiral = smoothstep(0.28, 0.84, 0.5 + 0.5 * sin(safeAtan(sXZ.y, sXZ.x) * 2.0 + turb1 * 1.6));
  float rings = 0.72 + 0.28 * sin(r * 0.23 + turb1 * 4.2);
  float outerFade = 1.0 - smoothstep(outerR * 0.44, outerR, r);
  float cbMask = smoothstep(innerR, innerR + 36.0, r) * (outerFade * outerFade);

  // Crisp luminous mini-disk rings hugging each smaller orbiting BH + slender tidal shock filament bridge
  float bridge = 0.0;
  vec3 localVel = vec3(0.0);
  if (uBbhMerged < 0.5) {
    float d1 = length(hitWorld - uBbhPos1);
    float d2 = length(hitWorld - uBbhPos2);
    float mini1 = smoothstep(2.3 * uBbhM1, 3.0 * uBbhM1, d1) * (1.0 - smoothstep(4.2 * uBbhM1, 6.4 * uBbhM1, d1));
    float mini2 = smoothstep(2.3 * uBbhM2, 3.0 * uBbhM2, d2) * (1.0 - smoothstep(4.2 * uBbhM2, 6.4 * uBbhM2, d2));
    vec3 seg = uBbhPos2 - uBbhPos1;
    float segLen2 = max(dot(seg, seg), 1.0);
    float tSeg = clamp(dot(hitWorld - uBbhPos1, seg) / segLen2, 0.0, 1.0);
    float dSeg = length(hitWorld - (uBbhPos1 + seg * tSeg));
    float bridgeCore = exp(-dSeg * dSeg / 75.0) * smoothstep(0.14, 0.32, tSeg) * smoothstep(0.86, 0.68, tSeg);
    bridge = (mini1 + mini2) * 0.50 * (0.55 + 0.45 * turb) + bridgeCore * 0.46;
    localVel = mix(uBbhVel1, uBbhVel2, step(d2, d1));
  } else {
    float mergerRing = exp(-sq((r - (40.0 + abs(uBbhQnmDeform) * 115.0)) / 18.0)) * abs(uBbhQnmDeform) * 2.8;
    bridge = mergerRing;
  }

  float density = cbMask * rings * (0.20 + 0.62 * spiral) * (0.42 + 0.78 * turb1) * (0.72 + 0.48 * turb2) * 0.64 + bridge;
  if (density < 1e-4) return vec4(0.0);

  vec3 tanLoc = safeNormalize(vec3(-loc.z, 0.0, loc.x), vec3(1.0, 0.0, 0.0));
  float vCirc = min(uCLight * 0.48, sqrt(Mtot * uCLight * uCLight / max(r, 28.0)));
  vec3 plasmaVel = (uBbhMerged < 0.5 && bridge > cbMask) ? localVel : (transpose(uBbhBasis) * tanLoc) * vCirc;
  float betaDot = dot(plasmaVel / uCLight, -rayDir);
  float gPlasma = clamp((1.0 + betaDot) * sqrt(max(0.25, 1.0 - 2.0 * Mtot / max(r, 28.0))) * dopplerObsOverAlpha, 0.16, 3.0);

  float tempK = mix(3600.0, 11000.0, clamp(bridge * 0.9 + spiral * 0.3, 0.0, 1.0));
  vec3 col = blackbodyLinearRGB(tempK * gPlasma) * pow(gPlasma, 2.15) * density * 0.86;
  col += dopplerShiftRGB(vec3(0.32, 0.54, 1.0) * bridge * 0.52, gPlasma);

  return vec4(col, clamp(density * 0.42, 0.0, 0.62));
}

bool traceMergingBinaryBHs(
  inout vec3 ro,
  inout vec3 rd,
  float dopplerObsOverAlpha,
  inout vec3 accumLight,
  inout float transmittance,
  inout bool hitZ2
) {
  vec3 p = ro;
  vec3 v = rd;
  float rExit = BBH_BOUND;
  int maxSteps = max(48, int(104.0 * uQualityScale));
  float stepMul = mix(1.42, 1.0, clamp((uQualityScale - 0.42) / 0.50, 0.0, 1.0));

  // Precompute Tile #2 retarded center so any parallel-transported corner dipping inside BBH_BOUND
  // intersects in exact 3D curved-geodesic depth order with the circumbinary disk & black holes!
  vec3 retZ2 = uZima2Pos - uZima2Vel * (length(uZima2Pos - uCamPos) / uCLight);

  float rs1 = 2.0 * uBbhM1;
  float rs2 = 2.0 * uBbhM2;
  float Mf = (uBbhM1 + uBbhM2) * 0.952;
  float rPlusF = Mf * (1.0 + sqrt(1.0 - 0.686 * 0.686));

  vec3 prevLoc = uBbhBasis * (p - uBbhCenter);
  float minD1 = 1e6;
  float minD2 = 1e6;
  vec3 lastP = p;
  vec3 lastV = v;
  float lastRC = length(p - uBbhCenter);

  for (int i = 0; i < 104; i++) {
    if (i >= maxSteps) break;

    float dMin;
    float d1Prev = 1e6;
    float d2Prev = 1e6;
    if (uBbhMerged < 0.5) {
      d1Prev = length(p - uBbhPos1);
      d2Prev = length(p - uBbhPos2);
      minD1 = min(minD1, d1Prev / rs1);
      minD2 = min(minD2, d2Prev / rs2);
      if (d1Prev <= rs1 * 1.015 || d2Prev <= rs2 * 1.015) {
        return true;
      }
      dMin = min(d1Prev - rs1 * 0.78, d2Prev - rs2 * 0.78);
    } else {
      vec3 rel = p - uBbhCenter;
      float d = length(rel);
      vec3 rLoc = uBbhBasis * rel;
      float sin2Th = 1.0 - (rLoc.y * rLoc.y) / max(d * d, 1e-4);
      float phiA = safeAtan(rLoc.x, rLoc.z);
      float rHorQnm = rPlusF * (1.0 + uBbhQnmDeform * sin2Th * cos(2.0 * phiA - uBbhPhase * 2.0));
      minD1 = min(minD1, d / rHorQnm);
      if (d <= rHorQnm * 1.03) {
        return true;
      }
      dMin = d - rHorQnm * 0.80;
    }

    vec3 relC = p - uBbhCenter;
    float curRC = length(relC);
    if (i > 0 && curRC > rExit && dot(relC, v) > 0.0) {
      // Smoothly interpolate back onto the exact r = BBH_BOUND sphere (zero step-count or BOUND handoff jump!)
      if (curRC > lastRC + 1e-4) {
        float frac = clamp((rExit - lastRC) / (curRC - lastRC), 0.0, 1.0);
        p = mix(lastP, p, frac);
        v = safeNormalize(mix(lastV, v, frac), v);
      }
      break;
    }

    float h = clamp(0.14 * stepMul * dMin, 0.70 * stepMul, 38.0 * stepMul);
    // Smooth C^1 equatorial refinement (zero step jump at |y| == 11 or 18, Nyquist-tight inside disk!)
    float diskZoneY = smoothstep(9.0, 26.0, abs(prevLoc.y));
    float diskZoneR = smoothstep(275.0, 315.0, curRC);
    float diskCap = mix(9.5, 38.0 * stepMul, max(diskZoneY, diskZoneR));
    h = min(h, diskCap);

    vec3 prevP = p;
    lastP = p;
    lastV = v;
    lastRC = curRC;
    vec3 k1x = v;
    vec3 k1v = bbhNullAccel(p, v);
    vec3 v2 = safeNormalize(v + 0.5 * h * k1v, v);
    vec3 k2x = v2;
    vec3 k2v = bbhNullAccel(p + 0.5 * h * k1x, v2);
    vec3 v3 = safeNormalize(v + 0.5 * h * k2v, v);
    vec3 k3x = v3;
    vec3 k3v = bbhNullAccel(p + 0.5 * h * k2x, v3);
    vec3 v4 = safeNormalize(v + h * k3v, v);
    vec3 k4x = v4;
    vec3 k4v = bbhNullAccel(p + h * k3x, v4);

    p += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
    v = safeNormalize(v + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v), v);
    if (any(isnan(p)) || any(isnan(v))) return true;

    // Exact curved-geodesic Tile #2 intersection if any parallel-transported corner dips inside BBH_BOUND!
    if (!hitZ2) {
      float sdPrev = dot(prevP - retZ2, uZima2Normal);
      float sdCur = dot(p - retZ2, uZima2Normal);
      if (sdPrev * sdCur <= 0.0 || min(abs(sdPrev), abs(sdCur)) < 85.0) {
        vec3 segVec = p - prevP;
        float segLen = length(segVec);
        if (segLen > 1e-4) {
          float tZ;
          vec4 cZ;
          if (intersectZimaBlueTile(
            prevP, segVec / segLen,
            uZima2Pos, uZima2Vel, uZima2Normal, uZima2Right, uZima2Up, uZima2Half, uZima2Tau,
            -0.15, segLen + 0.15, dopplerObsOverAlpha, true, false, tZ, cZ
          )) {
            hitZ2 = true;
            accumLight += transmittance * cZ.rgb * cZ.a;
            transmittance *= (1.0 - cZ.a);
            if (transmittance < 0.015) break;
          }
        }
      }
    }

    vec3 curLoc = uBbhBasis * (p - uBbhCenter);
    // Exact step-invariant vertical Gaussian slab integration (silky smooth even DEAD EDGE-ON, zero jagged cliff!)
    float minAbsY = (prevLoc.y * curLoc.y <= 0.0) ? 0.0 : min(abs(prevLoc.y), abs(curLoc.y));
    if (minAbsY < 15.0 && curRC < 312.0) {
      // Clip segment cleanly if this step entered either event horizon so plasma behind horizon never bleeds!
      float segFrac = 1.0;
      if (uBbhMerged < 0.5) {
        float d1New = length(p - uBbhPos1);
        float d2New = length(p - uBbhPos2);
        if (d1New < rs1 * 1.015) segFrac = min(segFrac, clamp((d1Prev - rs1 * 1.015) / max(d1Prev - d1New, 1e-4), 0.0, 1.0));
        if (d2New < rs2 * 1.015) segFrac = min(segFrac, clamp((d2Prev - rs2 * 1.015) / max(d2Prev - d2New, 1e-4), 0.0, 1.0));
      }
      vec3 endP = mix(prevP, p, segFrac);
      vec3 endLoc = mix(prevLoc, curLoc, segFrac);
      float ds = length(endP - prevP);
      float dBhNear = (uBbhMerged < 0.5) ? min(d1Prev, d2Prev) : curRC;
      float diskH = mix(1.15, 3.3, smoothstep(26.0, 140.0, dBhNear));
      float slabW = evalDiskSlabWeight(prevLoc.y, endLoc.y, ds, diskH);
      if (slabW > 1e-5) {
        float tBest = evalDiskSlabSampleT(prevLoc.y, endLoc.y, diskH);
        vec3 hitP = mix(prevP, endP, tBest);
        vec4 em = evalBbhCircumbinaryEmission(hitP, v, dopplerObsOverAlpha);
        if (em.a > 1e-5) {
          float kTau = em.a * 0.55;
          float stepAlpha = 1.0 - exp(-kTau * slabW);
          accumLight += transmittance * em.rgb * (stepAlpha / max(kTau, 1e-5));
          transmittance *= (1.0 - stepAlpha);
          if (transmittance < 0.015) break;
        }
      }
    }
    prevLoc = curLoc;
  }

  float pr1 = exp(-sq((minD1 - 1.48) / 0.16));
  float pr2 = (uBbhMerged < 0.5) ? exp(-sq((minD2 - 1.48) / 0.16)) : 0.0;
  float pr = max(pr1, pr2);
  if (pr > 0.01) {
    accumLight += transmittance * dopplerShiftRGB(vec3(0.62, 0.80, 1.0) * pr * 0.65, dopplerObsOverAlpha);
  }

  ro = p;
  rd = safeNormalize(v, rd);
  return false;
}
`;
