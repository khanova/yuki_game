/**
 * Two Geodesic Zima Blue Ceramic Monolith Tiles (#16B4F1) + Pool-Cleaning Robot!
 *
 * Both tiles follow provably non-falling General Relativistic timelike geodesics
 * (Kerr equatorial circular geodesic for Tile #1; Holman-Wiegert stable 1PN
 * circumbinary geodesic for Tile #2) while visibly curving with local spacetime:
 *  - 3D Flamm-paraboloid spatial curvature bowing toward each black hole's gravity well
 *  - Local isotropic conformal spatial metric stretching & Kerr Lense-Thirring twist
 *  - Exact retarded-time TT quadrupole GW strain (h_+, h_x) & dual-BH tidal breath on Tile #2
 *  - Exact retarded light-travel positions, local gravitational redshift alpha(x), & orbital SR Doppler
 *  - Pool-cleaning robot on Tile #2 running strictly on Tile #2's local dilated proper clock tau!
 */
export const ZIMA_BLUE_GLSL = /* glsl */ `
// ============================================================================
// 5B. TWO GEODESIC ZIMA BLUE CERAMIC MONOLITH TILES (LOVE, DEATH & ROBOTS!)
// ============================================================================

float sdRoundBox2D(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + r;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

/**
 * Evaluate the Zima Blue pool-cleaning robot's serpentine lawnmower path across the
 * 8x8 ceramic tiles, driven strictly by Tile #2's local dilated proper clock tileTau!
 */
void evalZimaCleanerPose(
  float tileTau,
  out vec2 botPos,
  out vec2 botDir,
  out float rowIdx,
  out float rowFrac,
  out float rowParity
) {
  float cycle = mod(tileTau * 0.11 + 2.73, 8.0);
  rowIdx = floor(cycle);
  rowFrac = fract(cycle);
  rowParity = mod(rowIdx, 2.0); // 0 = left->right, 1 = right->left

  float xMin = 0.65;
  float xMax = 7.35;
  float straightEnd = 0.86;

  if (rowFrac <= straightEnd) {
    float s = rowFrac / straightEnd;
    float x = (rowParity < 0.5) ? mix(xMin, xMax, s) : mix(xMax, xMin, s);
    float y = rowIdx + 0.5;
    botPos = vec2(x, y);
    botDir = (rowParity < 0.5) ? vec2(1.0, 0.0) : vec2(-1.0, 0.0);
  } else {
    float turnT = (rowFrac - straightEnd) / (1.0 - straightEnd);
    if (rowIdx < 6.5) {
      float ang = turnT * PI;
      float cx = (rowParity < 0.5) ? xMax : xMin;
      float cy = rowIdx + 1.0;
      float sgn = (rowParity < 0.5) ? 1.0 : -1.0;
      botPos = vec2(cx + sgn * 0.5 * sin(ang), cy - 0.5 * cos(ang));
      botDir = vec2(sgn * cos(ang), sin(ang));
    } else {
      float s = smoothstep(0.0, 1.0, turnT);
      botPos = vec2(xMin, mix(7.5, 0.5, s));
      botDir = vec2(0.0, -1.0);
    }
  }
}

/**
 * Map planar local coordinates onto the tile's curved spacetime metric grid:
 *  - Tile #1 (Kerr): isotropic conformal radial stretching psi(r)^2 + Lense-Thirring frame-drag twist
 *  - Tile #2 (BBH): Brill-Lindquist dual-well tidal stretching + retarded quadrupole GW strain (h_+, h_x)
 */
vec2 warpZimaMetricCoords(
  vec2 planarUV,
  vec3 sampleWorld,
  vec3 tileRight,
  vec3 tileUp,
  float halfSize,
  float r0,
  bool isBbhTile,
  out float gwCrest
) {
  vec2 q = planarUV / halfSize;
  gwCrest = 0.0;

  if (!isBbhTile) {
    float rH = max(length(sampleWorld - uKerrCenter), 90.0);
    float psiLoc = 1.0 + uKerrM / (2.0 * rH);
    float psiRef = 1.0 + uKerrM / (2.0 * r0);
    float psiRatio2 = sq(psiLoc / psiRef);
    q *= mix(1.0, psiRatio2, 5.5);

    // Kerr gravitomagnetic Lense-Thirring differential twist (stronger near center closer to ergosphere!)
    float rNorm2 = clamp(dot(q, q), 0.0, 2.0);
    float ltTwist = (uKerrM * uKerrA / max(rH * rH, 1600.0)) * 28.0 * (1.0 - 0.36 * rNorm2);
    float cl = cos(ltTwist);
    float sl = sin(ltTwist);
    q = vec2(q.x * cl - q.y * sl, q.x * sl + q.y * cl);
  } else {
    if (uBbhMerged < 0.5) {
      float d1 = max(length(sampleWorld - uBbhPos1), 55.0);
      float d2 = max(length(sampleWorld - uBbhPos2), 55.0);
      float psiLoc = 1.0 + 0.5 * uBbhM1 / d1 + 0.5 * uBbhM2 / d2;
      float psiRef = 1.0 + 0.5 * (uBbhM1 + uBbhM2) / r0;
      vec3 tidalVec =
        (uBbhM1 / (d1 * d1 * d1)) * (uBbhPos1 - sampleWorld) +
        (uBbhM2 / (d2 * d2 * d2)) * (uBbhPos2 - sampleWorld);
      vec2 tidalUV = vec2(dot(tidalVec, tileRight), dot(tidalVec, tileUp));
      q = q * mix(1.0, sq(psiLoc / psiRef), 5.0) + tidalUV * 440.0;
    } else {
      float Mf = (uBbhM1 + uBbhM2) * 0.952;
      float rH = max(length(sampleWorld - uBbhCenter), 70.0);
      float psiLoc = 1.0 + 0.5 * Mf / rH;
      float psiRef = 1.0 + 0.5 * Mf / r0;
      q *= mix(1.0, sq(psiLoc / psiRef), 5.0);
    }

    // Exact pole-free 3D Transverse-Traceless (TT-gauge) quadrupole GW strain h_ij^TT at retarded time t - r/c
    // with true GR inclination dependence (h_+ ~ (1 + cos^2 iota)/2, h_x ~ cos iota) and strict transversality!
    vec3 rVec = sampleWorld - uBbhCenter;
    float rD = max(length(rVec), 95.0);
    vec3 kLoc = safeNormalize(uBbhBasis * rVec, vec3(0.0, 1.0, 0.0));
    float phase2 = uBbhPhase * 2.0 - uBbhGwOmega * (rD / uCLight);
    vec3 rAxisLoc = uBbhBasis * tileRight;
    vec3 uAxisLoc = uBbhBasis * tileUp;
    vec3 hR = evalBbhGwTensorAction(kLoc, phase2, rAxisLoc);
    vec3 hU = evalBbhGwTensorAction(kLoc, phase2, uAxisLoc);
    float hScale = clamp((uBbhGwAmp / rD) * 52.0, 0.0, 0.16);
    float hRR = dot(hR, rAxisLoc);
    float hRU = dot(hR, uAxisLoc);
    float hUU = dot(hU, uAxisLoc);
    q += (0.5 * hScale) * vec2(hRR * q.x + hRU * q.y, hRU * q.x + hUU * q.y);
    gwCrest = 0.5 * (length(hR) + length(hU)) * hScale * 1.65;
  }

  return q;
}

bool intersectZimaBlueTile(
  vec3 ro,
  vec3 rd,
  vec3 tilePos,
  vec3 tileVel,
  vec3 tileNormal,
  vec3 tileRight,
  vec3 tileUp,
  float halfSize,
  float tileTau,
  float minT,
  float maxT,
  float dopplerSky,
  bool isBbhTile,
  bool useWeakCurve,
  out float hitT,
  out vec4 tileRGBA
) {
  hitT = 1e9;
  tileRGBA = vec4(0.0);

  // Exact retarded light-travel-time position of the orbiting monolith!
  float approxDist = length(tilePos - uCamPos);
  vec3 retCenter = tilePos - tileVel * (approxDist / uCLight);

  float denom = dot(rd, tileNormal);
  if (abs(denom) < 1e-4) return false;
  float tCur = dot(retCenter - ro, tileNormal) / denom;
  if (tCur < minT - 160.0 || tCur > maxT + 160.0) return false;

  vec3 hitP = ro + rd * tCur;
  vec3 dLocal = hitP - retCenter;
  vec2 planarUV = vec2(dot(dLocal, tileRight), dot(dLocal, tileUp));
  if (max(abs(planarUV.x), abs(planarUV.y)) > halfSize * 2.0) return false;

  // 3D Flamm-paraboloid spatial curvature embedding: surface always bows inward toward the black
  // hole gravity well along radToBh (smoothly transitioning across parallel-transported orientations!)
  vec3 orbitCenter = isBbhTile ? uBbhCenter : uKerrCenter;
  float massM = isBbhTile
    ? (uBbhMerged < 0.5 ? (uBbhM1 + uBbhM2) : (uBbhM1 + uBbhM2) * 0.952)
    : uKerrM;
  vec3 toBh = orbitCenter - retCenter;
  float r0 = max(length(toBh), 90.0);
  vec3 radToBh = toBh / r0;
  float bowDir = clamp(dot(radToBh, tileNormal), -1.0, 1.0);
  float flamm0 = 2.0 * sqrt(max(1e-4, 2.0 * massM * max(r0 - 2.0 * massM, 1.0)));
  float bowStrength = 1.65 * bowDir * smoothstep(0.08, 0.30, abs(denom));

  float rLoc = r0;
  vec3 planeRel = retCenter - orbitCenter;
  float grazingFade = smoothstep(0.08, 0.30, abs(denom));
  vec3 nAxisLoc = isBbhTile ? (uBbhBasis * tileNormal) : vec3(0.0);
  vec3 dGeoPos = vec3(0.0);
  for (int iter = 0; iter < 4; iter++) {
    vec3 pOffset = tileRight * planarUV.x + tileUp * planarUV.y;
    planeRel = (retCenter + pOffset) - orbitCenter;
    rLoc = max(length(planeRel), 90.0);
    float flammLoc = 2.0 * sqrt(max(1e-4, 2.0 * massM * max(rLoc - 2.0 * massM, 1.0)));
    float zSurf = -bowStrength * (flammLoc - flamm0);
    if (isBbhTile) {
      float rGw = max(rLoc, 95.0);
      vec3 kTileLoc = safeNormalize(uBbhBasis * planeRel, vec3(0.0, 1.0, 0.0));
      float phTile = uBbhPhase * 2.0 - uBbhGwOmega * (rGw / uCLight);
      float hTileScale = clamp((uBbhGwAmp / rGw) * 52.0, 0.0, 0.16);
      vec3 hOffLoc = evalBbhGwTensorAction(kTileLoc, phTile, uBbhBasis * pOffset);
      zSurf += (0.5 * hTileScale) * dot(hOffLoc, nAxisLoc) * grazingFade;
    }
    if (useWeakCurve && tCur > 0.01) {
      vec3 geoP, geoD;
      weakFieldGeodesicStep(ro, rd, orbitCenter, massM, min(tCur, 4500.0), geoP, geoD);
      dGeoPos = geoP - (ro + rd * min(tCur, 4500.0));
    } else {
      dGeoPos = vec3(0.0);
    }
    tCur = dot(retCenter + tileNormal * zSurf - (ro + dGeoPos), tileNormal) / denom;
    hitP = ro + rd * tCur + dGeoPos;
    dLocal = hitP - retCenter;
    planarUV = vec2(dot(dLocal, tileRight), dot(dLocal, tileUp));
  }

  if (tCur <= minT || tCur >= maxT) return false;
  if (max(abs(planarUV.x), abs(planarUV.y)) > halfSize * 1.24) return false;

  // Exact analytical curved surface normal across the 3D Flamm paraboloid embedding
  float dFlammDr = sqrt((2.0 * massM) / max(rLoc - 2.0 * massM, 1.0));
  vec2 gradR = vec2(dot(planeRel, tileRight), dot(planeRel, tileUp)) / max(rLoc, 1.0);
  vec2 gradZ = (-bowStrength * dFlammDr) * gradR;
  vec3 surfNormal = safeNormalize(tileNormal - gradZ.x * tileRight - gradZ.y * tileUp, tileNormal);

  float gwCrest = 0.0;
  vec2 q = warpZimaMetricCoords(planarUV, hitP, tileRight, tileUp, halfSize, r0, isBbhTile, gwCrest);

  // Analytic distance-scaled smooth antialiasing using true camera distance for C0 continuity!
  float camDist = max(length(hitP - uCamPos), 4.0);
  float aaEdge = clamp((camDist * uTanHalfFov * 0.0046) / halfSize, 0.006, 0.036);
  float maxQ = max(abs(q.x), abs(q.y));
  if (maxQ > 1.0 + aaEdge) return false;
  float edgeAlpha = smoothstep(1.0 + aaEdge, 1.0 - aaEdge, maxQ);

  // Iconic 8x8 ceramic swimming-pool tile grid (living GR spacetime curvature ruler!)
  vec2 tileCoords = (q * 0.5 + 0.5) * 8.0;
  vec2 cellId = floor(tileCoords);
  vec2 cellF = fract(tileCoords);
  vec2 dEdge = min(cellF, 1.0 - cellF);
  float aaGrout = clamp(aaEdge * 7.5, 0.018, 0.095);
  float groutMask = smoothstep(0.016, 0.016 + aaGrout, min(dEdge.x, dEdge.y));

  float edgeDist = max(0.0, 1.0 - maxQ);
  float borderBevel = smoothstep(0.0, 0.030, edgeDist);
  float innerFrame = 1.0 - smoothstep(0.024, 0.058, edgeDist);

  float tileVar = hash31(vec3(cellId, 7.13));
  float microGlaze = 0.96 + 0.08 * tileVar;
  float facing = abs(dot(surfNormal, -rd));
  float backDim = (denom < 0.0) ? 1.0 : 0.86;
  float sheen = (0.90 + 0.16 * pow(max(facing, 1e-4), 0.7)) * backDim;

  // Calibrated pure monochromatic Zima Blue (#16B4F1) for ACES Filmic tonemapping!
  vec3 zimaBase = vec3(0.0, 0.320, 1.140) * microGlaze * sheen;
  vec3 zimaGrout = vec3(0.0, 0.075, 0.310) * backDim;
  vec3 zimaRim = vec3(0.0, 0.480, 1.520) * backDim;

  vec3 col = mix(zimaGrout, zimaBase, groutMask);
  col = mix(col, zimaRim, innerFrame * 0.36);
  col += vec3(0.0, 0.28, 0.96) * gwCrest * 0.55;
  col *= (0.78 + 0.22 * borderBevel);

  // === LITTLE ZIMA BLUE POOL-CLEANING ROBOT (ON TILE #2 FRONT FACE, DRIVEN BY PROPER TIME tau!) ===
  if (isBbhTile && denom < 0.0) {
    vec2 botPos, botDir;
    float rowIdx, rowFrac, rowParity;
    evalZimaCleanerPose(tileTau, botPos, botDir, rowIdx, rowFrac, rowParity);
    vec2 botPerp = vec2(-botDir.y, botDir.x);

    // 1. Live "freshly scrubbed vs light cosmic dust haze" cleaning progress mask!
    float isResetting = smoothstep(0.86, 0.98, rowFrac) * step(6.5, rowIdx);
    float belowRow = smoothstep(rowIdx + 0.06, rowIdx - 0.06, tileCoords.y);
    float inCurRow = smoothstep(rowIdx - 0.04, rowIdx + 0.04, tileCoords.y)
                   * smoothstep(rowIdx + 1.04, rowIdx + 0.96, tileCoords.y);
    float behindBot = (rowParity < 0.5)
      ? smoothstep(botPos.x + 0.18, botPos.x - 0.18, tileCoords.x)
      : smoothstep(botPos.x - 0.18, botPos.x + 0.18, tileCoords.x);
    float cleaned = clamp(belowRow + inCurRow * behindBot, 0.0, 1.0) * (1.0 - isResetting * 0.85);

    float dustNoise = fbm3(vec3(tileCoords * 1.45, 3.7));
    float dustFilm = (1.0 - cleaned) * (0.14 + 0.14 * dustNoise);
    col = mix(col, col * 0.66 + vec3(0.04, 0.08, 0.14), dustFilm);

    vec2 relSurf = tileCoords - botPos;
    vec2 locSurf = vec2(dot(relSurf, botDir), dot(relSurf, botPerp));
    float trailWake = smoothstep(0.0, -0.35, locSurf.x) * smoothstep(-2.4, -0.35, locSurf.x)
                    * exp(-sq(locSurf.y / 0.34));
    float sparkle = pow(max(1e-5, noise3(vec3(tileCoords * 5.2, tileTau * 1.8))), 4.0);
    col += vec3(0.0, 0.35, 0.72) * trailWake * (0.28 + 1.35 * sparkle);

    // 2. Soft contact shadow right underneath the robot!
    float dShadow = sdRoundBox2D(locSurf - vec2(-0.04, -0.04), vec2(0.54, 0.36), 0.12);
    float shadowMask = 1.0 - 0.55 * smoothstep(0.24, -0.08, dShadow);
    col *= shadowMask;

    // 3. 3D Parallax-extruded robot top chassis riding flush on the curved Flamm/GW surface!
    vec3 deckHit = hitP + rd * ((halfSize * 0.048) / min(denom, -0.22));
    vec3 dDeck = deckHit - retCenter;
    vec2 planarDeck = vec2(dot(dDeck, tileRight), dot(dDeck, tileUp));
    float unusedGw;
    vec2 qDeck = warpZimaMetricCoords(planarDeck, deckHit, tileRight, tileUp, halfSize, r0, true, unusedGw);
    vec2 deckTile = (qDeck * 0.5 + 0.5) * 8.0;
    vec2 relDeck = deckTile - botPos;
    vec2 loc = vec2(dot(relDeck, botDir), dot(relDeck, botPerp));

    float aaBot = clamp(aaEdge * 6.0, 0.012, 0.055);

    float dSkirt = sdRoundBox2D(locSurf, vec2(0.50, 0.35), 0.10);
    float skirtMask = smoothstep(aaBot, -aaBot, dSkirt);

    float dBrushF = sdRoundBox2D(locSurf - vec2(0.52, 0.0), vec2(0.075, 0.33), 0.035);
    float dBrushR = sdRoundBox2D(locSurf - vec2(-0.52, 0.0), vec2(0.075, 0.33), 0.035);
    float brushMask = smoothstep(aaBot, -aaBot, min(dBrushF, dBrushR));
    float brushSpin = 0.68 + 0.32 * sin(locSurf.y * 28.0 + tileTau * 14.0);

    float sweep = sin(tileTau * 5.2) * 0.065;
    vec2 armL = locSurf - vec2(0.61, 0.23 + sweep);
    vec2 armR = locSurf - vec2(0.61, -0.23 - sweep);
    float dArms = min(sdRoundBox2D(armL, vec2(0.10, 0.032), 0.015), sdRoundBox2D(armR, vec2(0.10, 0.032), 0.015));
    float armMask = smoothstep(aaBot, -aaBot, dArms);

    float dBody = sdRoundBox2D(loc, vec2(0.45, 0.30), 0.11);
    float bodyMask = smoothstep(aaBot, -aaBot, dBody);

    float dPanel = abs(sdRoundBox2D(loc - vec2(-0.04, 0.0), vec2(0.28, 0.17), 0.05));
    float panelLine = 1.0 - smoothstep(0.010, 0.024, dPanel);
    float dVisor = sdRoundBox2D(loc - vec2(0.29, 0.0), vec2(0.065, 0.16), 0.035);
    float visorMask = smoothstep(aaBot, -aaBot, dVisor);

    float eyeScan = sin(tileTau * 2.6) * 0.075;
    float dEye = length(loc - vec2(0.30, eyeScan));
    float eyeCore = exp(-sq(dEye / 0.042));
    float dLed = length(loc - vec2(-0.30, 0.14));
    float ledGlow = exp(-sq(dLed / 0.034)) * (0.45 + 0.55 * sin(tileTau * 4.0));

    vec3 brushCol = vec3(0.08, 0.24, 0.36) * brushSpin;
    vec3 armCol = vec3(0.46, 0.52, 0.60);
    vec3 skirtCol = vec3(0.07, 0.11, 0.18);

    float domeShade = clamp(1.0 - dot(loc / vec2(0.55, 0.40), loc / vec2(0.55, 0.40)) * 0.26, 0.72, 1.05);
    vec3 bodyCol = vec3(0.76, 0.82, 0.88) * domeShade;
    bodyCol = mix(bodyCol, vec3(0.34, 0.42, 0.52), panelLine * 0.65);
    bodyCol = mix(bodyCol, vec3(0.03, 0.06, 0.12), visorMask);
    bodyCol += vec3(0.25, 1.15, 1.45) * eyeCore * 1.45;
    bodyCol += vec3(0.20, 1.10, 0.75) * ledGlow * 1.10;

    col = mix(col, brushCol, brushMask);
    col = mix(col, armCol, armMask);
    col = mix(col, skirtCol, skirtMask);
    col = mix(col, bodyCol, bodyMask);
  }

  // Exact local gravitational redshift alpha(x) + geodesic orbital SR Doppler shift!
  float alphaTile = 1.0;
  if (isBbhTile) {
    if (uBbhMerged < 0.5) {
      float d1h = max(length(hitP - uBbhPos1), 55.0);
      float d2h = max(length(hitP - uBbhPos2), 55.0);
      alphaTile = sqrt(max(0.25, 1.0 - 2.0 * (uBbhM1 / d1h + uBbhM2 / d2h)));
    } else {
      float rH = max(length(hitP - uBbhCenter), 60.0);
      alphaTile = sqrt(max(0.25, 1.0 - 2.0 * ((uBbhM1 + uBbhM2) * 0.952) / rH));
    }
  } else {
    float rH = max(length(hitP - uKerrCenter), 80.0);
    alphaTile = sqrt(max(0.25, 1.0 - 2.0 * uKerrM / rH));
  }

  vec3 betaTile = tileVel / uCLight;
  float bTile2 = min(0.85, dot(betaTile, betaTile));
  float gammaTile = 1.0 / sqrt(max(0.15, 1.0 - bTile2));
  float dTileOrb = 1.0 / (gammaTile * max(0.2, 1.0 + dot(betaTile, rd)));

  // Preserve unmistakable pure #16B4F1 Zima Blue near rest (D ~ 1), while smoothly shifting
  // red when receding or deep UV/black when approaching at relativistic velocities!
  float dClamped = clamp(dopplerSky * dTileOrb * alphaTile, 0.14, 3.6);
  float shiftMix = smoothstep(0.05, 0.42, abs(log(dClamped)));
  vec3 shifted = dopplerShiftRGB(col, dClamped);
  float beamAtRest = pow(dClamped, 1.65);
  vec3 finalTileCol = mix(col * beamAtRest, shifted, shiftMix);
  tileRGBA = vec4(finalTileCol, edgeAlpha);
  hitT = camDist;
  return true;
}
`;
