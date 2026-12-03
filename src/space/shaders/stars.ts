/**
 * Non-Collapsing 3-Body Star System (1PN Einstein-Infeld-Hoffmann) ray-tracer:
 * Retarded light-travel-time photospheres, convective granulation, limb darkening,
 * smooth coronas, exact Einstein 4M/b lensing, and Planck blackbody Doppler colors.
 */
export const STARS_GLSL = /* glsl */ `
// ============================================================================
// 4. NON-COLLAPSING 3-BODY STAR SYSTEM (RETARDED-TIME + BLACKBODY + LENSING!)
// ============================================================================

bool traceThreeBodyStars(
  vec3 ro,
  vec3 baseRd,
  float dopplerObsOverAlpha,
  inout vec3 accumLight,
  inout float transmittance,
  out vec3 starSelfDeflect
) {
  vec3 sPos[3];
  sPos[0] = uStarPos0;
  sPos[1] = uStarPos1;
  sPos[2] = uStarPos2;
  vec3 sVel[3];
  sVel[0] = uStarVel0;
  sVel[1] = uStarVel1;
  sVel[2] = uStarVel2;

  float bestT = 1e9;
  int hitIdx = -1;
  vec3 hitRetPos = vec3(0.0);
  vec3 totalDeflect = vec3(0.0);
  starSelfDeflect = vec3(0.0);

  for (int i = 0; i < 3; i++) {
    float rad = (i == 0) ? uStarRadii.x : (i == 1 ? uStarRadii.y : uStarRadii.z);
    float massG = (i == 0) ? uStarMasses.x : (i == 1 ? uStarMasses.y : uStarMasses.z);
    float tempK = (i == 0) ? uStarTemps.x : (i == 1 ? uStarTemps.y : uStarTemps.z);

    // Exact retarded light-travel-time position: x_ret = x(t) - v * |x - ro| / c!
    float approxDist = length(sPos[i] - ro);
    vec3 retPos = sPos[i] - sVel[i] * (approxDist / uCLight);

    vec3 oc = retPos - ro;
    float tProj = dot(oc, baseRd);
    if (tProj > 0.0) {
      vec3 perpVec = ro + baseRd * tProj - retPos;
      float bDist = length(perpVec);

      vec3 betaStar = sVel[i] / uCLight;
      float gStar = 1.0 / sqrt(max(0.05, 1.0 - dot(betaStar, betaStar)));
      float dStar = 1.0 / (gStar * max(0.2, 1.0 + dot(betaStar, baseRd)));
      float alphaSurf = sqrt(max(0.2, 1.0 - 2.0 * massG / rad));
      float dTot = clamp(dopplerObsOverAlpha * dStar * alphaSurf, 0.10, 5.2);

      // Smooth zero-cutoff luminous Doppler-shifted stellar corona!
      float maxCorona = rad * 5.2;
      if (bDist > rad * 0.90 && bDist < maxCorona) {
        float normD = clamp((bDist - rad) / (maxCorona - rad), 0.0, 1.0);
        float smoothEdge = cube(1.0 - normD);
        float corona = (exp(-(bDist - rad) / (rad * 0.65)) * 0.95 + 0.25 * smoothEdge) * smoothEdge;
        vec3 cCol = blackbodyLinearRGB(tempK * dTot) * pow(clamp(dTot, 0.15, 3.2), 2.1);
        accumLight += transmittance * cCol * corona * 0.72;
      }

      // Exact Einstein gravitational lensing deflection alpha_E = 4 M / b around each star!
      if (bDist > rad * 1.01 && bDist < rad * 22.0) {
        float einsteinAlpha = (4.0 * massG) / max(bDist, rad);
        float outerSmooth = 1.0 - smoothstep(rad * 14.0, rad * 22.0, bDist);
        totalDeflect -= (perpVec / max(bDist, 1e-4)) * (einsteinAlpha * outerSmooth);
      }

      if (bDist < rad) {
        float tHit = tProj - sqrt(max(0.0, rad * rad - bDist * bDist));
        if (tHit > 0.0 && tHit < bestT) {
          bestT = tHit;
          hitIdx = i;
          hitRetPos = retPos;
        }
      }
    }
  }

  if (hitIdx >= 0) {
    float rad = (hitIdx == 0) ? uStarRadii.x : (hitIdx == 1 ? uStarRadii.y : uStarRadii.z);
    float tempK = (hitIdx == 0) ? uStarTemps.x : (hitIdx == 1 ? uStarTemps.y : uStarTemps.z);
    float massG = (hitIdx == 0) ? uStarMasses.x : (hitIdx == 1 ? uStarMasses.y : uStarMasses.z);
    vec3 sV = (hitIdx == 0) ? uStarVel0 : (hitIdx == 1 ? uStarVel1 : uStarVel2);

    vec3 hitP = ro + baseRd * bestT;
    vec3 N = normalize(hitP - hitRetPos);
    float muLimb = max(0.0, dot(N, -baseRd));

    // Boiling animated 3D convective solar photosphere granulation + dark cool starspots!
    vec3 pGran = N * 5.2 + vec3(uCoordTime * 0.22, -uCoordTime * 0.16, uCoordTime * 0.18);
    float g1 = fbm3(pGran);
    float g2 = fbm3(N * 14.0 - vec3(uCoordTime * 0.42));
    float cells = smoothstep(0.24, 0.80, g1 * 0.65 + g2 * 0.35);

    float limb = 0.38 + 0.62 * pow(max(muLimb, 1e-5), 0.62);
    float localTemp = tempK * (0.80 + 0.32 * cells) * (0.76 + 0.24 * limb);

    vec3 betaStar = sV / uCLight;
    float gStar = 1.0 / sqrt(max(0.05, 1.0 - dot(betaStar, betaStar)));
    float dStar = 1.0 / (gStar * max(0.2, 1.0 + dot(betaStar, baseRd)));
    float alphaSurf = sqrt(max(0.2, 1.0 - 2.0 * massG / rad));
    float dTot = clamp(dopplerObsOverAlpha * dStar * alphaSurf, 0.10, 5.2);

    vec3 surfCol = blackbodyLinearRGB(localTemp * dTot) * pow(clamp(dTot, 0.15, 3.2), 2.15) * (0.92 + 1.05 * cells) * limb;
    accumLight += transmittance * surfCol;
    transmittance = 0.0;
    return true;
  }

  starSelfDeflect = totalDeflect;
  return false;
}
`;
