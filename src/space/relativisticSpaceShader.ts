import * as THREE from 'three';
import { SPACE_UNIFORMS_AND_COMMON_GLSL } from './shaders/common';
import { WORMHOLE_GLSL } from './shaders/wormhole';
import { KERR_GLSL } from './shaders/kerr';
import { BINARY_BH_GLSL } from './shaders/binaryBH';
import { STARS_GLSL } from './shaders/stars';
import { ZIMA_BLUE_GLSL } from './shaders/zimaBlue';
import { COSMOS_GLSL } from './shaders/cosmos';

/**
 * Full-Screen WebGL2 General + Special Relativity Ray-Tracing Shader for Yuki's Space Level!
 *
 * Modular GLSL architecture under `src/space/shaders/`:
 *  - `common.ts`    : uniforms, NaN-safe math, noise, Planck blackbody & C1 weak-field deflection
 *  - `wormhole.ts`  : Morris-Thorne traversable wormhole (exact RK4 (l, p_l, phi) throat)
 *  - `kerr.ts`      : Spinning Kerr black hole (pole-free Cartesian Kerr-Schild RK4 + Novikov-Thorne disk)
 *  - `binaryBH.ts`  : Merging Binary Black Holes (Brill-Lindquist RK4 + QNM ringdown + GW ripples)
 *  - `stars.ts`     : Non-collapsing 1PN EIH 3-body star system (retarded photospheres + 4M/b lensing)
 *  - `zimaBlue.ts`  : Two geodesic curved-space Zima Blue ceramic monoliths + proper-time cleaning robot
 *  - `cosmos.ts`    : Relativistic Milky Way, Headlight beaming, Einstein Starbow & 3-layer starfield
 */

export const RELATIVISTIC_SPACE_VERTEX = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.9999, 1.0);
}
`;

const SPACE_MAIN_GLSL = /* glsl */ `
// ============================================================================
// MAIN RELATIVISTIC RAY-TRACER PIPELINE (ZERO-SEAM MATCHED ASYMPTOTIC GR!)
// ============================================================================

float lensPairAhead(float tFront, float tBack) {
  return smoothstep(0.0, 150.0, tFront) * smoothstep(380.0, 680.0, tBack - tFront);
}

/**
 * Apply C1-continuous weak-field thin-lens step for a lens that did not run strong-field RK4,
 * smoothly blending foreground deflection (when >= 680u ahead of another lens) with deferred
 * post-loop remainder (eliminating tA == tB swap seams across all 4*pi directions).
 */
void applyWeakLensStep(
  vec3 preRd,
  vec3 pPiv,
  float tPiv,
  vec3 dWeak,
  vec3 dCam,
  float tSelf,
  float tOtherA,
  float tOtherB,
  float tStarsMax,
  float priorStrongW,
  inout vec3 ro,
  inout vec3 rd,
  inout vec3 remWeakDefl
) {
  float fAhead = max(
    max(lensPairAhead(tSelf, tOtherA), lensPairAhead(tSelf, tOtherB)),
    lensPairAhead(tSelf, tStarsMax)
  );
  float fBehind = max(
    priorStrongW,
    max(smoothstep(380.0, 680.0, tSelf - tOtherA), smoothstep(380.0, 680.0, tSelf - tOtherB))
  );
  rd = safeNormalize(preRd + dWeak * fAhead, preRd);
  ro = pPiv - rd * tPiv;
  remWeakDefl += mix(dCam, dWeak, fBehind) * (1.0 - fAhead);
}

void main() {
  // 1. Viewing ray n' in Yuki's co-moving rest frame
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 nPrime = normalize(
    uCamForward +
    ndc.x * uAspect * uTanHalfFov * uCamRight +
    ndc.y * uTanHalfFov * uCamUp
  );

  // 2. Exact Special Relativistic Aberration & SR Doppler Shift!
  float b2 = dot(uBeta, uBeta);
  vec3 rd = nPrime;
  float dopplerSR = 1.0;
  if (b2 > 1e-8) {
    float bMag = sqrt(b2);
    vec3 bHat = uBeta / bMag;
    float cosPrime = dot(nPrime, bHat);
    float denom = max(1e-4, 1.0 - bMag * cosPrime);
    vec3 nPar = bHat * cosPrime;
    vec3 nPerp = nPrime - nPar;
    rd = normalize(nPerp / uGamma + nPar - uBeta);
    dopplerSR = 1.0 / (uGamma * denom);
  }

  float dopplerSky = clamp(dopplerSR / max(0.06, uObsAlpha), 0.08, 12.0);
  vec3 ro = uCamPos;
  vec3 rdInitial = rd;

  vec3 accumLight = vec3(0.0);
  float transmittance = 1.0;
  bool absorbed = false;

  // 3. Sort all 3 gravitational lenses (Wormhole, Kerr BH, Binary BHs) + 3-Body Stars front-to-back!
  //    Each Zima Blue tile is traced causally inside its OWN host black hole's lens slot (foreground
  //    before BOUND -> curved geodesic inside BOUND -> lensed behind BH), so a background black hole
  //    or its BOUND sphere can NEVER lens or slice a foreground tile!
  float tWhProj   = dot(uWhCenter - uCamPos, rdInitial);
  float tKerrProj = dot(uKerrCenter - uCamPos, rdInitial);
  float tBbhProj  = dot(uBbhCenter - uCamPos, rdInitial);

  float tStars = 1e9;
  float ts0 = dot(uStarPos0 - ro, rd);
  float ts1 = dot(uStarPos1 - ro, rd);
  float ts2 = dot(uStarPos2 - ro, rd);
  if (ts0 > 0.0) tStars = min(tStars, ts0);
  if (ts1 > 0.0) tStars = min(tStars, ts1);
  if (ts2 > 0.0) tStars = min(tStars, ts2);
  float tStarsMax = max(max(ts0, ts1), ts2);

  int order[4];
  float dists[4];
  // Sort ALL 3 lenses strictly by signed center plane tProj (NO tProj > 0 cutoff!) so:
  //  - Lenses crossing tProj == 0 never swap across foreground objects (ZERO vertical half-plane seams!)
  //  - Two lenses swapping at tProjA == tProjB have ZERO lever arm (ZERO sort-swap seams!)
  //  - Behind-camera masses smoothly taper to 0 deflection via weakFieldSegmentDeflect!
  order[0] = 0; dists[0] = tWhProj;
  order[1] = 1; dists[1] = tKerrProj;
  order[2] = 2; dists[2] = tBbhProj;
  order[3] = 3; dists[3] = tStars;

  // 4-element sorting network (front-to-back!)
  if (dists[0] > dists[1]) { int ti = order[0]; order[0] = order[1]; order[1] = ti; float tf = dists[0]; dists[0] = dists[1]; dists[1] = tf; }
  if (dists[2] > dists[3]) { int ti = order[2]; order[2] = order[3]; order[3] = ti; float tf = dists[2]; dists[2] = dists[3]; dists[3] = tf; }
  if (dists[0] > dists[2]) { int ti = order[0]; order[0] = order[2]; order[2] = ti; float tf = dists[0]; dists[0] = dists[2]; dists[2] = tf; }
  if (dists[1] > dists[3]) { int ti = order[1]; order[1] = order[3]; order[3] = ti; float tf = dists[1]; dists[1] = dists[3]; dists[3] = tf; }
  if (dists[1] > dists[2]) { int ti = order[1]; order[1] = order[2]; order[2] = ti; float tf = dists[1]; dists[1] = dists[2]; dists[2] = tf; }

  bool tracedStars = false;
  bool hitZ1 = false;
  bool hitZ2 = false;
  float priorStrongW = 0.0;
  vec3 remWeakDefl = vec3(0.0);

  for (int slot = 0; slot < 4; slot++) {
    if (absorbed || transmittance < 0.015) break;
    int id = order[slot];
    if (dists[slot] > 1e8) continue;

    if (id == 0) {
      vec3 preRo = ro;
      vec3 preRd = rd;
      float tPiv = max(0.0, dot(uWhCenter - preRo, preRd));
      vec3 pPiv = preRo + preRd * tPiv;
      vec3 dWhWeak = mtWeakSegmentDeflect(preRo, preRd, uWhCenter, uWhThroat, false, vec3(0.0));
      vec3 rdWeak = safeNormalize(preRd + dWhWeak, preRd);
      vec3 roWeakVirt = pPiv - rdWeak * tPiv;

      vec2 reHit = intersectSphere(preRo, preRd, uWhCenter, uWhBound);
      if (reHit.y > 0.0) {
        vec3 entryPos = preRo + preRd * reHit.x;
        float bImp = rayImpactParam(preRo, preRd, uWhCenter);
        vec3 oceanCol;
        bool ranStrong;
        if (traceMorrisThorneWormhole(ro, rd, reHit.x, dopplerSky, accumLight, transmittance, oceanCol, ranStrong)) {
          accumLight += transmittance * oceanCol;
          absorbed = true;
        } else if (ranStrong) {
          vec3 dPre = (reHit.x > 0.001) ? mtWeakSegmentDeflect(preRo, preRd, uWhCenter, uWhThroat, true, entryPos) : vec3(0.0);
          vec3 dPost = mtWeakSegmentDeflect(ro, rd, uWhCenter, uWhThroat, false, vec3(0.0));
          vec3 rdStrong = safeNormalize(rd + dPre + dPost, rd);
          float w = smoothstep(uWhBound, uWhBound * 0.80, bImp);
          ro = mix(roWeakVirt, ro, w);
          rd = safeNormalize(mix(rdWeak, rdStrong, w), rdStrong);
          priorStrongW = max(priorStrongW, w);
        } else {
          vec3 dWhCam = mtWeakSegmentDeflect(uCamPos, rdInitial, uWhCenter, uWhThroat, false, vec3(0.0));
          applyWeakLensStep(preRd, pPiv, tPiv, dWhWeak, dWhCam, tWhProj, tKerrProj, tBbhProj, tStarsMax, priorStrongW, ro, rd, remWeakDefl);
        }
      } else {
        vec3 dWhCam = mtWeakSegmentDeflect(uCamPos, rdInitial, uWhCenter, uWhThroat, false, vec3(0.0));
        applyWeakLensStep(preRd, pPiv, tPiv, dWhWeak, dWhCam, tWhProj, tKerrProj, tBbhProj, tStarsMax, priorStrongW, ro, rd, remWeakDefl);
      }
    } else if (id == 1) {
      vec3 preRo = ro;
      vec3 preRd = rd;
      float tPiv = max(0.0, dot(uKerrCenter - preRo, preRd));
      vec3 pPiv = preRo + preRd * tPiv;
      vec3 dKerrWeak = weakFieldSegmentDeflect(preRo, preRd, uKerrCenter, uKerrM, false, vec3(0.0));
      vec3 rdWeak = safeNormalize(preRd + dKerrWeak, preRd);
      vec3 roWeakVirt = pPiv - rdWeak * tPiv;

      vec2 reHit = intersectSphere(preRo, preRd, uKerrCenter, KERR_BOUND);

      // 1A. Foreground Tile #1 pass along exact analytical weak-field geodesic before KERR_BOUND / tPiv!
      float tFront1 = (reHit.y > 0.0) ? (reHit.x + 0.05) : (tPiv + 0.05);
      if (!hitZ1 && tFront1 > 0.05) {
        float tZ1;
        vec4 cZ1;
        if (intersectZimaBlueTile(
          preRo, preRd,
          uZima1Pos, uZima1Vel, uZima1Normal, uZima1Right, uZima1Up, uZima1Half, uZima1Tau,
          0.05, tFront1, dopplerSky, false, true, tZ1, cZ1
        )) {
          hitZ1 = true;
          accumLight += transmittance * cZ1.rgb * cZ1.a;
          transmittance *= (1.0 - cZ1.a);
          if (transmittance < 0.015) absorbed = true;
        }
      }

      if (!absorbed && transmittance > 0.015) {
        float tStep1 = (reHit.y > 0.0) ? reHit.x : tPiv;
        vec3 roExit1, rdExit1;
        weakFieldGeodesicStep(preRo, preRd, uKerrCenter, uKerrM, tStep1, roExit1, rdExit1);
        float bImp1 = KERR_BOUND + 1.0;

        if (reHit.y > 0.0) {
          bImp1 = rayImpactParam(preRo, preRd, uKerrCenter);
          if (traceSpinningKerrBH(roExit1, rdExit1, reHit.x <= 0.001, dopplerSky, accumLight, transmittance, hitZ1)) {
            absorbed = true;
          }
        }

        // 1B. Behind-Kerr Tile #1 pass along exact analytical weak-field geodesic from (roExit1, rdExit1)!
        if (!absorbed && !hitZ1 && transmittance > 0.015) {
          float tileMinT1 = (length(roExit1 - uCamPos) > 0.25) ? -0.15 : 0.05;
          float tZ1;
          vec4 cZ1;
          if (intersectZimaBlueTile(
            roExit1, rdExit1,
            uZima1Pos, uZima1Vel, uZima1Normal, uZima1Right, uZima1Up, uZima1Half, uZima1Tau,
            tileMinT1, 1e9, dopplerSky, false, true, tZ1, cZ1
          )) {
            hitZ1 = true;
            accumLight += transmittance * cZ1.rgb * cZ1.a;
            transmittance *= (1.0 - cZ1.a);
            if (transmittance < 0.015) absorbed = true;
          }
        }

        // 1C. Complete asymptotic post-Kerr deflection (dPost to +infinity) for background lenses & cosmos
        if (!absorbed && transmittance > 0.015) {
          if (reHit.y > 0.0) {
            vec3 dPost = weakFieldSegmentDeflect(roExit1, rdExit1, uKerrCenter, uKerrM, false, vec3(0.0));
            vec3 rdStrong = safeNormalize(rdExit1 + dPost, rdExit1);
            float w = smoothstep(KERR_BOUND, KERR_BOUND * 0.86, bImp1);
            ro = mix(roWeakVirt, roExit1, w);
            rd = safeNormalize(mix(rdWeak, rdStrong, w), rdStrong);
            priorStrongW = max(priorStrongW, w);
          } else {
            vec3 dKerrCam = weakFieldSegmentDeflect(uCamPos, rdInitial, uKerrCenter, uKerrM, false, vec3(0.0));
            applyWeakLensStep(preRd, pPiv, tPiv, dKerrWeak, dKerrCam, tKerrProj, tBbhProj, tWhProj, tStarsMax, priorStrongW, ro, rd, remWeakDefl);
          }
        }
      }
    } else if (id == 2) {
      vec3 preRo = ro;
      vec3 preRd = rd;
      float Mbbh = (uBbhMerged < 0.5) ? (uBbhM1 + uBbhM2) : ((uBbhM1 + uBbhM2) * 0.952);
      float tPiv = max(0.0, dot(uBbhCenter - preRo, preRd));
      vec3 pPiv = preRo + preRd * tPiv;
      vec3 dBbhWeak = weakFieldSegmentDeflect(preRo, preRd, uBbhCenter, Mbbh, false, vec3(0.0));
      vec3 rdWeak = safeNormalize(preRd + dBbhWeak, preRd);
      vec3 roWeakVirt = pPiv - rdWeak * tPiv;

      vec2 reHit = intersectSphere(preRo, preRd, uBbhCenter, BBH_BOUND);

      // 2A. Foreground Tile #2 pass along exact analytical weak-field geodesic before BBH_BOUND / tPiv!
      float tFront2 = (reHit.y > 0.0) ? (reHit.x + 0.05) : (tPiv + 0.05);
      if (!hitZ2 && tFront2 > 0.05) {
        float tZ2;
        vec4 cZ2;
        if (intersectZimaBlueTile(
          preRo, preRd,
          uZima2Pos, uZima2Vel, uZima2Normal, uZima2Right, uZima2Up, uZima2Half, uZima2Tau,
          0.05, tFront2, dopplerSky, true, true, tZ2, cZ2
        )) {
          hitZ2 = true;
          accumLight += transmittance * cZ2.rgb * cZ2.a;
          transmittance *= (1.0 - cZ2.a);
          if (transmittance < 0.015) absorbed = true;
        }
      }

      if (!absorbed && transmittance > 0.015) {
        float tStep2 = (reHit.y > 0.0) ? reHit.x : tPiv;
        vec3 roExit2, rdExit2;
        weakFieldGeodesicStep(preRo, preRd, uBbhCenter, Mbbh, tStep2, roExit2, rdExit2);
        float bImp2 = BBH_BOUND + 1.0;

        if (reHit.y > 0.0) {
          bImp2 = rayImpactParam(preRo, preRd, uBbhCenter);
          if (traceMergingBinaryBHs(roExit2, rdExit2, dopplerSky, accumLight, transmittance, hitZ2)) {
            absorbed = true;
          }
        }

        // 2B. Behind-BBH Tile #2 pass along exact analytical weak-field geodesic from (roExit2, rdExit2)!
        if (!absorbed && !hitZ2 && transmittance > 0.015) {
          float tileMinT2 = (length(roExit2 - uCamPos) > 0.25) ? -0.15 : 0.05;
          float tZ2;
          vec4 cZ2;
          if (intersectZimaBlueTile(
            roExit2, rdExit2,
            uZima2Pos, uZima2Vel, uZima2Normal, uZima2Right, uZima2Up, uZima2Half, uZima2Tau,
            tileMinT2, 1e9, dopplerSky, true, true, tZ2, cZ2
          )) {
            hitZ2 = true;
            accumLight += transmittance * cZ2.rgb * cZ2.a;
            transmittance *= (1.0 - cZ2.a);
            if (transmittance < 0.015) absorbed = true;
          }
        }

        // 2C. Complete asymptotic post-BBH deflection (dPost to +infinity) for background lenses & cosmos
        if (!absorbed && transmittance > 0.015) {
          if (reHit.y > 0.0) {
            vec3 dPost = weakFieldSegmentDeflect(roExit2, rdExit2, uBbhCenter, Mbbh, false, vec3(0.0));
            vec3 rdStrong = safeNormalize(rdExit2 + dPost, rdExit2);
            float w = smoothstep(BBH_BOUND, BBH_BOUND * 0.86, bImp2);
            ro = mix(roWeakVirt, roExit2, w);
            rd = safeNormalize(mix(rdWeak, rdStrong, w), rdStrong);
            priorStrongW = max(priorStrongW, w);
          } else {
            vec3 dBbhCam = weakFieldSegmentDeflect(uCamPos, rdInitial, uBbhCenter, Mbbh, false, vec3(0.0));
            applyWeakLensStep(preRd, pPiv, tPiv, dBbhWeak, dBbhCam, tBbhProj, tKerrProj, tWhProj, tStarsMax, priorStrongW, ro, rd, remWeakDefl);
          }
        }
      }
    } else if (id == 3) {
      // Trace 3-body stars using current C1-continuous (ro, rd) projected smoothly back to camera depth!
      vec3 roStar = ro - rd * max(0.0, dot(ro - uCamPos, rd));
      vec3 starSelfDefl;
      tracedStars = true;
      if (traceThreeBodyStars(roStar, rd, dopplerSky, accumLight, transmittance, starSelfDefl)) {
        absorbed = true;
      } else {
        rd = safeNormalize(rd + starSelfDefl, rd);
      }
    }
  }

  // Catch any lensed ray bent toward the 3 stars after strong-field deflection
  if (!absorbed && !tracedStars && transmittance > 0.015) {
    vec3 roStar = ro - rd * max(0.0, dot(ro - uCamPos, rd));
    vec3 starSelfDefl;
    if (traceThreeBodyStars(roStar, rd, dopplerSky, accumLight, transmittance, starSelfDefl)) {
      absorbed = true;
    } else {
      rd = safeNormalize(rd + starSelfDefl, rd);
    }
  }

  // 4. Complete remaining weak-field deflection before background GW lensing & Relativistic Cosmos!
  if (!absorbed && transmittance > 0.015) {
    rd = safeNormalize(rd + remWeakDefl, rd);

    // 6. Exact Pole-Free Transverse-Traceless (TT-Gauge) Quadrupole Gravitational Waves h_ij^TT radiating at speed c!
    if (transmittance > 0.015) {
      vec3 nLoc = uBbhBasis * rd;
      vec3 totalGwDeflLoc = vec3(0.0);

      // 6A. Near-source wave-zone Book & Flanagan (2011) astrometric TT quadrupole lensing along the passing ray
      vec3 toBbh = uBbhCenter - uCamPos;
      float tpBbh = max(0.0, dot(toBbh, rd));
      vec3 wavePt = uCamPos + rd * min(tpBbh, 1100.0);
      vec3 rBbh = wavePt - uBbhCenter;
      float rDistRaw = length(rBbh);
      float rDist = max(rDistRaw, 95.0);
      float distFade = smoothstep(65.0, 175.0, rDistRaw) * smoothstep(1100.0, 220.0, rDistRaw);
      vec3 deflWaveLoc = vec3(0.0);
      if (distFade > 1e-4) {
        vec3 kWaveLoc = safeNormalize(uBbhBasis * rBbh, vec3(0.0, 1.0, 0.0));
        float phase2Wave = uBbhPhase * 2.0 - uBbhGwOmega * (rDist / uCLight);
        deflWaveLoc = evalBbhGwSkyDeflection(kWaveLoc, phase2Wave, nLoc);
        float hWave = clamp((uBbhGwAmp / rDist) * 32.0, 0.0, 0.16) * distFade;
        totalGwDeflLoc += deflWaveLoc * hWave;
      }

      // 6B. Observer-location Book & Flanagan (2011) TT quadrupole sky shear for waves washing over Yuki's camera
      vec3 rObsBbh = uCamPos - uBbhCenter;
      float rObsRaw = length(rObsBbh);
      float obsFade = smoothstep(1100.0, 150.0, rObsRaw);
      if (obsFade > 1e-4 && rObsRaw > 1.0) {
        float rObsSafe = max(rObsRaw, 100.0);
        vec3 kObsLoc = safeNormalize(uBbhBasis * rObsBbh, vec3(0.0, 1.0, 0.0));
        float phase2Obs = uBbhPhase * 2.0 - uBbhGwOmega * (rObsSafe / uCLight);
        float hObs = clamp((uBbhGwAmp / rObsSafe) * 18.0, 0.0, 0.11) * obsFade;
        totalGwDeflLoc += evalBbhGwSkyDeflection(kObsLoc, phase2Obs, nLoc) * hObs;
      }

      if (dot(totalGwDeflLoc, totalGwDeflLoc) > 1e-10) {
        // Exact orthogonal transpose (local -> world) via row-vector multiply!
        vec3 totalGwDeflWorld = totalGwDeflLoc * uBbhBasis;
        rd = safeNormalize(rd + totalGwDeflWorld, rd);
      }

      // Subtle pole-free cyan spiral ripple cue synced directly to the exact TT quadrupole wavefronts
      float sRipple = min(1.0, length(deflWaveLoc) * 3.2);
      float rippleVis = distFade * (sRipple * sRipple) * clamp((uBbhGwAmp / rDist) * 28.0, 0.0, 0.24);
      accumLight += transmittance * dopplerShiftRGB(vec3(0.28, 0.64, 1.0) * rippleVis * 0.42, dopplerSky);

      // 7. Sample Relativistic Starfield + Milky Way + Rainbow Einstein Starbow!
      accumLight += transmittance * sampleRelativisticCosmos(rd, dopplerSky);
    }
  }

  // 7. Expanding Light-Speed Radio Sonar Shell when Yuki barks (F) inside her spacesuit!
  if (uPingStrength > 0.005) {
    vec2 hitPing = intersectSphere(uCamPos, rd, uPingOrigin, uPingRadius);
    if (hitPing.y > 0.0) {
      float shellDist = (hitPing.x > 0.0) ? hitPing.x : hitPing.y;
      vec3 sp = uCamPos + rd * shellDist;
      vec3 sn = safeNormalize(sp - uPingOrigin, rd);
      float rim = pow(max(1e-5, 1.0 - abs(dot(sn, rd))), 2.2);
      accumLight += dopplerShiftRGB(vec3(0.35, 0.92, 1.0) * rim * uPingStrength * 0.85, dopplerSky);
    }
  }

  // Smooth HDR tonemapping knee + strict NaN/Inf sanitization so UnrealBloomPass NEVER produces black squares!
  if (any(isnan(accumLight)) || any(isinf(accumLight))) {
    accumLight = vec3(0.002, 0.003, 0.008);
  }
  accumLight = max(accumLight, vec3(0.0));
  vec3 finalCol = clamp(accumLight / (1.0 + accumLight * 0.30), vec3(0.0), vec3(12.0));
  gl_FragColor = vec4(finalCol, 1.0);
}
`;

export const RELATIVISTIC_SPACE_FRAGMENT = [
  SPACE_UNIFORMS_AND_COMMON_GLSL,
  WORMHOLE_GLSL,
  ZIMA_BLUE_GLSL,
  KERR_GLSL,
  BINARY_BH_GLSL,
  STARS_GLSL,
  COSMOS_GLSL,
  SPACE_MAIN_GLSL,
].join('\n');

export function createRelativisticSpaceMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    depthTest: false,
    depthWrite: false,
    uniforms: {
      uCamPos: { value: new THREE.Vector3(0, 0, 24) },
      uCamRight: { value: new THREE.Vector3(1, 0, 0) },
      uCamUp: { value: new THREE.Vector3(0, 1, 0) },
      uCamForward: { value: new THREE.Vector3(0, 0, -1) },
      uTanHalfFov: { value: Math.tan(THREE.MathUtils.degToRad(56 * 0.5)) },
      uAspect: { value: window.innerWidth / Math.max(1, window.innerHeight) },
      uCoordTime: { value: 0 },
      uProperTime: { value: 0 },
      uQualityScale: { value: 1.0 },

      uBeta: { value: new THREE.Vector3() },
      uGamma: { value: 1.0 },
      uObsAlpha: { value: 1.0 },
      uCLight: { value: 300.0 },

      uKerrCenter: { value: new THREE.Vector3(0, 50, -1450) },
      uKerrM: { value: 26.0 },
      uKerrA: { value: 24.96 },
      uKerrRHorizon: { value: 33.28 },
      uKerrRIsco: { value: 47.92 },
      uKerrDiskOuter: { value: 220.0 },
      uKerrBasis: { value: new THREE.Matrix3() },

      uBbhCenter: { value: new THREE.Vector3(1650, -70, -750) },
      uBbhPos1: { value: new THREE.Vector3(1540, -70, -750) },
      uBbhPos2: { value: new THREE.Vector3(1760, -70, -750) },
      uBbhVel1: { value: new THREE.Vector3() },
      uBbhVel2: { value: new THREE.Vector3() },
      uBbhM1: { value: 4.4 },
      uBbhM2: { value: 3.7 },
      uBbhMerged: { value: 0.0 },
      uBbhQnmDeform: { value: 0.0 },
      uBbhPhase: { value: 0.0 },
      uBbhGwAmp: { value: 0.0 },
      uBbhGwOmega: { value: 1.0 },
      uBbhBasis: { value: new THREE.Matrix3() },

      uStarPos0: { value: new THREE.Vector3(-3600, 140, -550) },
      uStarPos1: { value: new THREE.Vector3(-3600, 140, -550) },
      uStarPos2: { value: new THREE.Vector3(-3600, 140, -550) },
      uStarVel0: { value: new THREE.Vector3() },
      uStarVel1: { value: new THREE.Vector3() },
      uStarVel2: { value: new THREE.Vector3() },
      uStarRadii: { value: new THREE.Vector3(110.0, 82.0, 135.0) },
      uStarTemps: { value: new THREE.Vector3(21000, 5200, 2800) },
      uStarMasses: { value: new THREE.Vector3(2.6, 1.8, 1.4) },

      uWhCenter: { value: new THREE.Vector3(0, 0, 88) },
      uWhThroat: { value: 8.0 },
      uWhBound: { value: 32.0 },

      uZima1Pos: { value: new THREE.Vector3(120, 65, -2060) },
      uZima1Vel: { value: new THREE.Vector3() },
      uZima1Normal: { value: new THREE.Vector3(0, 0, 1) },
      uZima1Right: { value: new THREE.Vector3(1, 0, 0) },
      uZima1Up: { value: new THREE.Vector3(0, 1, 0) },
      uZima1Half: { value: 110.0 },
      uZima1Tau: { value: 0.0 },

      uZima2Pos: { value: new THREE.Vector3(1900, -140, -960) },
      uZima2Vel: { value: new THREE.Vector3() },
      uZima2Normal: { value: new THREE.Vector3(-0.74, 0.24, 0.63) },
      uZima2Right: { value: new THREE.Vector3(1, 0, 0) },
      uZima2Up: { value: new THREE.Vector3(0, 1, 0) },
      uZima2Half: { value: 95.0 },
      uZima2Tau: { value: 0.0 },

      uPingOrigin: { value: new THREE.Vector3() },
      uPingRadius: { value: 0.0 },
      uPingStrength: { value: 0.0 },
    },
    vertexShader: RELATIVISTIC_SPACE_VERTEX,
    fragmentShader: RELATIVISTIC_SPACE_FRAGMENT,
  });
}
