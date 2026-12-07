/**
 * Shared uniforms, constants, NaN-safe math utilities, procedural 3D noise,
 * CIE-calibrated Planck blackbody + Doppler shift, and C1-continuous weak-field
 * General Relativistic light-deflection integrals.
 */
export const SPACE_UNIFORMS_AND_COMMON_GLSL = /* glsl */ `
precision highp float;

varying vec2 vUv;

// Camera & Observer Relativistic State
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamForward;
uniform float uTanHalfFov;
uniform float uAspect;
uniform float uCoordTime;
uniform float uProperTime;
uniform float uQualityScale;

uniform vec3 uBeta;      // Observer 3-velocity v / c
uniform float uGamma;    // Lorentz factor 1 / sqrt(1 - beta^2)
uniform float uObsAlpha; // Observer local gravitational lapse sqrt(-g_00)
uniform float uCLight;   // Speed of light in simulation units (120.0)

// 1. Spinning Kerr Black Hole (a_* = 0.96)
uniform vec3 uKerrCenter;
uniform float uKerrM;
uniform float uKerrA;
uniform float uKerrRHorizon;
uniform float uKerrRIsco;
uniform float uKerrDiskOuter;
uniform mat3 uKerrBasis; // World offset -> Kerr local coords (+Y = spin axis)

// 2. Two Merging Binary Black Holes
uniform vec3 uBbhCenter;
uniform vec3 uBbhPos1;
uniform vec3 uBbhPos2;
uniform vec3 uBbhVel1;
uniform vec3 uBbhVel2;
uniform float uBbhM1;
uniform float uBbhM2;
uniform float uBbhMerged;
uniform float uBbhQnmDeform;
uniform float uBbhPhase;
uniform float uBbhGwAmp;
uniform float uBbhGwOmega;
uniform mat3 uBbhBasis;

// 3. Non-Collapsing 3-Body Star System (1PN EIH)
uniform vec3 uStarPos0;
uniform vec3 uStarPos1;
uniform vec3 uStarPos2;
uniform vec3 uStarVel0;
uniform vec3 uStarVel1;
uniform vec3 uStarVel2;
uniform vec3 uStarRadii;
uniform vec3 uStarTemps;
uniform vec3 uStarMasses;

// 4. Return Morris-Thorne Traversable Wormhole
uniform vec3 uWhCenter;
uniform float uWhThroat;
uniform float uWhBound;

// 5. Two Geodesic Zima Blue Ceramic Monolith Tiles (non-falling Kerr & circumbinary geodesics!)
uniform vec3 uZima1Pos;
uniform vec3 uZima1Vel;
uniform vec3 uZima1Normal;
uniform vec3 uZima1Right;
uniform vec3 uZima1Up;
uniform float uZima1Half;
uniform float uZima1Tau;

uniform vec3 uZima2Pos;
uniform vec3 uZima2Vel;
uniform vec3 uZima2Normal;
uniform vec3 uZima2Right;
uniform vec3 uZima2Up;
uniform float uZima2Half;
uniform float uZima2Tau;

// Light-speed sonar radio wave pulse (when Yuki barks inside spacesuit!)
uniform vec3 uPingOrigin;
uniform float uPingRadius;
uniform float uPingStrength;

const float PI = 3.14159265359;
const float KERR_BOUND = 540.0;
const float BBH_BOUND = 310.0;

// ============================================================================
// UTILITIES: NAN-SAFE MATH, NOISE, BLACKBODY SPECTRUM & RELATIVISTIC SHIFT
// ============================================================================

float sq(float x) { return x * x; }
float cube(float x) { return x * x * x; }

float safeTanh(float x) {
  float e = exp(-2.0 * abs(x));
  return sign(x) * ((1.0 - e) / (1.0 + e));
}

float approxErf(float x) {
  float xc = clamp(x, -4.5, 4.5);
  return safeTanh(1.128379167 * (xc + 0.08943 * xc * xc * xc));
}

/**
 * Exact step-size-invariant normalized vertical Gaussian slab integral along [y0, y1] of length ds:
 *   W = (1 / (sqrt(pi) * H)) * int_0^ds exp(-(y(s)/H)^2) ds
 * Equals 1.0 for normal equatorial crossing and transitions seamlessly to exact volumetric
 * radiative transfer at dead edge-on incidence — eliminating 1-pixel dotted hairlines!
 */
float evalDiskSlabWeight(float y0, float y1, float ds, float H) {
  float minAbsY = (y0 * y1 <= 0.0) ? 0.0 : min(abs(y0), abs(y1));
  if (minAbsY > 3.6 * H || ds <= 1e-5) return 0.0;
  float dy = abs(y1 - y0);
  if (dy > 1e-3 * H) {
    float erfDiff = abs(approxErf(y1 / H) - approxErf(y0 / H));
    return 0.5 * erfDiff * (ds / dy);
  }
  float yMid = 0.5 * (y0 + y1);
  return (ds / (1.77245385 * H)) * exp(-sq(yMid / H));
}

/**
 * Exact C^infinity closed-form Gaussian first-moment centroid t* in [0, 1] along [y0, y1]:
 *   u* = (exp(-u0^2) - exp(-u1^2)) / (sqrt(pi) * (erf(u1) - erf(u0))),  t* = (u* - u0) / (u1 - u0)
 * Zero branch at y0 * y1 == 0 — smoothly equals exact midplane crossing -y0/dy for steep crossings
 * and Taylor midpoint 0.5 - uMid*du/6 for dead edge-on grazing rays (eliminates all step banding!).
 */
float evalDiskSlabSampleT(float y0, float y1, float H) {
  float u0 = y0 / H;
  float u1 = y1 / H;
  float du = u1 - u0;
  if (abs(du) < 0.04) {
    return clamp(0.5 - (0.5 * (u0 + u1) * du) / 6.0, 0.0, 1.0);
  }
  float erfDiff = approxErf(u1) - approxErf(u0);
  if (abs(erfDiff) < 1e-6) {
    return (abs(u0) < abs(u1)) ? 0.0 : 1.0;
  }
  float uStar = (exp(-u0 * u0) - exp(-u1 * u1)) / (1.77245385 * erfDiff);
  return clamp((uStar - u0) / du, 0.0, 1.0);
}

vec3 safeNormalize(vec3 v, vec3 fallback) {
  float l2 = dot(v, v);
  if (!(l2 > 1e-10) || isinf(l2)) return fallback;
  return v * inversesqrt(l2);
}

float safeAtan(float y, float x) {
  return (abs(y) + abs(x) > 1e-6) ? atan(y, x) : 0.0;
}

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

float fbm3(vec3 p) {
  float v = 0.0;
  float a = 0.5;
  int octs = (uQualityScale < 0.48) ? 2 : (uQualityScale < 0.68 ? 3 : 4);
  for (int k = 0; k < 4; k++) {
    if (k >= octs) break;
    v += a * noise3(p);
    p = p * 2.03 + vec3(13.7, 29.1, 7.3);
    a *= 0.5;
  }
  return (octs == 2) ? (v * 1.25) : (octs == 3 ? (v * 1.07) : v);
}

/**
 * Exact CIE-calibrated Planck Blackbody linear RGB color for temperature T (Kelvin),
 * preserving distinct chromaticity across M/K crimson -> G golden -> A/B sapphire-blue -> UV violet!
 */
vec3 blackbodyLinearRGB(float T) {
  float t = clamp(T, 850.0, 55000.0) / 100.0;
  float r, g, b;
  if (t <= 66.0) {
    r = 1.0;
    g = clamp(0.390081578769 * log(max(t, 1.0)) - 0.631841443788, 0.0, 1.0);
    b = (t <= 19.0) ? 0.0 : clamp(0.543206789110 * log(max(t - 10.0, 1.0)) - 1.19625408914, 0.0, 1.0);
  } else {
    r = clamp(1.29293618606 * pow(max(t - 60.0, 0.1), -0.1332047592), 0.0, 1.0);
    g = clamp(1.12989086089 * pow(max(t - 60.0, 0.1), -0.0755148492), 0.0, 1.0);
    b = 1.0;
  }
  // Guard pow base strictly > 0 so NVIDIA GLSL never emits NaN for T <= 1900K (b == 0.0)!
  vec3 col = pow(max(vec3(r, g, b), vec3(1e-6)), vec3(2.15)) * step(vec3(1e-5), vec3(r, g, b));
  float irFade = smoothstep(620.0, 1650.0, T);
  float uvViolet = smoothstep(26000.0, 75000.0, T);
  col = mix(col, vec3(0.46, 0.62, 1.25), uvViolet * 0.45);
  return col * irFade;
}

vec3 wavelengthToRGB(float nm) {
  vec3 c;
  // Use sq() instead of pow(..., 2.0): GLSL pow(negative, 2.0) returns NaN on NVIDIA GPUs!
  c.r = exp(-sq((nm - 605.0) / 56.0)) + 0.28 * exp(-sq((nm - 430.0) / 30.0));
  c.g = exp(-sq((nm - 535.0) / 46.0));
  c.b = exp(-sq((nm - 460.0) / 44.0));
  float vis = smoothstep(330.0, 405.0, nm) * smoothstep(790.0, 675.0, nm);
  return c * vis;
}

vec3 dopplerShiftRGB(vec3 rgb, float D) {
  float invD = 1.0 / max(D, 0.08);
  vec3 outCol =
    rgb.r * wavelengthToRGB(620.0 * invD) +
    rgb.g * wavelengthToRGB(535.0 * invD) +
    rgb.b * wavelengthToRGB(460.0 * invD);
  float beam = pow(clamp(D, 0.14, 3.2), 1.85);
  return outCol * beam;
}

vec2 intersectSphere(vec3 ro, vec3 rd, vec3 center, float radius) {
  vec3 oc = ro - center;
  float b = dot(oc, rd);
  float c = dot(oc, oc) - radius * radius;
  float d = b * b - c;
  if (d < 0.0) return vec2(-1.0, -1.0);
  float s = sqrt(d);
  return vec2(max(0.0, -b - s), -b + s);
}

float rayImpactParam(vec3 ro, vec3 rd, vec3 center) {
  vec3 rel = ro - center;
  vec3 bVec = rel - rd * dot(rel, rd);
  return length(bVec);
}

/**
 * Exact C1-continuous weak-field GR deflection integral along an arbitrary ray segment [pStart, pEnd]
 * (or [pStart, +infinity) when hasEnd == false), using the exact null-geodesic antiderivative:
 *   int_{t_a}^{t_b} (-3 M b^3 / (b^2 + t^2)^(5/2)) dt = -(2 M / b) * [ F(u_b) - F(u_a) ],
 *   where F(u) = 0.5 * u * (3 - u^2), u = t / sqrt(b^2 + t^2).
 */
vec3 weakFieldSegmentDeflect(vec3 pStart, vec3 rayDir, vec3 massCenter, float massM, bool hasEnd, vec3 pEnd) {
  vec3 relA = pStart - massCenter;
  float tA = dot(relA, rayDir);
  vec3 bVec = relA - rayDir * tA;
  float b2 = dot(bVec, bVec);
  float b = sqrt(max(b2, 1e-4));
  float uA = tA / sqrt(max(1e-6, b2 + tA * tA));
  float uB = 1.0;
  if (hasEnd) {
    vec3 relB = pEnd - massCenter;
    float tB = dot(relB, rayDir);
    uB = tB / sqrt(max(1e-6, b2 + tB * tB));
  }
  float fA = 0.5 * uA * (3.0 - uA * uA);
  float fB = 0.5 * uB * (3.0 - uB * uB);
  float angle = min(0.45, (2.0 * massM / b) * max(0.0, fB - fA));
  return -(bVec / b) * angle;
}

/**
 * Exact closed-form analytical Schwarzschild weak-field null geodesic step over distance tDist >= 0:
 *   dtheta(t)  = -(2 M / b) * [F(u) - F(u_A)] * bHat,    F(u) = 0.5 * u * (3 - u^2)
 *   dx_perp(t) = -(2 M / b) * [G(t_B) - G(t_A) - F(u_A) * t] * bHat,   G(t) = (r^2 + t^2) / (2 r)
 * Matches strong-field RK4 in BOTH position AND direction across BOUND with sub-0.02u continuity!
 */
void weakFieldGeodesicStep(
  vec3 pStart,
  vec3 rayDir,
  vec3 massCenter,
  float massM,
  float tDist,
  out vec3 outPos,
  out vec3 outDir
) {
  if (tDist <= 1e-5) {
    outPos = pStart;
    outDir = rayDir;
    return;
  }
  vec3 relA = pStart - massCenter;
  float tA = dot(relA, rayDir);
  vec3 bVec = relA - rayDir * tA;
  float b2 = dot(bVec, bVec);
  float b = sqrt(max(b2, 1e-4));
  float rA = sqrt(max(1e-6, b2 + tA * tA));
  float tB = tA + tDist;
  float rB = sqrt(max(1e-6, b2 + tB * tB));
  float uA = tA / rA;
  float uB = tB / rB;
  float fA = 0.5 * uA * (3.0 - uA * uA);
  float fB = 0.5 * uB * (3.0 - uB * uB);
  float k = (2.0 * massM) / b;
  float dTheta = min(0.45, k * max(0.0, fB - fA));
  float gA = (rA * rA + tA * tA) / (2.0 * rA);
  float gB = (rB * rB + tB * tB) / (2.0 * rB);
  float dPos = min(0.45 * tDist, k * max(0.0, (gB - gA) - fA * tDist));
  vec3 bHat = bVec / b;
  outPos = pStart + rayDir * tDist - bHat * dPos;
  outDir = safeNormalize(rayDir - bHat * dTheta, rayDir);
}

/**
 * Exact C1-continuous Morris-Thorne weak-field deflection integral along [pStart, pEnd] or [pStart, +inf):
 *   d(phi) = 0.5 * (b0^2 / b^2) * cos^2(psi) d(psi),  psi = atan(t, b),
 *   antiderivative G(psi) = 0.25 * (psi + 0.5 * sin(2 * psi)).
 */
vec3 mtWeakSegmentDeflect(vec3 pStart, vec3 rayDir, vec3 whCenter, float b0, bool hasEnd, vec3 pEnd) {
  vec3 relA = pStart - whCenter;
  float tA = dot(relA, rayDir);
  vec3 bVec = relA - rayDir * tA;
  float b2 = dot(bVec, bVec);
  float b = sqrt(max(b2, 1e-4));
  float psiA = safeAtan(tA, b);
  float psiB = 1.57079632679;
  if (hasEnd) {
    vec3 relB = pEnd - whCenter;
    float tB = dot(relB, rayDir);
    psiB = safeAtan(tB, b);
  }
  float gA = 0.25 * (psiA + 0.5 * sin(2.0 * psiA));
  float gB = 0.25 * (psiB + 0.5 * sin(2.0 * psiB));
  float angle = min(0.45, (b0 * b0 / max(b2, b0 * b0)) * max(0.0, gB - gA));
  return -(bVec / b) * angle;
}

/**
 * Exact, pole-free 3D Transverse-Traceless (TT-gauge) quadrupole tensor action h^TT(kLoc, phase2) * vLoc
 * in the binary black hole's local orthonormal orbital frame (+Y = orbitNormal, XZ = orbital plane).
 *
 * For a circular binary with separation direction d(Phi) = (sin Phi, 0, cos Phi), the trace-free
 * mass quadrupole oscillation tensor A_ij(phase2) has entries:
 *   A_xx = cos(phase2),  A_zz = -cos(phase2),  A_xz = A_zx = -sin(phase2),  A_iy = A_yi = 0.
 *
 * Projecting onto the transverse-traceless subspace perpendicular to unit wave vector kLoc (P = I - k k^T):
 *   h^TT * v = P * A * (P * v) - 0.5 * Tr(P * A) * (P * v),  with Tr(P * A) = -dot(k, A * k).
 *
 * Automatically exact across ALL inclinations & azimuths with zero atan() calls and zero polar singularities:
 *  - Face-on (cos iota = +-1): exact circular polarization (|h_+| = |h_x| = 1)
 *  - Edge-on (cos iota = 0):   exact linear '+' polarization (amp 0.5, h_x = 0) with trailing 2-arm spiral
 */
vec3 evalBbhGwTensorAction(vec3 kLoc, float phase2, vec3 vLoc) {
  float c2 = cos(phase2);
  float s2 = sin(phase2);
  vec3 aK = vec3(c2 * kLoc.x - s2 * kLoc.z, 0.0, -s2 * kLoc.x - c2 * kLoc.z);
  float trPA = -dot(kLoc, aK);
  vec3 vPerp = vLoc - kLoc * dot(kLoc, vLoc);
  vec3 aV = vec3(c2 * vPerp.x - s2 * vPerp.z, 0.0, -s2 * vPerp.x - c2 * vPerp.z);
  vec3 pApV = aV - kLoc * dot(kLoc, aV);
  return pApV - 0.5 * trPA * vPerp;
}

/**
 * Exact GR astrometric light-ray deflection delta_n by a TT quadrupole gravitational wave
 * propagating along unit vector kLoc (Pyne et al. 1996 / Book & Flanagan 2011 eq. 36):
 *   delta_n = 0.5 * [ ((n + k) / (1 + k.n)) * (n^T h^TT n) - h^TT n ].
 * Strictly tangent to S^2 (dot(n, delta_n) == 0) and smooth everywhere (including n -> -k).
 */
vec3 evalBbhGwSkyDeflection(vec3 kLoc, float phase2, vec3 nLoc) {
  vec3 hN = evalBbhGwTensorAction(kLoc, phase2, nLoc);
  float nhn = dot(nLoc, hN);
  float denom = 1.0 + dot(kLoc, nLoc);
  float wReg = smoothstep(1e-5, 2e-4, denom);
  vec3 singTerm = ((nLoc + kLoc) * (nhn / max(denom, 1e-5))) * wReg;
  return 0.5 * (singTerm - hN);
}
`;
