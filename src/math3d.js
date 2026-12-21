// Pure ES-module 3D Gaussian Splatting & SDF math core (zero dependencies).
// Implements Kerbl et al. (2023) covariance Σ = R·S·S^T·R^T and 2D EWA splat
// projection Σ_2d = J·W·Σ·W^T·J^T alongside analytical SDF primitives & smin.

export const vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const vScale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const vCross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const vLen = (a) => Math.sqrt(vDot(a, a));
export const vNorm = (a) => {
  const l = vLen(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
export const vLerp = (a, b, t) => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];

// Normalized quaternion [w, x, y, z] -> row-major 3x3 rotation matrix
export function quatToMat3(q) {
  let [w, x, y, z] = q;
  const n = Math.hypot(w, x, y, z) || 1;
  w /= n; x /= n; y /= n; z /= n;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),
    2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y),
  ];
}

export function mat3Mul(a, b) {
  const o = new Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      o[r * 3 + c] =
        a[r * 3 + 0] * b[0 * 3 + c] +
        a[r * 3 + 1] * b[1 * 3 + c] +
        a[r * 3 + 2] * b[2 * 3 + c];
    }
  }
  return o;
}

export function mat3T(m) {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

export function mat3MulVec(m, v) {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

// 3D covariance Σ = R · diag(sx², sy², sz²) · R^T (symmetric positive-definite)
export function cov3d(scale, quat) {
  const R = quatToMat3(quat);
  const s2x = Math.max(1e-6, scale[0] * scale[0]);
  const s2y = Math.max(1e-6, scale[1] * scale[1]);
  const s2z = Math.max(1e-6, scale[2] * scale[2]);
  // M = R * S² (scale columns of R)
  const M = [
    R[0] * s2x, R[1] * s2y, R[2] * s2z,
    R[3] * s2x, R[4] * s2y, R[5] * s2z,
    R[6] * s2x, R[7] * s2y, R[8] * s2z,
  ];
  return mat3Mul(M, mat3T(R));
}

export function inv3x3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const inv = 1 / det;
  return [A * inv, D * inv, G * inv, B * inv, E * inv, H * inv, C * inv, F * inv, I * inv];
}

// Squared Mahalanobis distance (p - mu)^T Σ^-1 (p - mu)
export function mahalanobisSq(p, mu, invCov) {
  const d = vSub(p, mu);
  const q = mat3MulVec(invCov, d);
  return Math.max(0, vDot(d, q));
}

// Evaluate Gaussian blob density α · exp(-0.5 · d_M²)
export function evalGaussianDensity(p, g) {
  const inv = g.invCov3 || inv3x3(g.cov3 || cov3d(g.scale, g.quat));
  if (!inv) return 0;
  const d2 = mahalanobisSq(p, g.mu, inv);
  if (d2 > 18) return 0;
  return (g.opacity ?? 1) * Math.exp(-0.5 * d2);
}

// Build orbit camera rotation matrix W (world -> camera) + camera eye position
export function buildOrbitCamera(yaw, pitch, dist) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const eye = [dist * cp * sy, dist * sp, dist * cp * cy];
  const fwd = vNorm(vScale(eye, -1));
  const worldUp = [0, 1, 0];
  const right = vNorm(vCross(fwd, worldUp));
  const up = vCross(right, fwd);
  // Rows of W are right, up, -fwd (so camera looks along +Z in view coords via z = dot(p - eye, fwd))
  const W = [
    right[0], right[1], right[2],
    -up[0],   -up[1],   -up[2],
    fwd[0],   fwd[1],   fwd[2],
  ];
  return { eye, right, up, fwd, W };
}

// 3DGS EWA Splat Projection: Σ_2d = J · W · Σ · W^T · J^T -> 2x2 eigenvalues & angle
export function projectGaussian2D(mu, cov3, cam, focal, cx, cy) {
  const rel = vSub(mu, cam.eye);
  const t = mat3MulVec(cam.W, rel);
  const z = t[2];
  if (z <= 0.15) return null;

  const invZ = 1 / z;
  const invZ2 = invZ * invZ;
  const sx = cx + focal * t[0] * invZ;
  const sy = cy + focal * t[1] * invZ;

  // View-space covariance: T = W * cov3 * W^T
  const V = mat3Mul(mat3Mul(cam.W, cov3), mat3T(cam.W));

  // Jacobian J of perspective projection (2x3)
  const j00 = focal * invZ, j02 = -focal * t[0] * invZ2;
  const j11 = focal * invZ, j12 = -focal * t[1] * invZ2;

  // Compute Σ_2d = J · V · J^T (2x2 symmetric, add small low-pass filter 0.35 px²)
  const a00 = j00 * (V[0] * j00 + V[2] * j02) + j02 * (V[6] * j00 + V[8] * j02) + 0.35;
  const a01 = j00 * (V[1] * j11 + V[2] * j12) + j02 * (V[7] * j11 + V[8] * j12);
  const a11 = j11 * (V[4] * j11 + V[5] * j12) + j12 * (V[7] * j11 + V[8] * j12) + 0.35;

  const mid = 0.5 * (a00 + a11);
  const det = a00 * a11 - a01 * a01;
  const disc = Math.sqrt(Math.max(0.01, mid * mid - det));
  const lam1 = Math.max(0.5, mid + disc);
  const lam2 = Math.max(0.5, mid - disc);
  // 2.2 sigma covers ~97% of visible soft Gaussian energy
  const rx = Math.min(180, 2.2 * Math.sqrt(lam1));
  const ry = Math.min(180, 2.2 * Math.sqrt(lam2));
  const theta = 0.5 * Math.atan2(2 * a01, a00 - a11);
  return { sx, sy, depth: z, rx, ry, theta, lam1, lam2 };
}

// Analytical SDF primitives + polynomial smooth-min
export const sdfSphere = (p, c, r) => vLen(vSub(p, c)) - r;

export function sdfBox(p, c, b) {
  const qx = Math.abs(p[0] - c[0]) - b[0];
  const qy = Math.abs(p[1] - c[1]) - b[1];
  const qz = Math.abs(p[2] - c[2]) - b[2];
  const out = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
  return out + Math.min(Math.max(qx, qy, qz), 0);
}

export function sdfTorus(p, c, majorR, minorR) {
  const dx = p[0] - c[0], dy = p[1] - c[1], dz = p[2] - c[2];
  const qx = Math.hypot(dx, dz) - majorR;
  return Math.hypot(qx, dy) - minorR;
}

export function sdfCapsule(p, a, b, r) {
  const pa = vSub(p, a);
  const ba = vSub(b, a);
  const h = Math.max(0, Math.min(1, vDot(pa, ba) / (vDot(ba, ba) || 1)));
  return vLen(vSub(pa, vScale(ba, h))) - r;
}

export function sdfCone(p, c, r, h) {
  const q = Math.hypot(p[0] - c[0], p[2] - c[2]);
  const py = p[1] - c[1];
  const dSide = (q * h - (h * 0.5 - py) * r) / (Math.hypot(r, h) || 1);
  return Math.max(dSide, -py - h * 0.5, py - h * 0.5);
}

export function smin(a, b, k = 0.25) {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

// Ray vs. 3D Gaussian ellipsoid intersection: (p - mu)^T * invCov3 * (p - mu) = radiusSq
export function rayHitEllipsoid(ro, rd, mu, invCov3, radiusSq = 2.6) {
  if (!invCov3) return null;
  const oc = vSub(ro, mu);
  const Mrd = mat3MulVec(invCov3, rd);
  const Moc = mat3MulVec(invCov3, oc);
  const a = vDot(rd, Mrd);
  if (a <= 1e-12) return null;
  const b = 2 * vDot(oc, Mrd);
  const c = vDot(oc, Moc) - radiusSq;
  const disc = b * b - 4 * a * c;
  if (disc < 0) return null;
  const sd = Math.sqrt(disc);
  let t = (-b - sd) / (2 * a);
  if (t < 0.04) t = (-b + sd) / (2 * a);
  if (t < 0.04) return null;
  const hit = vAdd(ro, vScale(rd, t));
  let n = vNorm(mat3MulVec(invCov3, vSub(hit, mu)));
  if (vDot(n, rd) > 0) n = vScale(n, -1);
  const refl = vNorm(vSub(rd, vScale(n, 2 * vDot(rd, n))));
  return { t, hit, normal: n, refl };
}
