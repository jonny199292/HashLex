"""Pure-Python 3D vec3 <-> ASCII codec for LFM3-1.7B-GraphicAI (zero external deps).

Provides:
  - to_pure_ascii(text): strict 7-bit ASCII sanitizer (all(ord(c) < 128)).
  - ascii_to_vec3(raw): detects 2D ASCII art, extracts normalized vec3 (cx, cy, density)
    and geometric shape class (sphere | cube | pyramid | torus | text).
  - render_sdf_ascii(...): real 3D vec3 SDF ray-marcher for 5 primitives
    (sphere, cube, torus, cone, pyramid) with rotation, central-difference normals,
    Lambertian shading, and optional deterministic jitter driven by entropy.
  - choose_shape(...): honors explicit shape commands or maps Tier 2 state to geometry.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Tuple

CHARS = " .:-=+*#%@"
ART_CHARS = set(".:-=+*#%@/\\|_()[]{}^<>oO0")

SAMPLE_SPHERE_ASCII = "\n".join([
    "      .::==::.      ",
    "    .:=++**++=:.    ",
    "   .=+*##%%##*+=.   ",
    "   :+*#%@@@@%#*+:   ",
    "   :+*#%@@@@%#*+:   ",
    "   .=+*##%%##*+=.   ",
    "    .:=++**++=:.    ",
    "      .::==::.      ",
])

SAMPLE_CUBE_ASCII = "\n".join([
    "  +--------------+  ",
    "  |##############|  ",
    "  |##############|  ",
    "  |##############|  ",
    "  |##############|  ",
    "  |##############|  ",
    "  +--------------+  ",
])

SAMPLE_TRIANGLE_ASCII = "\n".join([
    "         /\\         ",
    "        /++\\        ",
    "       /++++\\       ",
    "      /######\\      ",
    "     /########\\     ",
    "    /##########\\    ",
    "   +------------+   ",
])


def to_pure_ascii(text: str) -> str:
    """Transliterate common Unicode punctuation and strip non-7-bit chars."""
    repls = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u00b0": " deg ",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
        "\u00d7": "x",
        "\u00f7": "/",
        "\u2248": "~",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    s = text
    for k, v in repls.items():
        s = s.replace(k, v)
    return "".join(c if ord(c) < 128 else "" for c in s)


def ascii_to_vec3(raw: str) -> Dict[str, Any]:
    """Analyze user ASCII input into a normalized vec3 (cx, cy, density) and shape label."""
    s = to_pure_ascii(raw).rstrip("\n")
    lines = s.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    if len(non_empty) < 3:
        # Short text input: encode deterministic character centroid/density
        b = s.encode("ascii", errors="ignore")
        if not b:
            return {"is_ascii_art": False, "shape": "text", "vec3": [0.0, 0.0, 0.0], "lines": len(lines), "width": 0}
        mean_b = sum(b) / len(b) / 127.0
        uniq = len(set(b)) / max(1, len(b))
        dens = min(1.0, len(b) / 80.0)
        return {
            "is_ascii_art": False,
            "shape": "text",
            "vec3": [round(mean_b * 2.0 - 1.0, 3), round(uniq * 2.0 - 1.0, 3), round(dens, 3)],
            "lines": len(lines),
            "width": max((len(ln) for ln in lines), default=0),
        }

    # Check if this looks like 2D ASCII art (symbolic / dense drawing lines or grid)
    total_nonspace = sum(1 for ln in non_empty for c in ln if c != " ")
    alpha_count = sum(1 for ln in non_empty for c in ln if ("a" <= c.lower() <= "z") and c not in "oO")
    art_sym_count = sum(1 for ln in non_empty for c in ln if c in ART_CHARS)
    sym_ratio = art_sym_count / max(1, total_nonspace)
    alpha_ratio = alpha_count / max(1, total_nonspace)
    is_art = sym_ratio >= 0.45 or (alpha_ratio < 0.35 and total_nonspace >= 12)

    if not is_art:
        b = s.encode("ascii", errors="ignore")
        mean_b = sum(b) / max(1, len(b)) / 127.0
        uniq = len(set(b)) / max(1, len(b))
        return {
            "is_ascii_art": False,
            "shape": "text",
            "vec3": [round(mean_b * 2.0 - 1.0, 3), round(uniq * 2.0 - 1.0, 3), round(min(1.0, len(b) / 120.0), 3)],
            "lines": len(lines),
            "width": max((len(ln) for ln in lines), default=0),
        }

    # Trim blank leading/trailing rows and compute bounding box of non-space pixels
    pts: List[Tuple[int, int]] = []
    for y, ln in enumerate(lines):
        for x, ch in enumerate(ln):
            if ch != " ":
                pts.append((x, y))
    if not pts:
        return {"is_ascii_art": False, "shape": "text", "vec3": [0.0, 0.0, 0.0], "lines": len(lines), "width": 0}

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    bw = max(1, max_x - min_x + 1)
    bh = max(1, max_y - min_y + 1)

    cx = ((sum(xs) / len(xs)) - min_x) / max(1, bw - 1) * 2.0 - 1.0 if bw > 1 else 0.0
    cy = ((sum(ys) / len(ys)) - min_y) / max(1, bh - 1) * 2.0 - 1.0 if bh > 1 else 0.0
    density = len(pts) / float(bw * bh)

    # Geometric shape classifier over bounding box
    pt_set = set(pts)
    row_widths: List[int] = []
    for y in range(min_y, max_y + 1):
        rxs = [x for x in range(min_x, max_x + 1) if (x, y) in pt_set]
        row_widths.append((max(rxs) - min(rxs) + 1) if rxs else 0)

    top_w = sum(row_widths[: max(1, bh // 3)]) / max(1, bh // 3)
    bot_w = sum(row_widths[-max(1, bh // 3) :]) / max(1, bh // 3)

    # Hollow center check (for torus / ring)
    mid_x0 = min_x + int(bw * 0.35)
    mid_x1 = min_x + int(bw * 0.65) + 1
    mid_y0 = min_y + int(bh * 0.35)
    mid_y1 = min_y + int(bh * 0.65) + 1
    mid_pts = sum(1 for y in range(mid_y0, mid_y1) for x in range(mid_x0, mid_x1) if (x, y) in pt_set)
    mid_area = max(1, (mid_x1 - mid_x0) * (mid_y1 - mid_y0))
    mid_fill = mid_pts / mid_area

    # Corner fill check (cube/box fills corners; sphere/circle leaves corners empty)
    corner_coords = [
        (min_x, min_y),
        (max_x, min_y),
        (min_x, max_y),
        (max_x, max_y),
    ]
    corner_hits = sum(1 for c in corner_coords if c in pt_set)

    if bot_w > top_w * 1.6 and cy > 0.05:
        shape = "pyramid"
    elif mid_fill < 0.25 and corner_hits <= 1:
        shape = "torus"
    elif corner_hits >= 3 and density >= 0.72:
        shape = "cube"
    else:
        shape = "sphere"

    return {
        "is_ascii_art": True,
        "shape": shape,
        "vec3": [round(cx, 3), round(cy, 3), round(density, 3)],
        "lines": bh,
        "width": bw,
    }


def _v_norm(x: float, y: float, z: float) -> Tuple[float, float, float]:
    l = math.sqrt(x * x + y * y + z * z) or 1.0
    return (x / l, y / l, z / l)


def _v_dot(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _rot_xy(x: float, y: float, z: float, cx: float, sx: float, cy: float, sy: float) -> Tuple[float, float, float]:
    # Rotate around X then Y
    y1 = y * cx - z * sx
    z1 = y * sx + z * cx
    x2 = x * cy + z1 * sy
    z2 = -x * sy + z1 * cy
    return (x2, y1, z2)


def _sdf(shape: str, x: float, y: float, z: float) -> float:
    if shape == "cube":
        bx, by, bz = abs(x) - 0.72, abs(y) - 0.72, abs(z) - 0.72
        out = math.sqrt(max(bx, 0.0) ** 2 + max(by, 0.0) ** 2 + max(bz, 0.0) ** 2)
        return out + min(max(bx, max(by, bz)), 0.0)
    if shape == "torus":
        qx = math.sqrt(x * x + z * z) - 0.72
        return math.sqrt(qx * qx + y * y) - 0.28
    if shape == "cone":
        # Upright cone centered around origin
        q = math.sqrt(x * x + z * z)
        h = 0.85 - y
        d_side = (q * 0.82 - h * 0.57)
        d_bot = y + 0.75
        d_top = y - 0.85
        return max(d_side, -d_bot, d_top)
    if shape == "pyramid":
        # 4-sided pyramid centered around origin
        ax, az = abs(x), abs(z)
        h = 0.85 - y
        d_side = max(ax, az) * 0.82 - h * 0.55
        d_bot = y + 0.75
        d_top = y - 0.85
        return max(d_side, -d_bot, d_top)
    # Default: sphere
    return math.sqrt(x * x + y * y + z * z) - 0.92


def render_sdf_ascii(
    shape: str = "sphere",
    rx: float = 0.45,
    ry: float = 0.65,
    light: Tuple[float, float, float] = (-0.6, -0.7, -0.4),
    jitter: float = 0.0,
    w: int = 48,
    h: int = 18,
) -> str:
    """Render a 3D SDF primitive to pure 7-bit ASCII via CPU vec3 ray-marching."""
    sh = shape if shape in ("sphere", "cube", "torus", "cone", "pyramid") else "sphere"
    ld = _v_norm(light[0], light[1], light[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    aspect = (w / max(1, h)) * 0.52
    eps = 0.015
    cam_z = -3.0

    def map_d(px: float, py: float, pz: float) -> float:
        qx, qy, qz = _rot_xy(px, py, pz, cx, sx, cy, sy)
        return _sdf(sh, qx, qy, qz)

    lines: List[str] = []
    for row_i in range(h):
        ny = (row_i / max(1, h - 1)) * 2.0 - 1.0
        row_chars: List[str] = []
        for col_i in range(w):
            nx = ((col_i / max(1, w - 1)) * 2.0 - 1.0) * aspect
            rd = _v_norm(nx, ny, 1.55)
            t = 0.5
            hit = False
            px = py = pz = 0.0
            for _ in range(28):
                px = rd[0] * t
                py = rd[1] * t
                pz = cam_z + rd[2] * t
                d = map_d(px, py, pz)
                if d < 0.012:
                    hit = True
                    break
                t += d
                if t > 6.5:
                    break
            if not hit:
                row_chars.append(" ")
                continue
            # Central-difference surface normal
            nx_v = map_d(px + eps, py, pz) - map_d(px - eps, py, pz)
            ny_v = map_d(px, py + eps, pz) - map_d(px, py - eps, pz)
            nz_v = map_d(px, py, pz + eps) - map_d(px, py, pz - eps)
            n = _v_norm(nx_v, ny_v, nz_v)
            diff = max(0.08, _v_dot(n, ld))
            if jitter > 0.0:
                # Deterministic pseudo-random ripple proportional to entropy/uncertainty
                hval = math.sin(col_i * 12.9898 + row_i * 78.233 + rx * 4.1) * 43758.5453
                noise = (hval - math.floor(hval)) * 2.0 - 1.0
                if abs(noise) > (1.0 - min(0.55, jitter * 0.9)):
                    row_chars.append(" ")
                    continue
                diff = max(0.0, min(1.0, diff + noise * jitter * 0.6))
            idx = min(len(CHARS) - 1, max(1, int(diff * (len(CHARS) - 1))))
            row_chars.append(CHARS[idx])
        lines.append("".join(row_chars))
    return "\n".join(lines)


def choose_shape(
    prompt: str,
    input_info: Dict[str, Any],
    verdict: str,
    path: str,
    h_mean: float,
) -> str:
    low = prompt.lower()
    for kw in ("torus", "donut", "cube", "box", "sphere", "ball", "cone", "pyramid", "triangle"):
        if re.search(rf"\b{kw}\b", low):
            if kw in ("donut",):
                return "torus"
            if kw in ("box",):
                return "cube"
            if kw in ("ball",):
                return "sphere"
            if kw in ("triangle",):
                return "pyramid"
            return kw
    if input_info.get("is_ascii_art") and input_info.get("shape") in ("sphere", "cube", "pyramid", "torus", "cone"):
        return str(input_info["shape"])
    if verdict in ("ABSTAIN", "REVISE", "REJECT") or h_mean >= 2.0:
        return "torus"
    if verdict == "LOOKUP" or path.startswith("lookup:"):
        return "sphere"
    if path in ("kb+gpu", "graph+gpu"):
        return "pyramid"
    return "sphere"


def _fmt_num(x: float) -> str:
    if abs(x) < 1e-9:
        return "0"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return str(round(x, 6)).rstrip("0").rstrip(".")


def _parse_vec3_list(text: str) -> List[Tuple[float, float, float]]:
    out: List[Tuple[float, float, float]] = []
    num = r"-?\d+(?:\.\d+)?"
    for m in re.finditer(rf"\(\s*({num})\s*,\s*({num})\s*,\s*({num})\s*\)", text):
        out.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return out


def _parse_vec2_list(text: str) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    num = r"-?\d+(?:\.\d+)?"
    for m in re.finditer(rf"\(\s*({num})\s*,\s*({num})\s*\)", text):
        out.append((float(m.group(1)), float(m.group(2))))
    return out


def _safe_norm3(v: Tuple[float, float, float]) -> List[float]:
    nx, ny, nz = _v_norm(v[0], v[1], v[2])
    return [round(nx, 3), round(ny, 3), round(nz, 3)]


def solve_vec_math(prompt: str) -> Optional[Dict[str, Any]]:
    """Deterministic Tier 0 solver for 3D vector/geometry & quadratic math (<0.1 ms, no eval)."""
    s = to_pure_ascii(prompt)
    low = s.lower()

    # 1. Lambertian diffuse intensity: max(0, dot(n, l))
    if "lambert" in low or ("max(0" in low and "dot" in low):
        vecs = _parse_vec3_list(s)
        if len(vecs) >= 2:
            n, l = vecs[0], vecs[1]
            dp = _v_dot(n, l)
            val = max(0.0, dp)
            return {
                "tag": "lambert",
                "answer": f"[vec3_math] max(0, dot(n, l)) = {_fmt_num(val)}",
                "shape": "sphere",
                "vec3": _safe_norm3(l),
            }

    # 2. 3D Dot product
    if "dot product" in low:
        vecs = _parse_vec3_list(s)
        if len(vecs) >= 2:
            a, b = vecs[0], vecs[1]
            dp = _v_dot(a, b)
            return {
                "tag": "dot3",
                "answer": f"[vec3_math] dot(a, b) = {_fmt_num(dp)}",
                "shape": "sphere",
                "vec3": _safe_norm3(a),
            }

    # 3. 3D Cross product
    if "cross product" in low:
        vecs = _parse_vec3_list(s)
        if len(vecs) >= 2:
            a, b = vecs[0], vecs[1]
            cx = a[1] * b[2] - a[2] * b[1]
            cy = a[2] * b[0] - a[0] * b[2]
            cz = a[0] * b[1] - a[1] * b[0]
            c = (cx, cy, cz)
            return {
                "tag": "cross3",
                "answer": f"[vec3_math] cross(a, b) = ({_fmt_num(cx)}, {_fmt_num(cy)}, {_fmt_num(cz)})",
                "shape": "pyramid",
                "vec3": _safe_norm3(c),
            }

    # 4. 3D Euclidean length / magnitude / norm
    if any(k in low for k in ("euclidean length", "magnitude", "vector norm")):
        vecs = _parse_vec3_list(s)
        if len(vecs) >= 1:
            v = vecs[0]
            mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            return {
                "tag": "norm3",
                "answer": f"[vec3_math] ||v|| = {_fmt_num(mag)}",
                "shape": "sphere",
                "vec3": _safe_norm3(v),
            }

    # 5. 2D rotation by degrees
    if "rotate" in low and ("degree" in low or "deg" in low):
        vecs2 = _parse_vec2_list(s)
        ang_m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:degrees?|deg)\b", low)
        if vecs2 and ang_m:
            x, y = vecs2[0]
            deg = float(ang_m.group(1))
            if "clockwise" in low and "counterclockwise" not in low and "counter-clockwise" not in low:
                deg = -deg
            rad = math.radians(deg)
            rx = x * math.cos(rad) - y * math.sin(rad)
            ry = x * math.sin(rad) + y * math.cos(rad)
            return {
                "tag": "rot2d",
                "answer": f"[vec3_math] rotated = ({_fmt_num(rx)}, {_fmt_num(ry)})",
                "shape": "pyramid",
                "vec3": _safe_norm3((rx, ry, 0.25)),
            }

    # 6. Cube volume & surface area
    if "cube" in low and ("volume" in low or "surface area" in low):
        sm = re.search(r"side(?:\s+length)?\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)", low)
        if sm:
            side = float(sm.group(1))
            vol = side ** 3
            area = 6.0 * (side ** 2)
            return {
                "tag": "cube_vol_area",
                "answer": f"[vec3_math] Volume = {_fmt_num(vol)}, Surface Area = {_fmt_num(area)}",
                "shape": "cube",
                "vec3": [0.577, -0.577, 0.577],
            }

    # 7. Quadratic equation ax^2 + bx + c = 0
    qm = re.search(
        r"([+-]?\s*\d*(?:\.\d+)?)\s*\*?\s*x\s*\^\s*2\s*([+-]\s*\d*(?:\.\d+)?)\s*\*?\s*x\s*([+-]\s*\d+(?:\.\d+)?)\s*=\s*0",
        low,
    )
    if qm:
        def _coef(raw: str) -> float:
            t = raw.replace(" ", "")
            if t in ("", "+"):
                return 1.0
            if t == "-":
                return -1.0
            return float(t)

        a = _coef(qm.group(1))
        b = _coef(qm.group(2))
        c = _coef(qm.group(3))
        if abs(a) > 1e-12:
            disc = b * b - 4.0 * a * c
            if disc < 0:
                ans = "[vec3_math] no real roots"
            elif abs(disc) < 1e-12:
                r = -b / (2.0 * a)
                ans = f"[vec3_math] root: x = {_fmt_num(r)}"
            else:
                sd = math.sqrt(disc)
                r1, r2 = sorted([(-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)])
                ans = f"[vec3_math] roots: x1 = {_fmt_num(r1)}, x2 = {_fmt_num(r2)}"
            return {
                "tag": "quadratic",
                "answer": ans,
                "shape": "sphere",
                "vec3": _safe_norm3((a, b / 10.0, c / 10.0)),
            }

    return None
