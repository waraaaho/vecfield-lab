"""Naive single-threaded uniform midpoint integrators and Euler flow-line tracer."""

from __future__ import annotations

import math
from typing import Callable, Dict, List

from vecfield_lab.fields import finite_diff_curl, finite_diff_divergence
from vecfield_lab.geometry import curve_tangent, surface_normal_element, volume_jacobian_det
from vecfield_lab.models import (
    CurveSpec,
    IntegralResult,
    ScalarFieldSpec,
    SurfaceSpec,
    Vec3,
    VectorFieldSpec,
    VolumeSpec,
)

SLICE_SEEDS = ((-0.9, -0.9), (-0.9, 0.4), (0.4, -0.9), (0.8, 0.8), (0.0, 0.6), (-0.5, 0.0))


def line_integral(field: VectorFieldSpec, curve: CurveSpec, steps: int = 160) -> IntegralResult:
    """Evaluate circulation/work integral of F . dr using uniform midpoint sums."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    dt = (curve.t_max - curve.t_min) / steps
    total = 0.0
    for i in range(steps):
        t = curve.t_min + (i + 0.5) * dt
        pos = curve.position(t)
        total += field.evaluate(pos.x, pos.y, pos.z).dot(curve_tangent(curve, t)) * dt
    return IntegralResult("line_integral", field.name, curve.name, total, steps, {"closed": curve.closed})


def scalar_line_integral(scalar_field: ScalarFieldSpec, curve: CurveSpec, steps: int = 160) -> IntegralResult:
    """Evaluate scalar arc-length integral of f ds using uniform midpoint sums."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    dt = (curve.t_max - curve.t_min) / steps
    total = 0.0
    for i in range(steps):
        t = curve.t_min + (i + 0.5) * dt
        pos = curve.position(t)
        total += scalar_field.evaluate(pos.x, pos.y, pos.z) * curve_tangent(curve, t).norm() * dt
    return IntegralResult("scalar_line_integral", scalar_field.name, curve.name, total, steps, {"closed": curve.closed})


def surface_flux_integral(
    field_fn: Callable[[float, float, float], Vec3],
    field_name: str,
    surface: SurfaceSpec,
    nu: int = 32,
    nv: int = 32,
) -> IntegralResult:
    """Evaluate oriented flux integral of F . dS using uniform 2D midpoint sums."""
    if nu <= 0 or nv <= 0:
        raise ValueError("nu and nv must be positive")
    du = (surface.u_max - surface.u_min) / nu
    dv = (surface.v_max - surface.v_min) / nv
    cell_area = du * dv
    total = 0.0
    for i in range(nu):
        u = surface.u_min + (i + 0.5) * du
        for j in range(nv):
            v = surface.v_min + (j + 0.5) * dv
            pos = surface.position(u, v)
            total += field_fn(pos.x, pos.y, pos.z).dot(surface_normal_element(surface, u, v)) * cell_area
    return IntegralResult("surface_flux", field_name, surface.name, total, nu * nv, {"nu": nu, "nv": nv})


def volume_integral(
    scalar_fn: Callable[[float, float, float], float],
    label: str,
    volume: VolumeSpec,
    nu: int = 16,
    nv: int = 16,
    nw: int = 16,
) -> IntegralResult:
    """Evaluate triple integral over a curvilinear region using uniform 3D midpoint sums."""
    if nu <= 0 or nv <= 0 or nw <= 0:
        raise ValueError("nu, nv, nw must be positive")
    du = (volume.u_max - volume.u_min) / nu
    dv = (volume.v_max - volume.v_min) / nv
    dw = (volume.w_max - volume.w_min) / nw
    cell = du * dv * dw
    total = 0.0
    for i in range(nu):
        u = volume.u_min + (i + 0.5) * du
        for j in range(nv):
            v = volume.v_min + (j + 0.5) * dv
            for k in range(nw):
                w = volume.w_min + (k + 0.5) * dw
                pos = volume.chart(u, v, w)
                total += scalar_fn(pos.x, pos.y, pos.z) * volume_jacobian_det(volume, u, v, w) * cell
    return IntegralResult("volume_integral", label, volume.name, total, nu * nv * nw, {"nu": nu, "nv": nv, "nw": nw})


def trace_streamline(
    field: VectorFieldSpec,
    start: Vec3,
    step_size: float = 0.06,
    max_steps: int = 90,
    bound: float = 2.4,
) -> List[Vec3]:
    """Trace a single 3D flow line using a naive fixed-step forward Euler update."""
    points = [start]
    curr = start
    for _ in range(max_steps):
        vel = field.evaluate(curr.x, curr.y, curr.z)
        speed = vel.norm()
        if speed < 1e-6 or not math.isfinite(speed):
            break
        nxt = curr + vel.scale(step_size / speed)
        if abs(nxt.x) > bound or abs(nxt.y) > bound or abs(nxt.z) > bound:
            break
        points.append(nxt)
        curr = nxt
    return points


def _slice_to_vec3(plane: str, a: float, b: float, offset: float) -> Vec3:
    if plane == "xy":
        return Vec3(a, b, offset)
    if plane == "xz":
        return Vec3(a, offset, b)
    if plane == "yz":
        return Vec3(offset, a, b)
    raise ValueError(f"Unsupported slice plane: {plane}")


def _vec3_to_plane(plane: str, v: Vec3) -> List[float]:
    if plane == "xy":
        return [v.x, v.y]
    if plane == "xz":
        return [v.x, v.z]
    if plane == "yz":
        return [v.y, v.z]
    raise ValueError(f"Unsupported slice plane: {plane}")


def sample_field_slice(
    field: VectorFieldSpec,
    plane: str = "xy",
    offset: float = 0.0,
    grid_n: int = 11,
    extent: float = 1.5,
) -> Dict[str, object]:
    """Sample a 2D slice of a 3D vector field plus baseline Euler flow lines."""
    if grid_n < 3 or grid_n > 31:
        raise ValueError("grid_n must be between 3 and 31")
    step = (2.0 * extent) / (grid_n - 1)
    samples: List[Dict[str, object]] = []
    max_mag, max_abs_div = 0.0, 0.0
    for i in range(grid_n):
        a = -extent + i * step
        for j in range(grid_n):
            b = -extent + j * step
            pt = _slice_to_vec3(plane, a, b, offset)
            vec = field.evaluate(pt.x, pt.y, pt.z)
            div_val = finite_diff_divergence(field.evaluate, pt)
            curl_mag = finite_diff_curl(field.evaluate, pt).norm()
            proj = _vec3_to_plane(plane, vec)
            mag = vec.norm()
            max_mag = max(max_mag, mag)
            max_abs_div = max(max_abs_div, abs(div_val))
            samples.append({
                "a": round(a, 5), "b": round(b, 5), "va": round(proj[0], 5), "vb": round(proj[1], 5),
                "mag": round(mag, 5), "div": round(div_val, 5), "curl_mag": round(curl_mag, 5),
            })

    streamlines = [
        [[round(c, 4) for c in _vec3_to_plane(plane, p)] for p in trace_streamline(
            field, _slice_to_vec3(plane, sa, sb, offset), step_size=0.06, max_steps=65, bound=extent * 1.1
        )]
        for sa, sb in SLICE_SEEDS
    ]
    return {
        "field": field.summary(), "plane": plane, "offset": offset, "extent": extent,
        "grid_n": grid_n, "max_mag": round(max_mag, 5), "max_abs_div": round(max_abs_div, 5),
        "samples": samples, "streamlines": streamlines,
    }
