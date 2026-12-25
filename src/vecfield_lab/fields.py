"""Synthetic 3D scalar/vector field catalog and naive finite-difference operators."""

from __future__ import annotations

import math
from typing import Callable, Dict

from vecfield_lab.models import ScalarFieldSpec, Vec3, VectorFieldSpec


SCALAR_FIELDS: Dict[str, ScalarFieldSpec] = {
    "quadratic_bowl": ScalarFieldSpec(
        "quadratic_bowl",
        "Quadratic Bowl",
        "0.5*(x^2 + 2*y^2 + 3*z^2)",
        "Anisotropic elliptic potential with minimum at the origin.",
        lambda x, y, z: 0.5 * (x * x + 2.0 * y * y + 3.0 * z * z),
    ),
    "cubic_potential": ScalarFieldSpec(
        "cubic_potential",
        "Cubic Mixed Potential",
        "(x^3 + y^3 + z^3)/3 + x*y*z",
        "Exact scalar potential for the conservative_cubic vector field.",
        lambda x, y, z: (x * x * x + y * y * y + z * z * z) / 3.0 + x * y * z,
    ),
    "trig_wave": ScalarFieldSpec(
        "trig_wave",
        "Trigonometric Wave",
        "sin(x)*cos(y) + 0.5*z^2",
        "Smooth periodic scalar landscape with saddle and extrema lattice.",
        lambda x, y, z: math.sin(x) * math.cos(y) + 0.5 * z * z,
    ),
}


def _f_radial_source(x: float, y: float, z: float) -> Vec3:
    scale = 1.0 + 0.25 * (x * x + y * y + z * z)
    return Vec3(x * scale, y * scale, z * scale)


VECTOR_FIELDS: Dict[str, VectorFieldSpec] = {
    "swirl_vortex": VectorFieldSpec(
        "swirl_vortex",
        "Swirl Vortex",
        "(-y, x, z)",
        "Uniform rotation about z-axis with constant divergence 1 and curl (0, 0, 2).",
        lambda x, y, z: Vec3(-y, x, z),
    ),
    "twisted_curl": VectorFieldSpec(
        "twisted_curl",
        "Twisted Solenoidal Curl",
        "(-y*z, x*z, x^2 + y^2)",
        "Divergence-free 3D field with spatially varying curl (2y - x, -2x - y, 2z).",
        lambda x, y, z: Vec3(-y * z, x * z, x * x + y * y),
        solenoidal=True,
    ),
    "conservative_cubic": VectorFieldSpec(
        "conservative_cubic",
        "Conservative Cubic",
        "(x^2 + y*z, y^2 + x*z, z^2 + x*y)",
        "Curl-free gradient field of (x^3 + y^3 + z^3)/3 + x*y*z.",
        lambda x, y, z: Vec3(x * x + y * z, y * y + x * z, z * z + x * y),
        conservative=True,
    ),
    "radial_source": VectorFieldSpec(
        "radial_source",
        "Radial Expansion Source",
        "(1 + 0.25*r^2) * (x, y, z)",
        "Smooth radial source with curl 0 and divergence 3 + 1.25*r^2.",
        _f_radial_source,
        conservative=True,
    ),
    "planar_green_mix": VectorFieldSpec(
        "planar_green_mix",
        "Planar Cubic Circulation",
        "(-y^3 + x^2*y, x^3 + x*y^2, z)",
        "Nonlinear planar field with non-constant 2D curl 2*x^2 + 4*y^2.",
        lambda x, y, z: Vec3(-y * y * y + x * x * y, x * x * x + x * y * y, z),
    ),
}


def get_scalar_field(name: str) -> ScalarFieldSpec:
    if name not in SCALAR_FIELDS:
        raise KeyError(f"Unknown scalar field: {name}")
    return SCALAR_FIELDS[name]


def get_vector_field(name: str) -> VectorFieldSpec:
    if name not in VECTOR_FIELDS:
        raise KeyError(f"Unknown vector field: {name}")
    return VECTOR_FIELDS[name]


def finite_diff_gradient(
    scalar_fn: Callable[[float, float, float], float],
    point: Vec3,
    h: float = 1e-5,
) -> Vec3:
    """Naive central finite-difference gradient of a scalar field."""
    inv = 0.5 / h
    dx = (scalar_fn(point.x + h, point.y, point.z) - scalar_fn(point.x - h, point.y, point.z)) * inv
    dy = (scalar_fn(point.x, point.y + h, point.z) - scalar_fn(point.x, point.y - h, point.z)) * inv
    dz = (scalar_fn(point.x, point.y, point.z + h) - scalar_fn(point.x, point.y, point.z - h)) * inv
    return Vec3(dx, dy, dz)


def finite_diff_divergence(
    field_fn: Callable[[float, float, float], Vec3],
    point: Vec3,
    h: float = 1e-5,
) -> float:
    """Naive central finite-difference divergence of a 3D vector field."""
    inv = 0.5 / h
    dp_dx = (field_fn(point.x + h, point.y, point.z).x - field_fn(point.x - h, point.y, point.z).x) * inv
    dq_dy = (field_fn(point.x, point.y + h, point.z).y - field_fn(point.x, point.y - h, point.z).y) * inv
    dr_dz = (field_fn(point.x, point.y, point.z + h).z - field_fn(point.x, point.y, point.z - h).z) * inv
    return dp_dx + dq_dy + dr_dz


def finite_diff_curl(
    field_fn: Callable[[float, float, float], Vec3],
    point: Vec3,
    h: float = 1e-5,
) -> Vec3:
    """Naive central finite-difference curl of a 3D vector field."""
    inv = 0.5 / h
    fx_p, fx_m = field_fn(point.x + h, point.y, point.z), field_fn(point.x - h, point.y, point.z)
    fy_p, fy_m = field_fn(point.x, point.y + h, point.z), field_fn(point.x, point.y - h, point.z)
    fz_p, fz_m = field_fn(point.x, point.y, point.z + h), field_fn(point.x, point.y, point.z - h)
    return Vec3(
        (fy_p.z - fy_m.z - (fz_p.y - fz_m.y)) * inv,
        (fz_p.x - fz_m.x - (fx_p.z - fx_m.z)) * inv,
        (fx_p.y - fx_m.y - (fy_p.x - fy_m.x)) * inv,
    )
