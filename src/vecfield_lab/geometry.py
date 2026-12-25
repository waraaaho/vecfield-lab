"""Parametric curves, oriented surface patches, and 3D solid regions."""

from __future__ import annotations

import math
from typing import Dict

from vecfield_lab.models import CurveSpec, SurfaceSpec, Vec3, VolumeSpec

TWO_PI = 2.0 * math.pi


def _sphere_point(phi: float, theta: float) -> Vec3:
    sp = math.sin(phi)
    return Vec3(sp * math.cos(theta), sp * math.sin(theta), math.cos(phi))


def _ball_chart(r: float, phi: float, theta: float) -> Vec3:
    sp = math.sin(phi)
    return Vec3(r * sp * math.cos(theta), r * sp * math.sin(theta), r * math.cos(phi))


CURVES: Dict[str, CurveSpec] = {
    "unit_circle_xy": CurveSpec(
        "unit_circle_xy",
        "Unit Circle (XY Plane)",
        "Counterclockwise unit circle in z = 0; shared boundary for disk, hemisphere, and paraboloid.",
        0.0,
        TWO_PI,
        True,
        lambda t: Vec3(math.cos(t), math.sin(t), 0.0),
    ),
    "unit_helix": CurveSpec(
        "unit_helix",
        "Unit Helix",
        "Single-turn ascending circular helix from (1, 0, 0) to (1, 0, 1).",
        0.0,
        TWO_PI,
        False,
        lambda t: Vec3(math.cos(t), math.sin(t), t / TWO_PI),
    ),
    "tilted_ellipse": CurveSpec(
        "tilted_ellipse",
        "Tilted 3D Ellipse",
        "Closed planar ellipse tilted out of the XY plane.",
        0.0,
        TWO_PI,
        True,
        lambda t: Vec3(1.2 * math.cos(t), 0.8 * math.sin(t), 0.4 * math.cos(t)),
    ),
}

SURFACES: Dict[str, SurfaceSpec] = {
    "unit_disk": SurfaceSpec(
        "unit_disk",
        "Unit Disk (z = 0)",
        "Planar unit disk oriented with upward normal +z.",
        0.0, 1.0, 0.0, TWO_PI, False, "unit_circle_xy",
        lambda r, th: Vec3(r * math.cos(th), r * math.sin(th), 0.0),
    ),
    "upper_hemisphere": SurfaceSpec(
        "upper_hemisphere",
        "Upper Unit Hemisphere",
        "Outward-oriented upper hemisphere sharing the unit_circle_xy boundary.",
        0.0, 0.5 * math.pi, 0.0, TWO_PI, False, "unit_circle_xy",
        _sphere_point,
    ),
    "paraboloid_cap": SurfaceSpec(
        "paraboloid_cap",
        "Paraboloid Cap (z = 1 - r^2)",
        "Upward-oriented paraboloid cap sharing the unit_circle_xy boundary.",
        0.0, 1.0, 0.0, TWO_PI, False, "unit_circle_xy",
        lambda r, th: Vec3(r * math.cos(th), r * math.sin(th), 1.0 - r * r),
    ),
    "unit_sphere": SurfaceSpec(
        "unit_sphere",
        "Unit Sphere",
        "Closed outward-oriented unit sphere bounding unit_ball.",
        0.0, math.pi, 0.0, TWO_PI, True, "",
        _sphere_point,
    ),
    "cube_pos_x": SurfaceSpec("cube_pos_x", "Cube +X", "Outward +X face.", -1.0, 1.0, -1.0, 1.0, False, "", lambda u, v: Vec3(1.0, u, v)),
    "cube_neg_x": SurfaceSpec("cube_neg_x", "Cube -X", "Outward -X face.", -1.0, 1.0, -1.0, 1.0, False, "", lambda u, v: Vec3(-1.0, v, u)),
    "cube_pos_y": SurfaceSpec("cube_pos_y", "Cube +Y", "Outward +Y face.", -1.0, 1.0, -1.0, 1.0, False, "", lambda u, v: Vec3(v, 1.0, u)),
    "cube_neg_y": SurfaceSpec("cube_neg_y", "Cube -Y", "Outward -Y face.", -1.0, 1.0, -1.0, 1.0, False, "", lambda u, v: Vec3(u, -1.0, v)),
    "cube_pos_z": SurfaceSpec("cube_pos_z", "Cube +Z", "Outward +Z face.", -1.0, 1.0, -1.0, 1.0, False, "", lambda u, v: Vec3(u, v, 1.0)),
    "cube_neg_z": SurfaceSpec("cube_neg_z", "Cube -Z", "Outward -Z face.", -1.0, 1.0, -1.0, 1.0, False, "", lambda u, v: Vec3(v, u, -1.0)),
}

VOLUMES: Dict[str, VolumeSpec] = {
    "unit_ball": VolumeSpec(
        "unit_ball",
        "Unit Ball (Spherical Chart)",
        "Solid unit ball parameterized in spherical coordinates (r, phi, theta).",
        0.0, 1.0, 0.0, math.pi, 0.0, TWO_PI,
        ("unit_sphere",),
        _ball_chart,
    ),
    "unit_cube": VolumeSpec(
        "unit_cube",
        "Cube [-1, 1]^3 (6 Outward Faces)",
        "Multi-face solid cube bounded by six outward-oriented planar faces.",
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0,
        ("cube_pos_x", "cube_neg_x", "cube_pos_y", "cube_neg_y", "cube_pos_z", "cube_neg_z"),
        lambda x, y, z: Vec3(x, y, z),
    ),
}


def get_curve(name: str) -> CurveSpec:
    if name not in CURVES:
        raise KeyError(f"Unknown curve: {name}")
    return CURVES[name]


def get_surface(name: str) -> SurfaceSpec:
    if name not in SURFACES:
        raise KeyError(f"Unknown surface: {name}")
    return SURFACES[name]


def get_volume(name: str) -> VolumeSpec:
    if name not in VOLUMES:
        raise KeyError(f"Unknown volume: {name}")
    return VOLUMES[name]


def curve_tangent(curve: CurveSpec, t: float, h: float = 1e-5) -> Vec3:
    """Naive central finite-difference curve velocity vector r'(t)."""
    return (curve.position(t + h) - curve.position(t - h)).scale(0.5 / h)


def surface_normal_element(surface: SurfaceSpec, u: float, v: float, h: float = 1e-5) -> Vec3:
    """Naive finite-difference surface area normal vector r_u x r_v."""
    ru = (surface.position(u + h, v) - surface.position(u - h, v)).scale(0.5 / h)
    rv = (surface.position(u, v + h) - surface.position(u, v - h)).scale(0.5 / h)
    return ru.cross(rv)


def volume_jacobian_det(volume: VolumeSpec, u: float, v: float, w: float, h: float = 1e-5) -> float:
    """Naive finite-difference absolute Jacobian determinant |det(r_u, r_v, r_w)|."""
    ru = (volume.chart(u + h, v, w) - volume.chart(u - h, v, w)).scale(0.5 / h)
    rv = (volume.chart(u, v + h, w) - volume.chart(u, v - h, w)).scale(0.5 / h)
    rw = (volume.chart(u, v, w + h) - volume.chart(u, v, w - h)).scale(0.5 / h)
    return abs(ru.dot(rv.cross(rw)))
