"""Baseline discrepancy checks for Green, Stokes, and Gauss Divergence theorems."""

from __future__ import annotations

from typing import Dict, List

from vecfield_lab.engine.integrators import line_integral, surface_flux_integral, volume_integral
from vecfield_lab.fields import finite_diff_curl, finite_diff_divergence, get_vector_field
from vecfield_lab.geometry import get_curve, get_surface, get_volume
from vecfield_lab.models import TheoremCheckResult, Vec3


def _build_check(
    theorem: str,
    field_name: str,
    domain_name: str,
    lhs_label: str,
    lhs_value: float,
    rhs_label: str,
    rhs_value: float,
    tolerance: float,
    samples: int,
) -> TheoremCheckResult:
    abs_err = abs(lhs_value - rhs_value)
    rel_err = abs_err / max(1.0, abs(lhs_value), abs(rhs_value))
    return TheoremCheckResult(
        theorem, field_name, domain_name, lhs_label, lhs_value, rhs_label, rhs_value,
        abs_err, rel_err, tolerance, abs_err <= tolerance, samples,
    )


def check_greens_theorem(
    field_name: str, steps: int = 160, nu: int = 32, nv: int = 48, tolerance: float = 5e-2
) -> TheoremCheckResult:
    """Compare CCW circulation on unit_circle_xy with curl_z flux over unit_disk."""
    field = get_vector_field(field_name)
    lhs = line_integral(field, get_curve("unit_circle_xy"), steps=steps)
    rhs = surface_flux_integral(
        lambda x, y, z: finite_diff_curl(field.evaluate, Vec3(x, y, z)),
        f"curl({field.name})", get_surface("unit_disk"), nu=nu, nv=nv,
    )
    return _build_check(
        "Green's Theorem", field.name, "unit_disk / unit_circle_xy",
        "Circulation (dD)", lhs.value, "2D Curl Flux (D)", rhs.value, tolerance, lhs.samples + rhs.samples,
    )


def check_stokes_theorem(
    field_name: str, surface_name: str = "upper_hemisphere",
    steps: int = 160, nu: int = 32, nv: int = 48, tolerance: float = 5e-2,
) -> TheoremCheckResult:
    """Compare boundary circulation with curl surface flux on an open oriented patch."""
    field = get_vector_field(field_name)
    surface = get_surface(surface_name)
    if not surface.boundary_curve:
        raise ValueError(f"Surface {surface_name} has no registered boundary curve")
    curve = get_curve(surface.boundary_curve)
    lhs = line_integral(field, curve, steps=steps)
    rhs = surface_flux_integral(
        lambda x, y, z: finite_diff_curl(field.evaluate, Vec3(x, y, z)),
        f"curl({field.name})", surface, nu=nu, nv=nv,
    )
    return _build_check(
        "Stokes' Theorem", field.name, f"{surface.name} / {curve.name}",
        "Boundary Circulation", lhs.value, "Curl Surface Flux", rhs.value, tolerance, lhs.samples + rhs.samples,
    )


def check_gauss_divergence(
    field_name: str, volume_name: str = "unit_ball",
    nu: int = 16, nv: int = 20, nw: int = 24, tolerance: float = 8e-2,
) -> TheoremCheckResult:
    """Compare total outward boundary flux with volume integral of divergence."""
    field = get_vector_field(field_name)
    volume = get_volume(volume_name)
    flux_total, flux_samples = 0.0, 0
    for sname in volume.boundary_surfaces:
        res = surface_flux_integral(field.evaluate, field.name, get_surface(sname), nu=nv, nv=nw)
        flux_total += res.value
        flux_samples += res.samples
    vol_res = volume_integral(
        lambda x, y, z: finite_diff_divergence(field.evaluate, Vec3(x, y, z)),
        f"div({field.name})", volume, nu=nu, nv=nv, nw=nw,
    )
    return _build_check(
        "Gauss Divergence Theorem", field.name, volume.name,
        "Outward Boundary Flux", flux_total, "Volume Divergence", vol_res.value, tolerance, flux_samples + vol_res.samples,
    )


def run_field_theorem_suite(field_name: str) -> Dict[str, object]:
    """Run baseline Green, Stokes (two caps), and Gauss (ball + cube) checks for one field."""
    checks: List[TheoremCheckResult] = [
        check_greens_theorem(field_name),
        check_stokes_theorem(field_name, surface_name="upper_hemisphere"),
        check_stokes_theorem(field_name, surface_name="paraboloid_cap"),
        check_gauss_divergence(field_name, volume_name="unit_ball"),
        check_gauss_divergence(field_name, volume_name="unit_cube"),
    ]
    return {"field_name": field_name, "all_passed": all(c.passed for c in checks), "checks": [c.to_dict() for c in checks]}
