"""Offline unit tests for baseline integrators, streamlines, and integral theorems."""

from __future__ import annotations

import math
import unittest

from vecfield_lab.engine.integrators import (
    line_integral,
    sample_field_slice,
    scalar_line_integral,
    surface_flux_integral,
    trace_streamline,
    volume_integral,
)
from vecfield_lab.fields import VECTOR_FIELDS, get_scalar_field, get_vector_field
from vecfield_lab.geometry import get_curve, get_surface, get_volume
from vecfield_lab.models import Vec3
from vecfield_lab.validation.theorems import (
    check_gauss_divergence,
    check_greens_theorem,
    check_stokes_theorem,
    run_field_theorem_suite,
)


class TestIntegratorsAndTheorems(unittest.TestCase):
    def test_closed_form_line_and_potential_integrals(self) -> None:
        vortex = get_vector_field("swirl_vortex")
        circle = get_curve("unit_circle_xy")
        circ = line_integral(vortex, circle, steps=200)
        self.assertAlmostEqual(circ.value, 2.0 * math.pi, places=3)

        cons = get_vector_field("conservative_cubic")
        phi = get_scalar_field("cubic_potential")
        helix = get_curve("unit_helix")
        work = line_integral(cons, helix, steps=240)
        expected = phi.evaluate(1.0, 0.0, 1.0) - phi.evaluate(1.0, 0.0, 0.0)
        self.assertAlmostEqual(work.value, expected, places=3)

        scalar_res = scalar_line_integral(get_scalar_field("quadratic_bowl"), circle, steps=200)
        # Integral of 0.5*(cos^2 t + 2 sin^2 t) over [0, 2pi] = 0.5 * 3 * pi = 1.5*pi
        self.assertAlmostEqual(scalar_res.value, 1.5 * math.pi, places=3)

    def test_volume_and_sphere_flux_oracles(self) -> None:
        ball = get_volume("unit_ball")
        cube = get_volume("unit_cube")
        ball_vol = volume_integral(lambda x, y, z: 1.0, "unit", ball, nu=18, nv=22, nw=24)
        cube_vol = volume_integral(lambda x, y, z: 1.0, "unit", cube, nu=8, nv=8, nw=8)
        self.assertAlmostEqual(ball_vol.value, (4.0 / 3.0) * math.pi, places=2)
        self.assertAlmostEqual(cube_vol.value, 8.0, places=6)

        vortex = get_vector_field("swirl_vortex")
        sphere = get_surface("unit_sphere")
        flux = surface_flux_integral(vortex.evaluate, vortex.name, sphere, nu=36, nv=48)
        self.assertAlmostEqual(flux.value, (4.0 / 3.0) * math.pi, delta=1e-2)

    def test_green_stokes_and_gauss_across_catalog(self) -> None:
        for name in VECTOR_FIELDS:
            suite = run_field_theorem_suite(name)
            self.assertTrue(suite["all_passed"], f"Theorem suite failed for {name}: {suite}")

    def test_stokes_surface_independence_teaser(self) -> None:
        hemi = check_stokes_theorem("twisted_curl", surface_name="upper_hemisphere")
        para = check_stokes_theorem("twisted_curl", surface_name="paraboloid_cap")
        self.assertTrue(hemi.passed)
        self.assertTrue(para.passed)
        self.assertAlmostEqual(hemi.rhs_value, para.rhs_value, delta=3e-2)

    def test_streamline_and_slice_sampling(self) -> None:
        vortex = get_vector_field("swirl_vortex")
        pts = trace_streamline(vortex, Vec3(1.0, 0.0, 0.0), step_size=0.05, max_steps=30)
        self.assertGreater(len(pts), 10)
        for plane in ("xy", "xz", "yz"):
            sl = sample_field_slice(vortex, plane=plane, offset=0.2, grid_n=7)
            self.assertEqual(len(sl["samples"]), 49)
            self.assertEqual(len(sl["streamlines"]), 6)

    def test_direct_theorem_helpers(self) -> None:
        g = check_greens_theorem("planar_green_mix")
        self.assertTrue(g.passed)
        # Integral of (2x^2 + 4y^2) over unit disk = 3*pi/2
        self.assertAlmostEqual(g.lhs_value, 1.5 * math.pi, delta=2e-2)
        div_cube = check_gauss_divergence("radial_source", volume_name="unit_cube")
        self.assertTrue(div_cube.passed)


if __name__ == "__main__":
    unittest.main()
