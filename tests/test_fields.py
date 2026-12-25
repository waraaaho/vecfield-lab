"""Offline unit tests for Vec3 arithmetic, synthetic fields, and finite-difference operators."""

from __future__ import annotations

import math
import unittest

from vecfield_lab.fields import (
    SCALAR_FIELDS,
    VECTOR_FIELDS,
    finite_diff_curl,
    finite_diff_divergence,
    finite_diff_gradient,
    get_scalar_field,
    get_vector_field,
)
from vecfield_lab.models import Vec3


class TestFieldsAndOperators(unittest.TestCase):
    def test_vec3_algebra(self) -> None:
        a = Vec3(1.0, 2.0, 3.0)
        b = Vec3(4.0, -5.0, 6.0)
        c = a.cross(b)
        self.assertAlmostEqual(a.dot(c), 0.0, places=12)
        self.assertAlmostEqual(b.dot(c), 0.0, places=12)
        self.assertAlmostEqual(a.normalized().norm(), 1.0, places=12)
        self.assertEqual(Vec3(0.0, 0.0, 0.0).normalized(), Vec3(0.0, 0.0, 0.0))

    def test_gradient_matches_conservative_cubic(self) -> None:
        phi = get_scalar_field("cubic_potential")
        vec_field = get_vector_field("conservative_cubic")
        for pt in [Vec3(0.5, -1.2, 0.8), Vec3(-0.7, 0.4, 1.5)]:
            grad = finite_diff_gradient(phi.evaluate, pt)
            exact = vec_field.evaluate(pt.x, pt.y, pt.z)
            self.assertAlmostEqual(grad.x, exact.x, places=6)
            self.assertAlmostEqual(grad.y, exact.y, places=6)
            self.assertAlmostEqual(grad.z, exact.z, places=6)

    def test_swirl_vortex_divergence_and_curl(self) -> None:
        field = get_vector_field("swirl_vortex")
        pt = Vec3(0.6, -0.3, 1.1)
        div_val = finite_diff_divergence(field.evaluate, pt)
        curl_val = finite_diff_curl(field.evaluate, pt)
        self.assertAlmostEqual(div_val, 1.0, places=6)
        self.assertAlmostEqual(curl_val.x, 0.0, places=6)
        self.assertAlmostEqual(curl_val.y, 0.0, places=6)
        self.assertAlmostEqual(curl_val.z, 2.0, places=6)

    def test_twisted_curl_is_solenoidal(self) -> None:
        field = get_vector_field("twisted_curl")
        pt = Vec3(0.4, -0.9, 0.7)
        div_val = finite_diff_divergence(field.evaluate, pt)
        curl_val = finite_diff_curl(field.evaluate, pt)
        self.assertAlmostEqual(div_val, 0.0, places=6)
        self.assertAlmostEqual(curl_val.x, 2.0 * pt.y - pt.x, places=6)
        self.assertAlmostEqual(curl_val.y, -2.0 * pt.x - pt.y, places=6)
        self.assertAlmostEqual(curl_val.z, 2.0 * pt.z, places=6)

    def test_radial_source_divergence_and_zero_curl(self) -> None:
        field = get_vector_field("radial_source")
        pt = Vec3(0.5, -0.4, 0.8)
        r_sq = pt.norm_sq()
        div_val = finite_diff_divergence(field.evaluate, pt)
        curl_val = finite_diff_curl(field.evaluate, pt)
        self.assertAlmostEqual(div_val, 3.0 + 1.25 * r_sq, places=5)
        self.assertAlmostEqual(curl_val.norm(), 0.0, places=6)

    def test_unknown_field_raises(self) -> None:
        with self.assertRaises(KeyError):
            get_vector_field("nonexistent")
        with self.assertRaises(KeyError):
            get_scalar_field("nonexistent")
        self.assertGreaterEqual(len(VECTOR_FIELDS), 5)
        self.assertGreaterEqual(len(SCALAR_FIELDS), 3)


if __name__ == "__main__":
    unittest.main()
