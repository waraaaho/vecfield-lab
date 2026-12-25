"""Offline router and local server binding tests for the vecfield-lab workbench."""

from __future__ import annotations

import json
import unittest

from vecfield_lab.web.server import create_server, dispatch_request


class TestWorkbenchServer(unittest.TestCase):
    def _get_json(self, path: str) -> dict:
        status, ctype, body = dispatch_request(path)
        self.assertEqual(status, 200, body.decode("utf-8", errors="ignore"))
        self.assertIn("application/json", ctype)
        return json.loads(body.decode("utf-8"))

    def _get_text(self, path: str) -> str:
        status, _, body = dispatch_request(path)
        self.assertEqual(status, 200)
        return body.decode("utf-8")

    def test_static_assets_are_offline_and_served(self) -> None:
        html = self._get_text("/")
        css = self._get_text("/static/styles.css")
        js = self._get_text("/static/app.js")
        self.assertIn("<canvas", html)
        self.assertIn("vecfield-lab", html)
        for asset in (html, css, js):
            self.assertNotIn("://", asset)

    def test_static_path_traversal_rejected(self) -> None:
        status, _, _ = dispatch_request("/static/../server.py")
        self.assertEqual(status, 404)

    def test_health_and_catalog_endpoints(self) -> None:
        health = self._get_json("/api/health")
        self.assertEqual(health["status"], "ok")
        catalog = self._get_json("/api/catalog")
        self.assertGreaterEqual(len(catalog["vector_fields"]), 5)
        self.assertGreaterEqual(len(catalog["volumes"]), 2)

    def test_slice_theorems_and_integrate_endpoints(self) -> None:
        sl = self._get_json("/api/slice?field=swirl_vortex&plane=xy&offset=0.0&grid=7")
        self.assertEqual(len(sl["samples"]), 49)
        thm = self._get_json("/api/theorems?field=swirl_vortex")
        self.assertTrue(thm["all_passed"])
        self.assertEqual(len(thm["checks"]), 5)

        flux = self._get_json("/api/integrate?kind=flux&field=swirl_vortex&domain=upper_hemisphere")
        self.assertEqual(flux["kind"], "surface_flux")
        line = self._get_json("/api/integrate?kind=line&field=swirl_vortex&domain=unit_circle_xy")
        self.assertEqual(line["kind"], "line_integral")
        vol = self._get_json("/api/integrate?kind=divergence_volume&field=swirl_vortex&domain=unit_ball")
        self.assertEqual(vol["kind"], "volume_integral")

    def test_invalid_inputs_return_error_status(self) -> None:
        bad_status, _, _ = dispatch_request("/api/slice?field=missing_field")
        self.assertEqual(bad_status, 400)
        nf_status, _, _ = dispatch_request("/api/does_not_exist")
        self.assertEqual(nf_status, 404)

    def test_server_binds_ephemeral_loopback_port(self) -> None:
        server = create_server(host="127.0.0.1", port=0)
        try:
            host, port = server.server_address[:2]
            self.assertEqual(host, "127.0.0.1")
            self.assertGreater(port, 0)
        finally:
            server.server_close()


if __name__ == "__main__":
    unittest.main()
