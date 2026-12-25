"""Restartable offline Python stdlib HTTP server for vecfield-lab."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Dict, Tuple
from urllib.parse import parse_qs, urlparse

from vecfield_lab.engine.integrators import (
    line_integral,
    sample_field_slice,
    surface_flux_integral,
    volume_integral,
)
from vecfield_lab.fields import SCALAR_FIELDS, VECTOR_FIELDS, finite_diff_divergence, get_vector_field
from vecfield_lab.geometry import CURVES, SURFACES, VOLUMES, get_curve, get_surface, get_volume
from vecfield_lab.models import Vec3
from vecfield_lab.validation.theorems import run_field_theorem_suite

STATIC_DIR = Path(__file__).resolve().parent / "static"
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def _first(query: Dict[str, list], key: str, default: str) -> str:
    vals = query.get(key)
    return vals[0] if vals else default


def _json_response(status: HTTPStatus, payload: Dict[str, object]) -> Tuple[int, str, bytes]:
    body = json.dumps(payload, indent=2).encode("utf-8")
    return int(status), "application/json; charset=utf-8", body


def _static_response(rel_name: str) -> Tuple[int, str, bytes]:
    safe_path = (STATIC_DIR / rel_name).resolve()
    if STATIC_DIR.resolve() not in safe_path.parents or not safe_path.is_file():
        return _json_response(HTTPStatus.NOT_FOUND, {"error": f"Asset not found: {rel_name}"})
    mime = MIME_TYPES.get(safe_path.suffix.lower(), "application/octet-stream")
    return int(HTTPStatus.OK), mime, safe_path.read_bytes()


def _handle_integrate(query: Dict[str, list]) -> Dict[str, object]:
    kind = _first(query, "kind", "flux")
    field = get_vector_field(_first(query, "field", "swirl_vortex"))
    if kind == "line":
        return line_integral(field, get_curve(_first(query, "domain", "unit_circle_xy"))).to_dict()
    if kind == "flux":
        surf = get_surface(_first(query, "domain", "upper_hemisphere"))
        return surface_flux_integral(field.evaluate, field.name, surf).to_dict()
    if kind == "divergence_volume":
        vol = get_volume(_first(query, "domain", "unit_ball"))
        return volume_integral(
            lambda x, y, z: finite_diff_divergence(field.evaluate, Vec3(x, y, z)),
            f"div({field.name})", vol,
        ).to_dict()
    raise ValueError(f"Unsupported integral kind: {kind}")


def dispatch_request(raw_path: str) -> Tuple[int, str, bytes]:
    """Pure router returning (status_code, content_type, body_bytes)."""
    parsed = urlparse(raw_path)
    route, query = parsed.path, parse_qs(parsed.query)
    try:
        if route in ("/", "/index.html"):
            return _static_response("index.html")
        if route.startswith("/static/"):
            return _static_response(route[len("/static/"):])
        if route == "/api/health":
            return _json_response(HTTPStatus.OK, {"status": "ok", "service": "vecfield-lab"})
        if route == "/api/catalog":
            return _json_response(HTTPStatus.OK, {
                "vector_fields": [s.summary() for s in VECTOR_FIELDS.values()],
                "scalar_fields": [s.summary() for s in SCALAR_FIELDS.values()],
                "curves": [s.summary() for s in CURVES.values()],
                "surfaces": [s.summary() for k, s in SURFACES.items() if not k.startswith("cube_")],
                "volumes": [s.summary() for s in VOLUMES.values()],
            })
        if route == "/api/slice":
            field = get_vector_field(_first(query, "field", "swirl_vortex"))
            return _json_response(HTTPStatus.OK, sample_field_slice(
                field, _first(query, "plane", "xy"), float(_first(query, "offset", "0.0")), int(_first(query, "grid", "11"))
            ))
        if route == "/api/theorems":
            return _json_response(HTTPStatus.OK, run_field_theorem_suite(_first(query, "field", "swirl_vortex")))
        if route == "/api/integrate":
            return _json_response(HTTPStatus.OK, _handle_integrate(query))
        return _json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})
    except (KeyError, ValueError) as exc:
        return _json_response(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


class VecFieldHandler(BaseHTTPRequestHandler):
    """Serve offline workbench static files and vector-calculus JSON endpoints."""

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        status, content_type, body = dispatch_request(self.path)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def create_server(host: str = "127.0.0.1", port: int = 8001) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), VecFieldHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline vecfield-lab Chrome workbench.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    server = create_server(host=args.host, port=args.port)
    addr = server.server_address[:2]
    print(f"vecfield-lab workbench listening at http://{addr[0]}:{addr[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
