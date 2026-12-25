# vecfield-lab

Offline 3D vector-calculus, curvilinear manifold, and integral-theorem simulation workbench.

`vecfield-lab` provides a strictly classical numerical mathematics engine for exploring 3D scalar and vector fields, parametric curves and surfaces, multi-face 3D regions, flow-line geometry, and exact verification of the Fundamental Theorem of Line Integrals, Green's Theorem, Stokes' Theorem, and Gauss's Divergence Theorem. All fields and manifolds are 100% synthetic analytical definitions, and the local browser workbench runs fully offline with zero external network or CDN dependencies.

## Architecture

| Path | Responsibility |
|---|---|
| `src/vecfield_lab/models.py` | Immutable 3D vector arithmetic (`Vec3`) and typed specs for fields, curves, surfaces, volumes, integral outputs, and theorem verification results. |
| `src/vecfield_lab/fields.py` | Synthetic analytical 3D scalar and vector field catalog plus baseline central finite-difference gradient, divergence, and curl operators. |
| `src/vecfield_lab/geometry.py` | Parametric curves (`unit_circle_xy`, `unit_helix`, `tilted_ellipse`), oriented surfaces (`unit_disk`, `upper_hemisphere`, `paraboloid_cap`, `unit_sphere`, `unit_cube` faces), and composite 3D regions (`unit_ball`, `unit_cube`). |
| `src/vecfield_lab/engine/integrators.py` | Baseline uniform midpoint line, surface-flux, and curvilinear volume integrators, fixed-step Euler flow-line tracer, and 2D slice sampler. |
| `src/vecfield_lab/validation/theorems.py` | Discrepancy checks comparing boundary and interior integrals for Green's, Stokes', and Gauss's Divergence theorems. |
| `src/vecfield_lab/web/server.py` | Restartable local Python standard-library HTTP server on `http://127.0.0.1:8001` exposing JSON endpoints and static assets. |
| `src/vecfield_lab/web/static/` | Zero-CDN HTML5/CSS/Canvas 2D browser workbench rendering 2D field slices, flow lines, divergence shading, and live theorem verification tables. |
| `tests/` | Offline unit and local loopback HTTP integration tests. |
| `run_tests.sh` | Unified offline verification script compiling all modules and running the full test suite. |

## Quickstart

Requires Python 3.9+ (standard library only for the baseline engine).

### 1. Run Offline Tests

```bash
./run_tests.sh
```

### 2. Launch or Restart the Local Browser Workbench

Start the local server (restart cleanly with the same command after pausing):

```bash
PYTHONPATH=src python3 -m vecfield_lab.web.server --port 8001
```

Then open `http://localhost:8001` in Chrome to inspect interactive 2D slices (`XY`, `XZ`, `YZ`), flow lines, divergence shading, and live Green / Stokes / Gauss theorem residuals.

## Engineering Roadmap

1. Safe mathematical expression AST, exact forward-mode partial/directional differentiation ($\nabla f$, $\nabla \cdot \mathbf{F}$, $\nabla \times \mathbf{F}$, $3\times 3$ Jacobians and Hessians), and a crash-safe SQLite WAL run ledger (`sqlite3` standard library).
2. Space-curve differential geometry (arc-length parameterization, Frenet-Serret frames, curvature, torsion) and multi-patch surface topology (automated right-hand-rule boundary extraction, shell stitching, and non-orientable surface detection).
3. Orthogonal and general curvilinear coordinate charts (Cylindrical, Spherical, Parabolic, Toroidal, custom diffeomorphic warps), scale factors, curvilinear differential operators, and composite 3D regions between intersecting surfaces.
4. Multi-patch line, surface-flux, and curvilinear triple integral engine (work, signed flux, centroids, moments) with 3D-projected field, flow-line, and per-patch flux visualizations.
5. Path-integral conservative potential reconstruction, topological winding-number obstruction checks on punctured domains, and 2D/3D geometric Lagrange-multiplier tangency with bordered-Hessian critical-point classification.
6. Dense integral-theorem oracle matrix (Fundamental Theorem of Line Integrals, simply- and multiply-connected Green's Theorem, surface-independent Stokes' Theorem, multi-face Gauss Divergence Theorem, and inverse-square Gauss flux law).
7. Geometric edge-case hardening (coordinate poles, orientation traps, pinched manifolds), diffeomorphism-invariance fuzzing, `kill -9` checkpoint recovery, and 4-core deterministic parallel sweep execution.
8. Unified multi-tab offline Chrome studio (`localhost:8001`), side-by-side manifold/chart comparison, exportable HTML/PDF verification audit reports (`qpdf --check`), and bundled-Chrome Playwright E2E tests (configured via `CHROME_PATH`).

## License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for the full license text.
