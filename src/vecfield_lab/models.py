"""Core immutable vector types and domain specifications."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Callable, Dict, Tuple


@dataclass(frozen=True)
class Vec3:
    """Three-dimensional Cartesian vector with basic algebraic operations."""

    x: float
    y: float
    z: float

    def __add__(self, other: Vec3) -> Vec3:
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __neg__(self) -> Vec3:
        return Vec3(-self.x, -self.y, -self.z)

    def scale(self, factor: float) -> Vec3:
        return Vec3(self.x * factor, self.y * factor, self.z * factor)

    def dot(self, other: Vec3) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3) -> Vec3:
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def norm_sq(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def norm(self) -> float:
        return math.sqrt(self.norm_sq())

    def normalized(self, eps: float = 1e-12) -> Vec3:
        mag = self.norm()
        return Vec3(0.0, 0.0, 0.0) if mag < eps else self.scale(1.0 / mag)


@dataclass(frozen=True)
class ScalarFieldSpec:
    name: str
    label: str
    formula: str
    description: str
    evaluate: Callable[[float, float, float], float]

    def summary(self) -> Dict[str, str]:
        return {"name": self.name, "label": self.label, "formula": self.formula, "description": self.description}


@dataclass(frozen=True)
class VectorFieldSpec:
    name: str
    label: str
    formula: str
    description: str
    evaluate: Callable[[float, float, float], Vec3]
    conservative: bool = False
    solenoidal: bool = False

    def summary(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "formula": self.formula,
            "description": self.description,
            "conservative": self.conservative,
            "solenoidal": self.solenoidal,
        }


@dataclass(frozen=True)
class CurveSpec:
    name: str
    label: str
    description: str
    t_min: float
    t_max: float
    closed: bool
    position: Callable[[float], Vec3]

    def summary(self) -> Dict[str, object]:
        return {"name": self.name, "label": self.label, "description": self.description, "closed": self.closed}


@dataclass(frozen=True)
class SurfaceSpec:
    name: str
    label: str
    description: str
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    closed: bool
    boundary_curve: str
    position: Callable[[float, float], Vec3]

    def summary(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "closed": self.closed,
            "boundary_curve": self.boundary_curve,
        }


@dataclass(frozen=True)
class VolumeSpec:
    name: str
    label: str
    description: str
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    w_min: float
    w_max: float
    boundary_surfaces: Tuple[str, ...]
    chart: Callable[[float, float, float], Vec3]

    def summary(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "boundary_surfaces": list(self.boundary_surfaces),
        }


@dataclass(frozen=True)
class IntegralResult:
    kind: str
    field_name: str
    domain_name: str
    value: float
    samples: int
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TheoremCheckResult:
    theorem: str
    field_name: str
    domain_name: str
    lhs_label: str
    lhs_value: float
    rhs_label: str
    rhs_value: float
    abs_error: float
    rel_error: float
    tolerance: float
    passed: bool
    samples: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
