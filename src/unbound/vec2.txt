from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin


@dataclass(frozen=True, slots=True)
class Vec2:
    """An immutable two-dimensional position or displacement."""

    x: float
    y: float

    def __iter__(self) -> Iterator[float]:
        yield self.x
        yield self.y

    def __add__(self, other: Vec2) -> Vec2:
        if not isinstance(other, Vec2):
            return NotImplemented
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        if not isinstance(other, Vec2):
            return NotImplemented
        return Vec2(self.x - other.x, self.y - other.y)

    def __neg__(self) -> Vec2:
        return Vec2(-self.x, -self.y)

    def __mul__(self, scalar: float) -> Vec2:
        if not isinstance(scalar, (int, float)):
            return NotImplemented
        return Vec2(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> Vec2:
        return Vec2(self.x / scalar, self.y / scalar)

    @property
    def length(self) -> float:
        return hypot(self.x, self.y)

    @property
    def length_squared(self) -> float:
        return self.dot(self)

    @property
    def angle(self) -> float:
        """Return the heading in degrees from the positive x-axis."""
        if self == Vec2(0, 0):
            raise ValueError("A zero vector has no direction")
        return degrees(atan2(self.y, self.x))

    def angle_to(self, other: Vec2) -> float:
        """Return the signed angle to another vector in degrees."""
        return (other.angle - self.angle + 180) % 360 - 180

    def distance_to(self, other: Vec2) -> float:
        return (other - self).length

    def distance_squared_to(self, other: Vec2) -> float:
        return (other - self).length_squared

    def normalized(self) -> Vec2:
        scale = max(abs(self.x), abs(self.y))
        if scale == 0:
            raise ValueError("A zero vector cannot be normalized")
        scaled = self / scale
        return scaled / scaled.length

    def dot(self, other: Vec2) -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: Vec2) -> float:
        """Return the signed scalar cross product in two dimensions."""
        return self.x * other.y - self.y * other.x

    def lerp(self, other: Vec2, t: float) -> Vec2:
        """Interpolate to another vector at t, with extrapolation outside [0, 1]."""
        return (1 - t) * self + t * other

    def rotated(self, angle: float) -> Vec2:
        """Rotate around the origin by an angle in degrees."""
        theta = radians(angle)
        cosine, sine = cos(theta), sin(theta)
        return Vec2(self.x * cosine - self.y * sine, self.x * sine + self.y * cosine)


PointLike = Vec2 | tuple[float, float]
