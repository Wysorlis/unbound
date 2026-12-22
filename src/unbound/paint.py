from collections.abc import Sequence
from dataclasses import dataclass

import cairo

from .vec2 import PointLike

Color = str | tuple[float, float, float] | tuple[float, float, float, float]
GradientStop = tuple[float, Color]

_NAMED_COLORS = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#ff0000",
    "green": "#008000",
    "blue": "#0000ff",
    "yellow": "#ffff00",
    "cyan": "#00ffff",
    "magenta": "#ff00ff",
    "gray": "#808080",
    "grey": "#808080",
    "orange": "#ffa500",
    "purple": "#800080",
    "transparent": "#00000000",
}


@dataclass(frozen=True, slots=True)
class LinearGradient:
    """A gradient between two points, with stops in the range [0, 1]."""

    start: PointLike
    end: PointLike
    stops: Sequence[GradientStop]


@dataclass(frozen=True, slots=True)
class RadialGradient:
    """A gradient interpolated between two circles."""

    start: PointLike
    start_radius: float
    end: PointLike
    end_radius: float
    stops: Sequence[GradientStop]


Paint = Color | LinearGradient | RadialGradient


def _rgba(color: Color) -> tuple[float, float, float, float]:
    if isinstance(color, str):
        value = color.strip().lower()
        value = _NAMED_COLORS.get(value, value)
        if not value.startswith("#") or len(value) not in (4, 5, 7, 9):
            raise ValueError(f"Unknown color: {color!r}")
        digits = value[1:]
        if len(digits) in (3, 4):
            digits = "".join(digit * 2 for digit in digits)
        if any(digit not in "0123456789abcdef" for digit in digits):
            raise ValueError(f"Invalid hex color: {color!r}")
        components = tuple(
            int(digits[i : i + 2], 16) / 255 for i in range(0, len(digits), 2)
        )
    else:
        components = color
    if len(components) == 3:
        red, green, blue = components
        alpha = 1.0
    elif len(components) == 4:
        red, green, blue, alpha = components
    else:
        raise ValueError("A color must have three or four components")
    if not all(0 <= channel <= 1 for channel in (red, green, blue, alpha)):
        raise ValueError("Color components must be in the range [0, 1]")
    return red, green, blue, alpha


def _pattern(paint: Paint) -> cairo.Pattern:
    if isinstance(paint, LinearGradient):
        pattern = cairo.LinearGradient(*paint.start, *paint.end)
    elif isinstance(paint, RadialGradient):
        if not (
            0 <= paint.start_radius < float("inf")
            and 0 <= paint.end_radius < float("inf")
        ):
            raise ValueError("Gradient radii must be finite and non-negative")
        pattern = cairo.RadialGradient(
            *paint.start, paint.start_radius, *paint.end, paint.end_radius
        )
    else:
        return cairo.SolidPattern(*_rgba(paint))

    if not paint.stops:
        raise ValueError("A gradient needs at least one color stop")
    for offset, color in paint.stops:
        if not 0 <= offset <= 1:
            raise ValueError("Gradient offsets must be in the range [0, 1]")
        pattern.add_color_stop_rgba(offset, *_rgba(color))
    pattern.set_extend(cairo.Extend.PAD)
    return pattern
