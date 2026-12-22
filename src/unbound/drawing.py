from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from functools import partial
from math import ceil, inf, isfinite, radians, tau
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import cairo

from .paint import Paint, _pattern
from .vec2 import PointLike, Vec2


@contextmanager
def _png_surface(
    path: Path, width: float, height: float, *, scale: float = 1
) -> Iterator[cairo.Surface]:
    with cairo.ImageSurface(
        cairo.Format.ARGB32, ceil(width * scale), ceil(height * scale)
    ) as surface:
        surface.set_device_scale(scale, scale)
        yield surface
        surface.write_to_png(path)


# Each factory yields a Cairo surface and writes the file before it closes.
EXPORT_SURFACES: dict[
    str, Callable[[Path, float, float], AbstractContextManager[cairo.Surface]]
] = {
    ".pdf": cairo.PDFSurface,
    ".png": _png_surface,
    ".svg": cairo.SVGSurface,
}

_LINE_CAPS = {
    "butt": cairo.LineCap.BUTT,
    "round": cairo.LineCap.ROUND,
    "square": cairo.LineCap.SQUARE,
}
_LINE_JOINS = {
    "miter": cairo.LineJoin.MITER,
    "round": cairo.LineJoin.ROUND,
    "bevel": cairo.LineJoin.BEVEL,
}


_LINE_CAP_NAMES = {cap: name for name, cap in _LINE_CAPS.items()}
_LINE_JOIN_NAMES = {join: name for name, join in _LINE_JOINS.items()}


def _path_source(paint: Paint | bool, current: cairo.Pattern) -> cairo.Pattern | None:
    if paint is False:
        return None
    if paint is True:
        return current
    return _pattern(paint)


_LayerPosition = float | Literal["front", "back"]
_LAYER_DEPTHS = {"back": -inf, "front": inf}


@dataclass(frozen=True, slots=True)
class _CanvasLine:
    position: float
    horizontal: bool
    source: cairo.Pattern
    line_width: float
    line_cap: cairo.LineCap
    dash: tuple[tuple[float, ...], float]


@dataclass(slots=True)
class _Layer:
    elements: list[cairo.RecordingSurface | _CanvasLine] = field(default_factory=list)
    context: cairo.Context | None = None


class Drawing:
    def __init__(self) -> None:
        self._context = cairo.Context(
            cairo.RecordingSurface(cairo.Content.COLOR_ALPHA, None)
        )
        self._color: Paint = "#000000"
        self._layers: defaultdict[float, _Layer] = defaultdict(_Layer)
        self._active_depth: float | None = None

    @property
    def color(self) -> Paint:
        return self._color

    @color.setter
    def color(self, value: Paint) -> None:
        self._context.set_source(_pattern(value))
        self._color = value

    @property
    def line_width(self) -> float:
        return self._context.get_line_width()

    @line_width.setter
    def line_width(self, value: float) -> None:
        if not isfinite(value) or value < 0:
            raise ValueError("Line width must be finite and non-negative")
        self._context.set_line_width(value)

    @property
    def line_cap(self) -> str:
        return _LINE_CAP_NAMES[self._context.get_line_cap()]

    @line_cap.setter
    def line_cap(self, value: str) -> None:
        cap = _LINE_CAPS.get(value)
        if cap is None:
            raise ValueError(f"Unknown line cap: {value!r}")
        self._context.set_line_cap(cap)

    @property
    def line_join(self) -> str:
        return _LINE_JOIN_NAMES[self._context.get_line_join()]

    @line_join.setter
    def line_join(self, value: str) -> None:
        join = _LINE_JOINS.get(value)
        if join is None:
            raise ValueError(f"Unknown line join: {value!r}")
        self._context.set_line_join(join)

    @contextmanager
    def style(
        self,
        *,
        color: Paint | None = None,
        line_width: float | None = None,
        line_cap: str | None = None,
        line_join: str | None = None,
        dash: Sequence[float] | None = None,
        layer: _LayerPosition | None = None,
    ) -> Iterator[Drawing]:
        """Apply style and layer overrides for the duration of a with block."""
        previous_color = self._color
        previous_depth = self._active_depth
        self._context.save()
        try:
            if layer is not None:
                self._active_depth = self._resolve_depth(layer)
            if color is not None:
                self.color = color
            if line_width is not None:
                self.line_width = line_width
            if line_cap is not None:
                self.line_cap = line_cap
            if line_join is not None:
                self.line_join = line_join
            if dash is not None:
                lengths = tuple(dash)
                if lengths and (
                    any(length < 0 for length in lengths)
                    or not 0 < sum(lengths) < float("inf")
                ):
                    raise ValueError(
                        "Dash lengths must be non-negative with a finite, positive total"
                    )
                self._context.set_dash(lengths)
            yield self
        finally:
            self._context.restore()
            self._color = previous_color
            self._active_depth = previous_depth

    def _resolve_depth(
        self, layer: _LayerPosition | None, *, default: float = 0
    ) -> float:
        if layer is None:
            return default if self._active_depth is None else self._active_depth
        if isinstance(layer, str):
            if layer not in _LAYER_DEPTHS:
                raise ValueError("Layer must be a finite number, 'front', or 'back'")
            return _LAYER_DEPTHS[layer]
        if not isfinite(layer):
            raise ValueError("Numeric layers must be finite")
        return layer

    def _drawing_context(self, layer: _LayerPosition | None) -> cairo.Context:
        target = self._layers[self._resolve_depth(layer)]
        context = target.context
        if context is None:
            surface = cairo.RecordingSurface(cairo.Content.COLOR_ALPHA, None)
            context = cairo.Context(surface)
            target.elements.append(surface)
            target.context = context

        style = self._context
        context.set_source(style.get_source())
        context.set_line_width(style.get_line_width())
        context.set_line_cap(style.get_line_cap())
        context.set_line_join(style.get_line_join())
        context.set_dash(*style.get_dash())
        return context

    def line(
        self, start: PointLike, end: PointLike, *, layer: _LayerPosition | None = None
    ) -> None:
        """Draw a line segment between two (x, y) points."""
        context = self._drawing_context(layer)
        context.new_path()
        context.move_to(*start)
        context.line_to(*end)
        context.stroke()

    def hline(self, y: float, *, layer: _LayerPosition | None = None) -> None:
        """Draw across the final export in the chosen layer."""
        self._add_canvas_line(y, horizontal=True, layer=layer)

    def vline(self, x: float, *, layer: _LayerPosition | None = None) -> None:
        """Draw down the final export in the chosen layer."""
        self._add_canvas_line(x, horizontal=False, layer=layer)

    def _add_canvas_line(
        self, position: float, *, horizontal: bool, layer: _LayerPosition | None
    ) -> None:
        if not isfinite(position):
            raise ValueError("The canvas line position must be finite")

        target = self._layers[self._resolve_depth(layer, default=inf)]
        context = self._context
        target.elements.append(
            _CanvasLine(
                position=position,
                horizontal=horizontal,
                source=context.get_source(),
                line_width=context.get_line_width(),
                line_cap=context.get_line_cap(),
                dash=context.get_dash(),
            )
        )
        # Later strokes on this layer go into a new recording so the line stays in order.
        target.context = None

    def arrow(
        self,
        start: PointLike,
        end: PointLike,
        *,
        head_length: float = 12,
        head_width: float = 8,
        layer: _LayerPosition | None = None,
    ) -> None:
        """Draw a line with a filled arrowhead at its end."""
        if not (
            isfinite(head_length)
            and isfinite(head_width)
            and min(head_length, head_width) > 0
        ):
            raise ValueError("Arrowhead dimensions must be finite and positive")

        origin, tip = Vec2(*start), Vec2(*end)
        displacement = tip - origin
        length = displacement.length
        if not isfinite(length) or length == 0:
            raise ValueError("The arrow must have a finite, nonzero length")

        direction = displacement.normalized()
        fitted_length = min(head_length, length)
        base = tip - direction * fitted_length
        half_width = head_width * (fitted_length / head_length) / 2
        offset = Vec2(-direction.y, direction.x) * half_width

        with self.style(layer=layer):
            if length > fitted_length:
                self.line(origin, base)
            self.polygon(tip, base + offset, base - offset, fill=True, stroke=False)

    def polyline(self, *points: PointLike, layer: _LayerPosition | None = None) -> None:
        """Join two or more points with an open stroke."""
        if len(points) < 2:
            raise ValueError("A polyline needs at least two points")
        context = self._drawing_context(layer)
        self._trace_points(context, points)
        context.stroke()

    def polygon(
        self,
        *points: PointLike,
        fill: Paint | bool = False,
        stroke: Paint | bool = True,
        layer: _LayerPosition | None = None,
    ) -> None:
        """Close a shape through three or more points."""
        if len(points) < 3:
            raise ValueError("A polygon needs at least three points")
        context = self._drawing_context(layer)
        self._trace_points(context, points)
        context.close_path()
        self._paint_path(context, fill, stroke)

    def arc(
        self,
        center: PointLike,
        radius: float,
        start: float,
        end: float,
        *,
        layer: _LayerPosition | None = None,
    ) -> None:
        """Draw an arc in degrees, clockwise when end is greater than start."""
        if not isfinite(radius) or radius <= 0:
            raise ValueError("Arc radius must be finite and positive")
        if not isfinite(start) or not isfinite(end):
            raise ValueError("Arc angles must be finite")
        context = self._drawing_context(layer)
        context.new_path()
        trace = context.arc if end >= start else context.arc_negative
        trace(*center, radius, radians(start), radians(end))
        context.stroke()

    def circle(
        self,
        center: PointLike,
        radius: float,
        *,
        fill: Paint | bool = False,
        stroke: Paint | bool = True,
        layer: _LayerPosition | None = None,
    ) -> None:
        """Draw a circle with an optional fill and outline."""
        if not isfinite(radius) or radius <= 0:
            raise ValueError("Circle radius must be finite and positive")
        context = self._drawing_context(layer)
        context.new_path()
        context.arc(*center, radius, 0, tau)
        context.close_path()
        self._paint_path(context, fill, stroke)

    def ellipse(
        self,
        center: PointLike,
        rx: float,
        ry: float,
        *,
        fill: Paint | bool = False,
        stroke: Paint | bool = True,
        layer: _LayerPosition | None = None,
    ) -> None:
        """Draw an ellipse with horizontal and vertical radii."""
        if not (isfinite(rx) and isfinite(ry)) or min(rx, ry) <= 0:
            raise ValueError("Ellipse radii must be finite and positive")
        context = self._drawing_context(layer)
        context.new_path()
        context.save()
        try:
            context.translate(*center)
            context.scale(rx, ry)
            context.arc(0, 0, 1, 0, tau)
        finally:
            context.restore()
        context.close_path()
        self._paint_path(context, fill, stroke)

    def rectangle(
        self,
        origin: PointLike,
        width: float,
        height: float,
        *,
        fill: Paint | bool = False,
        stroke: Paint | bool = True,
        layer: _LayerPosition | None = None,
    ) -> None:
        """Draw a rectangle with an optional fill and outline."""
        context = self._drawing_context(layer)
        context.new_path()
        context.rectangle(*origin, width, height)
        self._paint_path(context, fill, stroke)

    def bezier(
        self,
        start: PointLike,
        control1: PointLike,
        control2: PointLike,
        end: PointLike,
        *,
        layer: _LayerPosition | None = None,
    ) -> None:
        """Draw a cubic Bézier curve with two control points."""
        context = self._drawing_context(layer)
        context.new_path()
        context.move_to(*start)
        context.curve_to(*control1, *control2, *end)
        context.stroke()

    def text(
        self,
        position: PointLike,
        text: str,
        size: float = 12,
        *,
        font: str = "sans-serif",
        layer: _LayerPosition | None = None,
    ) -> None:
        """Draw text at a baseline position, with inline math delimited by dollar signs."""
        if not isfinite(size) or size <= 0:
            raise ValueError("Font size must be finite and positive")
        context = self._drawing_context(layer)
        context.new_path()
        context.save()
        try:
            dollars = text.count("$") - text.count(r"\$")
            if dollars > 0 and dollars % 2 == 0:
                from ._mathtext import trace_math_text

                trace_math_text(context, position, text, size, font)
                context.fill()
            else:
                context.select_font_face(font)
                context.set_font_size(size)
                context.move_to(*position)
                context.show_text(text.replace(r"\$", "$"))
        finally:
            context.restore()
            context.new_path()

    def _trace_points(
        self, context: cairo.Context, points: Sequence[PointLike]
    ) -> None:
        context.new_path()
        start, *rest = points
        context.move_to(*start)
        for point in rest:
            context.line_to(*point)

    def _paint_path(
        self, context: cairo.Context, fill: Paint | bool, stroke: Paint | bool
    ) -> None:
        context.save()
        try:
            current = context.get_source()
            fill_source = _path_source(fill, current)
            stroke_source = _path_source(stroke, current)
            if fill_source is not None:
                context.set_source(fill_source)
                context.fill_preserve()
            if stroke_source is not None:
                context.set_source(stroke_source)
                context.stroke()
        finally:
            context.restore()
            context.new_path()

    def _render_layers(
        self,
        context: cairo.Context,
        elements: Sequence[cairo.RecordingSurface | _CanvasLine],
        left: float,
        top: float,
        width: float,
        height: float,
    ) -> None:
        right, bottom = left + width, top + height
        context.rectangle(0, 0, width, height)
        context.clip()
        context.translate(-left, -top)
        for element in elements:
            if isinstance(element, cairo.RecordingSurface):
                context.set_source_surface(element, 0, 0)
                context.paint()
                continue

            lower, upper = (top, bottom) if element.horizontal else (left, right)
            half_width = element.line_width / 2
            if (
                element.position + half_width < lower
                or element.position - half_width > upper
            ):
                continue

            context.set_source(element.source)
            context.set_line_width(element.line_width)
            context.set_line_cap(element.line_cap)
            context.set_dash(*element.dash)
            if element.horizontal:
                context.move_to(left, element.position)
                context.line_to(right, element.position)
            else:
                context.move_to(element.position, top)
                context.line_to(element.position, bottom)
            context.stroke()

    def export(
        self,
        filename: str | Path,
        formats: Sequence[str] | None = None,
        *,
        margin: float = 10,
        png_scale: float = 2,
    ) -> None:
        """Export by filename extension or append each format to a shared name."""
        path = Path(filename)
        destinations = [path]
        if formats is not None:
            if isinstance(formats, (str, bytes)):
                raise TypeError("Pass formats as a sequence such as ['svg', 'png']")
            if not formats:
                raise ValueError("Specify at least one export format")
            extensions = dict.fromkeys(
                f".{fmt.lower().removeprefix('.')}" for fmt in formats
            )
            destinations = [
                path.with_name(path.name + extension) for extension in extensions
            ]

        if not isfinite(margin) or margin < 0:
            raise ValueError("Export margin must be finite and non-negative")
        if not isfinite(png_scale) or png_scale <= 0:
            raise ValueError("PNG scale must be finite and positive")

        exports = []
        for destination in destinations:
            suffix = destination.suffix.lower()
            create_surface = EXPORT_SURFACES.get(suffix)
            if create_surface is None:
                raise ValueError(f"Unsupported export extension: {suffix!r}")
            if destination.is_dir():
                raise IsADirectoryError(destination)
            if create_surface is _png_surface:
                create_surface = partial(_png_surface, scale=png_scale)
            exports.append((destination, create_surface))

        elements = [
            element
            for depth in sorted(self._layers)
            for element in self._layers[depth].elements
        ]
        extents = [
            element.ink_extents()
            for element in elements
            if isinstance(element, cairo.RecordingSurface)
        ]
        extents = [(x, y, w, h) for x, y, w, h in extents if w > 0 and h > 0]
        if not extents:
            raise ValueError("The drawing has no bounded content to export")

        left = min(x for x, _, _, _ in extents) - margin
        top = min(y for _, y, _, _ in extents) - margin
        right = max(x + w for x, _, w, _ in extents) + margin
        bottom = max(y + h for _, y, _, h in extents) + margin
        width, height = right - left, bottom - top
        if width <= 0 or height <= 0:
            raise ValueError("The drawing has no bounded content to export")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".unbound-", dir=path.parent) as directory:
            staging = Path(directory)
            for destination, create_surface in exports:
                output = staging / destination.name
                with create_surface(output, width, height) as surface:
                    context = cairo.Context(surface)
                    self._render_layers(context, elements, left, top, width, height)

            for destination in destinations:
                (staging / destination.name).replace(destination)
