import cairo
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextToPath
from matplotlib.transforms import Affine2D

from .vec2 import PointLike, Vec2


def trace_math_text(
    context: cairo.Context,
    position: PointLike,
    text: str,
    size: float,
    font: str,
) -> None:
    """Add vector outlines for text with inline MathText to the current path."""
    converter = TextToPath()
    fonts = FontProperties(family=[font])
    vertices, codes = converter.get_text_path(fonts, text, ismath=True)
    outline = Path(vertices, codes)
    scale = size / converter.FONT_SCALE
    transform = Affine2D().scale(scale, -scale).translate(*position)

    for points, code in outline.iter_segments(transform=transform, simplify=False):
        if code == Path.MOVETO:
            context.move_to(*points)
        elif code == Path.LINETO:
            context.line_to(*points)
        elif code == Path.CURVE3:
            # Cairo takes cubic curves. Elevate the quadratic without flattening it.
            start = Vec2(*context.get_current_point())
            control = Vec2(*points[:2])
            end = Vec2(*points[2:])
            context.curve_to(
                *start.lerp(control, 2 / 3), *end.lerp(control, 2 / 3), *end
            )
        elif code == Path.CURVE4:
            context.curve_to(*points)
        elif code == Path.CLOSEPOLY:
            context.close_path()
