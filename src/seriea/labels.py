"""Where to write the names on a map of points, so that none covers another.

Teams of similar strength have points that nearly touch. This module only does
the arithmetic of rectangles, so it serves both the charts of the notebooks
and the map of the web app, whatever they draw with.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

Side = Literal["right", "left", "above", "below"]
"""On which side of its point a name goes."""

Box = tuple[float, float, float, float]
"""A rectangle: its left, bottom, right and top."""

SIDES: tuple[Side, ...] = ("right", "left", "above", "below")


def choose_sides(
    points: Sequence[tuple[float, float]], widths: Sequence[float], height: float, mark: float
) -> list[Side]:
    """Choose a free side for the name of each point.

    Each name tries the right of its point, then the left, above and below,
    and takes the first place free of the other points and of the names
    already placed. If all are taken, it stays on the right.

    Args:
        points: The centres of the points. They and all the sizes are in the
            same unit, for instance pixels.
        widths: How long each name is.
        height: How tall the names are.
        mark: Half the size of a point.
    """
    taken: list[Box] = [(x - mark, y - mark, x + mark, y + mark) for x, y in points]
    chosen: list[Side] = []
    for number, ((x, y), width) in enumerate(zip(points, widths, strict=True)):
        middle, near = y - height / 2, mark + 3
        boxes: dict[Side, Box] = {
            "right": (x + near, middle, x + near + width, middle + height),
            "left": (x - near - width, middle, x - near, middle + height),
            "above": (x - width / 2, y + near, x + width / 2, y + near + height),
            "below": (x - width / 2, y - near - height, x + width / 2, y - near),
        }
        others = taken[:number] + taken[number + 1 :]
        free = (side for side in SIDES if not any(_overlap(boxes[side], box) for box in others))
        side: Side = next(free, "right")
        taken.append(boxes[side])
        chosen.append(side)
    return chosen


def _overlap(one: Box, other: Box) -> bool:
    return one[0] < other[2] and other[0] < one[2] and one[1] < other[3] and other[1] < one[3]
