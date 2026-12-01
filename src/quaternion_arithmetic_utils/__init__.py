"""Quaternion arithmetic utilities for four-component real quaternions.

Quaternions are represented as 4-tuples of floats ``(w, x, y, z)``.
"""

from .core import (
    hamilton_product,
    conjugate,
    norm,
    normalize,
    rotate_vector,
    from_axis_angle,
    to_axis_angle,
)

__all__ = [
    "hamilton_product",
    "conjugate",
    "norm",
    "normalize",
    "rotate_vector",
    "from_axis_angle",
    "to_axis_angle",
]
