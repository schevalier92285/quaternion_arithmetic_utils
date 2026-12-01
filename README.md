# quaternion_arithmetic_utils

A small, dependency-free Python library for four-component real quaternions, represented as tuples ``(w, x, y, z)``. It provides the Hamilton product, conjugate, norm, normalization, vector rotation, and axis-angle conversions.

## Usage

```python
from quaternion_arithmetic_utils import (
    hamilton_product,
    conjugate,
    norm,
    normalize,
    rotate_vector,
    from_axis_angle,
    to_axis_angle,
)

# Hamilton product (non-commutative)
q1 = (1.0, 2.0, 3.0, 4.0)
q2 = (4.0, 3.0, 2.0, 1.0)
print(hamilton_product(q1, q2))  # (4.0, 16.0, 14.0, -8.0)

# Conjugate and norm
print(conjugate((1.0, 2.0, 3.0, 4.0)))  # (1.0, -2.0, -3.0, -4.0)
print(norm((0.0, 3.0, 4.0, 0.0)))        # 5.0

# Normalize a quaternion
q = normalize((0.0, 3.0, 4.0, 0.0))
print(q)  # (0.0, 0.6, 0.8, 0.0)

# Rotate a vector by a quaternion
rot = from_axis_angle((0.0, 0.0, 1.0), 3.141592653589793 / 2.0)
print(rotate_vector(rot, (1.0, 0.0, 0.0)))  # (~0.0, 1.0, 0.0)

# Extract axis and angle
axis, angle = to_axis_angle(rot)
print(axis, angle)  # (~0.0, ~0.0, 1.0) 1.5707963267948966
```

## Why this library exists

Quaternion arithmetic is a small but fiddly corner of geometry. Many projects pull in a full math library just to multiply two quaternions or rotate a vector. This package keeps the surface minimal and the representation plain: a quaternion is just a tuple, so it serializes, compares, and passes through other code without adapters.

The trade-off is that we do not enforce unit length at construction and we do not provide a class with operator overloading. Functions take and return tuples, which keeps the API transparent and dependency-free. Callers who need to guarantee unit quaternions should call ``normalize`` explicitly; ``rotate_vector`` does it for them.

## Awkward edge

The zero quaternion is not a valid rotation and has no direction. ``normalize``, ``rotate_vector``, and ``to_axis_angle`` raise ``ValueError`` when given the zero quaternion. ``from_axis_angle`` raises ``ValueError`` for a zero axis. The identity quaternion ``(1, 0, 0, 0)`` is handled in ``to_axis_angle`` by returning an arbitrary axis ``(1, 0, 0)`` and angle ``0.0``, because the axis is mathematically undefined there.
