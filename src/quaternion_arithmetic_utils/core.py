"""Core quaternion operations.

All functions accept and return quaternions as tuples ``(w, x, y, z)``.
The scalar part is first, matching the common Hamilton convention.
"""

import math

Quaternion = tuple[float, float, float, float]


def _as_quaternion(q):
    """Return *q* as a 4-tuple of floats.

    We accept any iterable of length 4 so callers can pass lists or
    other sequences without a manual conversion.  A ``TypeError`` is
    raised for wrong lengths so mistakes surface early.
    """
    try:
        w, x, y, z = q
    except (TypeError, ValueError):
        raise TypeError("quaternion must be an iterable of four numbers")
    return (float(w), float(x), float(y), float(z))


def hamilton_product(q1, q2):
    """Return the Hamilton product of *q1* and *q2*.

    The Hamilton product is non-commutative: ``i*j = k``, ``j*i = -k``.
    This is the composition of rotations when the quaternions are unit.
    """
    w1, x1, y1, z1 = _as_quaternion(q1)
    w2, x2, y2, z2 = _as_quaternion(q2)
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def conjugate(q):
    """Return the quaternion conjugate of *q*.

    For a unit quaternion this is the inverse rotation.
    """
    w, x, y, z = _as_quaternion(q)
    return (w, -x, -y, -z)


def norm(q):
    """Return the Euclidean norm (magnitude) of *q*.

    Uses ``math.hypot`` to avoid overflow for large components.
    """
    w, x, y, z = _as_quaternion(q)
    return math.hypot(w, x, y, z)


def normalize(q):
    """Return *q* scaled to unit length.

    Raises ``ValueError`` for the zero quaternion, which has no
    meaningful direction and cannot be normalized.
    """
    w, x, y, z = _as_quaternion(q)
    n = math.hypot(w, x, y, z)
    if n == 0.0:
        raise ValueError("cannot normalize the zero quaternion")
    return (w / n, x / n, y / n, z / n)


def rotate_vector(q, v):
    """Rotate a 3-vector *v* by the unit quaternion *q*.

    The rotation is ``q * (0, v) * conjugate(q)``.  The input quaternion
    is normalized first, so callers do not have to pre-normalize.  The
    returned vector is the imaginary part of the resulting quaternion.
    """
    q = normalize(q)
    vx, vy, vz = v
    # Quaternion representing the vector (w=0).
    p = (0.0, float(vx), float(vy), float(vz))
    rotated = hamilton_product(hamilton_product(q, p), conjugate(q))
    return (rotated[1], rotated[2], rotated[3])


def from_axis_angle(axis, angle):
    """Build a unit quaternion for a rotation around *axis* by *angle* radians.

    The axis is normalized internally, so non-unit axes are accepted.
    A zero axis raises ``ValueError``; the rotation is undefined.
    """
    ax, ay, az = axis
    axis_norm = math.hypot(ax, ay, az)
    if axis_norm == 0.0:
        raise ValueError("axis must be non-zero")
    half = angle / 2.0
    s = math.sin(half) / axis_norm
    return (math.cos(half), ax * s, ay * s, az * s)


def to_axis_angle(q):
    """Extract the axis and angle from a unit quaternion.

    Returns ``(axis, angle)`` where *axis* is a unit 3-vector and
    *angle* is in radians.  For the identity quaternion the axis is
    arbitrary; we return ``(1.0, 0.0, 0.0)`` with angle ``0.0``.

    The quaternion is normalized first.  A zero quaternion raises
    ``ValueError``.
    """
    w, x, y, z = normalize(q)
    # Clamp to the valid range to avoid ``math.acos`` domain errors
    # from floating-point rounding.
    w = max(-1.0, min(1.0, w))
    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w * w))
    if s < 1e-12:
        # Rotation angle is 0 (or 2*pi); the axis is arbitrary.
        return ((1.0, 0.0, 0.0), 0.0)
    return ((x / s, y / s, z / s), angle)
