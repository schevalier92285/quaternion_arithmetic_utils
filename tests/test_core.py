import math
import unittest

from quaternion_arithmetic_utils import (
    conjugate,
    from_axis_angle,
    hamilton_product,
    norm,
    normalize,
    rotate_vector,
    to_axis_angle,
)


class HamiltonProductTests(unittest.TestCase):
    def test_identity(self):
        identity = (1.0, 0.0, 0.0, 0.0)
        q = (0.5, -0.5, 0.5, -0.5)
        self.assertEqual(hamilton_product(identity, q), q)
        self.assertEqual(hamilton_product(q, identity), q)

    def test_basis_products(self):
        i = (0.0, 1.0, 0.0, 0.0)
        j = (0.0, 0.0, 1.0, 0.0)
        k = (0.0, 0.0, 0.0, 1.0)
        self.assertEqual(hamilton_product(i, j), k)
        self.assertEqual(hamilton_product(j, i), (0.0, 0.0, 0.0, -1.0))
        self.assertEqual(hamilton_product(j, k), i)
        self.assertEqual(hamilton_product(k, j), (0.0, -1.0, 0.0, 0.0))
        self.assertEqual(hamilton_product(k, i), j)
        self.assertEqual(hamilton_product(i, k), (0.0, 0.0, -1.0, 0.0))

    def test_non_commutative(self):
        q1 = (1.0, 2.0, 3.0, 4.0)
        q2 = (4.0, 3.0, 2.0, 1.0)
        self.assertNotEqual(hamilton_product(q1, q2), hamilton_product(q2, q1))

    def test_accepts_lists(self):
        self.assertEqual(
            hamilton_product([1, 0, 0, 0], [0, 1, 0, 0]),
            (0.0, 1.0, 0.0, 0.0),
        )

    def test_bad_length_raises(self):
        with self.assertRaises(TypeError):
            hamilton_product((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))


class ConjugateTests(unittest.TestCase):
    def test_conjugate(self):
        self.assertEqual(conjugate((1.0, 2.0, 3.0, 4.0)), (1.0, -2.0, -3.0, -4.0))

    def test_conjugate_of_identity(self):
        self.assertEqual(conjugate((1.0, 0.0, 0.0, 0.0)), (1.0, 0.0, 0.0, 0.0))

    def test_product_with_conjugate_is_real(self):
        q = (0.5, -0.5, 0.5, -0.5)
        p = hamilton_product(q, conjugate(q))
        self.assertAlmostEqual(p[0], 1.0)
        self.assertAlmostEqual(p[1], 0.0)
        self.assertAlmostEqual(p[2], 0.0)
        self.assertAlmostEqual(p[3], 0.0)


class NormTests(unittest.TestCase):
    def test_norm(self):
        self.assertAlmostEqual(norm((0.0, 3.0, 4.0, 0.0)), 5.0)

    def test_norm_of_zero(self):
        self.assertEqual(norm((0.0, 0.0, 0.0, 0.0)), 0.0)


class NormalizeTests(unittest.TestCase):
    def test_normalize_unit(self):
        q = (0.0, 1.0, 0.0, 0.0)
        self.assertEqual(normalize(q), q)

    def test_normalize_scales(self):
        q = normalize((0.0, 3.0, 4.0, 0.0))
        self.assertAlmostEqual(norm(q), 1.0)
        self.assertAlmostEqual(q[1], 0.6)
        self.assertAlmostEqual(q[2], 0.8)

    def test_normalize_zero_raises(self):
        with self.assertRaises(ValueError):
            normalize((0.0, 0.0, 0.0, 0.0))


class RotateVectorTests(unittest.TestCase):
    def test_rotate_90_about_z(self):
        q = from_axis_angle((0.0, 0.0, 1.0), math.pi / 2.0)
        v = rotate_vector(q, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(v[0], 0.0, places=12)
        self.assertAlmostEqual(v[1], 1.0, places=12)
        self.assertAlmostEqual(v[2], 0.0, places=12)

    def test_rotate_identity(self):
        q = (1.0, 0.0, 0.0, 0.0)
        v = rotate_vector(q, (1.0, 2.0, 3.0))
        self.assertAlmostEqual(v[0], 1.0)
        self.assertAlmostEqual(v[1], 2.0)
        self.assertAlmostEqual(v[2], 3.0)

    def test_rotate_preserves_length(self):
        q = from_axis_angle((1.0, 1.0, 1.0), 0.7)
        v = rotate_vector(q, (2.0, -1.0, 0.5))
        self.assertAlmostEqual(math.hypot(*v), math.hypot(2.0, -1.0, 0.5))

    def test_zero_quaternion_raises(self):
        with self.assertRaises(ValueError):
            rotate_vector((0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0))


class AxisAngleTests(unittest.TestCase):
    def test_from_axis_angle_unit_axis(self):
        q = from_axis_angle((0.0, 0.0, 1.0), math.pi)
        self.assertAlmostEqual(q[0], 0.0)
        self.assertAlmostEqual(q[3], 1.0)

    def test_from_axis_angle_non_unit_axis(self):
        q = from_axis_angle((0.0, 0.0, 5.0), math.pi)
        self.assertAlmostEqual(q[0], 0.0)
        self.assertAlmostEqual(q[3], 1.0)

    def test_from_axis_angle_zero_axis_raises(self):
        with self.assertRaises(ValueError):
            from_axis_angle((0.0, 0.0, 0.0), 1.0)

    def test_to_axis_angle_round_trip(self):
        axis = (1.0, 2.0, 3.0)
        angle = 1.2
        q = from_axis_angle(axis, angle)
        got_axis, got_angle = to_axis_angle(q)
        self.assertAlmostEqual(got_angle, angle)
        n = math.hypot(*axis)
        self.assertAlmostEqual(got_axis[0], axis[0] / n)
        self.assertAlmostEqual(got_axis[1], axis[1] / n)
        self.assertAlmostEqual(got_axis[2], axis[2] / n)

    def test_to_axis_angle_identity(self):
        axis, angle = to_axis_angle((1.0, 0.0, 0.0, 0.0))
        self.assertEqual(axis, (1.0, 0.0, 0.0))
        self.assertEqual(angle, 0.0)

    def test_to_axis_angle_zero_quaternion_raises(self):
        with self.assertRaises(ValueError):
            to_axis_angle((0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
