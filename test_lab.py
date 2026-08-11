import unittest
import numpy as np

import Lab3
import Lab4


class TestLab3(unittest.TestCase):

    def test_label_encoding(self):
        result, mapping = Lab3.labelencoding(["A", "B", "A"])
        self.assertEqual(result, [0, 1, 0])

    def test_onehot(self):
        result, categories = Lab3.onehot(["A", "B", "A"])
        self.assertEqual(result, [[1, 0], [0, 1], [1, 0]])

    def test_minkowski(self):
        self.assertAlmostEqual(
            Lab3.minkowsi([1, 2, 3], [4, 6, 8], 2),
            np.sqrt(50)
        )

    def test_dot_product(self):
        self.assertEqual(
            Lab3.dotproduct([1, 2, 3], [4, 5, 6]),
            32
        )

    def test_norm(self):
        self.assertAlmostEqual(
            Lab3.norm([3, 4]),
            5
        )

    def test_mean(self):
        self.assertEqual(
            Lab3.mean([1, 2, 3, 4]),
            2.5
        )

    def test_variance(self):
        self.assertAlmostEqual(
            Lab3.variance([1, 2, 3, 4]),
            1.25
        )

    def test_std(self):
        self.assertAlmostEqual(
            Lab3.std([1, 2, 3, 4]),
            np.sqrt(1.25)
        )


class TestLab4(unittest.TestCase):

    def test_label_encoding(self):
        result, mapping = Lab4.label_encode(["A", "B", "A"])
        self.assertEqual(result, [0, 1, 0])

    def test_onehot(self):
        result, categories = Lab4.one_hot_encode(["A", "B", "A"])
        self.assertEqual(result, [[1, 0], [0, 1], [1, 0]])

    def test_minkowski(self):
        self.assertAlmostEqual(
            Lab4.minkowski_distance([1, 2, 3], [4, 6, 8], 2),
            np.sqrt(50)
        )

    def test_dot_product(self):
        self.assertEqual(
            Lab4.dot_product([1, 2, 3], [4, 5, 6]),
            32
        )

    def test_norm(self):
        self.assertAlmostEqual(
            Lab4.euclidean_norm([3, 4]),
            5
        )

    def test_mean(self):
        self.assertEqual(
            Lab4.mean([1, 2, 3, 4]),
            2.5
        )

    def test_variance(self):
        self.assertAlmostEqual(
            Lab4.variance([1, 2, 3, 4]),
            1.25
        )

    def test_std(self):
        self.assertAlmostEqual(
            Lab4.standard_deviation([1, 2, 3, 4]),
            np.sqrt(1.25)
        )


if __name__ == "__main__":
    unittest.main()