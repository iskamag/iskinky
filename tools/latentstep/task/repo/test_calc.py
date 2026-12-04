import unittest
import calc


class TestCalc(unittest.TestCase):
    def test_mean(self):
        self.assertAlmostEqual(calc.mean([1, 2, 3]), 2.0)
        self.assertAlmostEqual(calc.mean([10]), 10.0)
        self.assertAlmostEqual(calc.mean([2, 4, 6, 8]), 5.0)

    def test_median_even(self):
        self.assertAlmostEqual(calc.median([4, 1, 3, 2]), 2.5)
        self.assertAlmostEqual(calc.median([1, 2]), 1.5)

    def test_median_odd(self):
        self.assertAlmostEqual(calc.median([3, 1, 2]), 2.0)

    def test_running_sum(self):
        self.assertEqual(calc.running_sum([1, 2, 3, 4]), [1, 3, 6, 10])
        self.assertEqual(calc.running_sum([]), [])

    def test_bucket_counts(self):
        self.assertEqual(calc.bucket_counts([0, 1, 1.5, 2, 3], [0, 1, 2, 3]), [1, 2, 2])
        self.assertEqual(calc.bucket_counts([], [0, 1]), [0])

    def test_parse_range(self):
        self.assertEqual(calc.parse_range("2-5"), [2, 3, 4, 5])
        self.assertEqual(calc.parse_range("0-0"), [0])


if __name__ == "__main__":
    unittest.main()
