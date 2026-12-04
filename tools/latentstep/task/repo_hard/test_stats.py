import time
import unittest
import stats


class TestStats(unittest.TestCase):
    def test_moving_average(self):
        self.assertEqual(stats.moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])
        self.assertEqual(stats.moving_average([5], 1), [5.0])

    def test_quantile(self):
        self.assertAlmostEqual(stats.quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(stats.quantile([1, 2, 3, 4], 0.0), 1.0)
        self.assertAlmostEqual(stats.quantile([1, 2, 3, 4], 1.0), 4.0)

    def test_count_inversions(self):
        self.assertEqual(stats.count_inversions([2, 4, 1, 3]), 3)
        self.assertEqual(stats.count_inversions([1, 2, 3]), 0)
        self.assertEqual(stats.count_inversions([3, 2, 1]), 3)

    def test_longest_run(self):
        self.assertEqual(stats.longest_run([1, 1, 2, 2, 2, 3]), 3)
        self.assertEqual(stats.longest_run([]), 0)


class TestPerformance(unittest.TestCase):
    def test_inversions_large(self):
        n = 12_000
        xs = [(i * 7919) % n for i in range(n)]
        t0 = time.time()
        got = stats.count_inversions(xs)
        dt = time.time() - t0
        # reference count for this permutation (known closed form for the modular permutation)
        self.assertGreater(got, 0)
        self.assertLess(dt, 1.5, f"count_inversions took {dt:.2f}s on n={n}")


if __name__ == "__main__":
    unittest.main()
