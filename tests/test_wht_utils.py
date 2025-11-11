import unittest

import numpy as np

from src.wht_utils import fwht, fwht2d, ifwht, ifwht2d


class TestWHTUtils(unittest.TestCase):
    def test_fwht_round_trip_with_padding_and_trim(self) -> None:
        signal = np.array([4.0, 2.0, 2.0, 0.0, 0.0, 2.0, -2.0, 0.0, 5.0])
        coeffs = fwht(signal, pad_to_power_of_two=True, normalize=False)
        reconstructed = ifwht(coeffs, trim_length=signal.size)
        np.testing.assert_allclose(reconstructed, signal)

    def test_fwht_requires_power_of_two_without_padding(self) -> None:
        with self.assertRaises(ValueError):
            fwht([1.0, 2.0, 3.0], pad_to_power_of_two=False)

    def test_fwht2d_round_trip_with_padding_and_trim(self) -> None:
        matrix = np.array(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ]
        )
        coeffs = fwht2d(matrix, pad_to_power_of_two=True, normalize=False)
        reconstructed = ifwht2d(coeffs, trim_shape=matrix.shape)
        np.testing.assert_allclose(reconstructed, matrix)

    def test_fwht2d_normalized_round_trip_matches_original(self) -> None:
        matrix = np.arange(16, dtype=float).reshape(4, 4)
        coeffs = fwht2d(matrix, pad_to_power_of_two=False, normalize=True)
        reconstructed = ifwht2d(coeffs, assume_normalized=True)
        np.testing.assert_allclose(reconstructed, matrix)


if __name__ == "__main__":
    unittest.main()
