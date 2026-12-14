import numpy as np
import pytest

import sdr


@pytest.mark.parametrize("sps", [4, 8, 10])
def test_precoded_waveform(sps):
    # Compute the CPFSK phase directly from consecutive input bits before packing.
    bits = np.array([1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1])
    data = 2 * bits - 1
    signs = data[1:] * data[:-1]
    phase = np.pi * bits[0] + np.pi / sps * np.r_[0, np.repeat(signs, sps // 2).cumsum()]
    expected = np.exp(1j * phase) / np.sqrt(sps)

    symbols = sdr.pack(bits, 2)
    msk = sdr.MSK(sps=sps, precoding=True)
    x = msk.modulate(symbols)
    np.testing.assert_allclose(x[sps // 2 : symbols.size * sps + 1], expected, atol=1e-12)
    np.testing.assert_array_equal(msk.demodulate(x)[0], symbols)


def test_precoding_default():
    symbols = np.array([0, 1, 3, 2])
    oqpsk = sdr.OQPSK(sps=8, pulse_shape=sdr.half_sine(8))
    np.testing.assert_array_equal(sdr.MSK().modulate(symbols), oqpsk.modulate(symbols))


def test_precoded_decisions():
    msk = sdr.MSK(precoding=True)
    symbols = np.array([1, 2, 3, 0])
    mapped = msk.map_symbols(symbols)
    original = mapped.copy()
    decisions, points = msk.decide_symbols(mapped)
    np.testing.assert_array_equal(decisions, symbols)
    np.testing.assert_array_equal(points, msk.symbol_map[symbols])
    np.testing.assert_array_equal(mapped, original)


def test_precoded_bit_order():
    # For 00 01, the three phase steps are +pi/2, +pi/2, -pi/2.
    symbols = sdr.pack([0, 0, 0, 1], 2)
    np.testing.assert_array_equal(symbols, [0, 1])
    x = sdr.MSK(precoding=True).modulate(symbols)
    peaks = np.array([1, 1j, -1, 1j]) / np.sqrt(8)
    np.testing.assert_allclose(x[4::4], peaks, atol=1e-12)


@pytest.mark.parametrize("split", [1, 2, 3, 4])
def test_precoded_chunks(split):
    symbols = np.array([1, 0, 2, 3, 1])
    first = sdr.MSK(precoding=True)
    second = sdr.MSK(precoding=True, symbol_offset=split)
    left = first.modulate(symbols[:split])
    right = second.modulate(symbols[split:])
    expected = first.modulate(symbols)
    combined = np.zeros_like(expected)
    combined[: left.size] += left
    combined[split * 8 :] += right
    np.testing.assert_allclose(combined, expected, atol=1e-12)
    np.testing.assert_array_equal(np.atleast_1d(second.demodulate(right)[0]), symbols[split:])


def test_precoding_conventions():
    with pytest.raises(ValueError):
        sdr.MSK(precoding=True, phase_offset=0)
    with pytest.raises(ValueError):
        sdr.MSK(precoding=True, symbol_labels="bin")
    with pytest.raises(ValueError):
        sdr.MSK(precoding=True, symbol_offset=-1)
