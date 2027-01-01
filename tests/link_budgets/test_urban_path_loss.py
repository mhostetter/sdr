import numpy as np
import pytest

import sdr

# Reference values from 3GPP TR 38.901 V19.2.0, Table 7.4.1-1, evaluated with decimal arithmetic.
# Beyond the breakpoint, start at PL1 evaluated at the breakpoint's 3-D range r and add 40 log10(d_3D / r).


@pytest.mark.parametrize(
    "model, breakpoint, expected",
    [
        (sdr.umi_path_loss, 210, [92.051093991742, 92.055430862348, 92.063687648393]),
        (sdr.uma_path_loss, 560, [99.348199497738, 99.349902806920, 99.352999181675]),
    ],
)
def test_los_breakpoint(model, breakpoint, expected):
    # Just before the breakpoint the 3-D range already exceeds it, but the horizontal distance does not.
    distance = breakpoint + np.array([-0.1, 0, 0.1])
    np.testing.assert_allclose(model(distance, 3.5e9), expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "model, los, nlos",
    [
        (
            sdr.umi_path_loss,
            [[66.761032808092, 84.822832547931], [147.111265708750, 148.021003935641]],
            [[73.456859764392, 92.692676487320], [164.562312650400, 183.798129373329]],
        ),
        (
            sdr.uma_path_loss,
            [[69.839915852500, 87.901715592339], [137.366091358790, 139.179040869946]],
            [[79.415012162075, 97.476811901914], [168.977296112649, 187.039095852488]],
        ),
    ],
)
def test_distance_and_frequency(model, los, nlos):
    distance = np.array([[10], [5000]], dtype=np.int16)
    freq = [3.5e9, 28e9]
    np.testing.assert_allclose(model(distance, freq), los, rtol=0, atol=1e-10)
    np.testing.assert_allclose(model(distance, freq, los=False), nlos, rtol=0, atol=1e-10)


def test_single_precision_inputs():
    # The largest float32 below 100 GHz must not be rejected by rounding the upper bound down to float32.
    freq = np.float32(99_999_997_952)
    loss = sdr.umi_path_loss(np.array([100], dtype=np.float32), freq)
    np.testing.assert_allclose(loss, [114.432828037609], rtol=0, atol=1e-10)


def test_umi_terminal_height():
    loss = sdr.umi_path_loss(10, 3.5e9, los=[True, False], terminal_height=22.5)
    np.testing.assert_allclose(loss, [68.572331564676, 70.201566721887], rtol=0, atol=1e-10)


def test_uma_nlos_floor():
    # At 10 m the unbounded NLOS expression gives 59.1159 dB, less than the LOS loss.
    loss = sdr.uma_path_loss([10, 1000], 3.5e9, los=False, terminal_height=16.5, environment_height=1)
    np.testing.assert_allclose(loss, [63.479112423382, 132.661973986607], rtol=0, atol=1e-10)


def test_uma_environment_height():
    # Different realizations of h_E move the breakpoint but do not change the physical 3-D distance.
    loss = sdr.uma_path_loss(1000, 3.5e9, terminal_height=[1.5, 16.5, 16.5], environment_height=[1, 1, 15])
    np.testing.assert_allclose(loss, [109.411894774695, 104.881706030077, 107.669647415587], rtol=0, atol=1e-10)

    loss = sdr.uma_path_loss(18, 3.5e9, terminal_height=22.5)
    assert isinstance(loss, float)
    assert loss == pytest.approx(66.588631976158, abs=1e-10)


@pytest.mark.parametrize("model", [sdr.umi_path_loss, sdr.uma_path_loss])
def test_invalid_inputs(model):
    for distance in [9, 5001, np.nan]:
        with pytest.raises(ValueError):
            model([100, distance], 3.5e9)
    for freq in [0.5e9, 100e9, np.inf, np.nan]:
        with pytest.raises(ValueError):
            model(100, freq)
    for height in [1, 23, np.nan]:
        with pytest.raises(ValueError):
            model(100, 3.5e9, terminal_height=height)
    with pytest.raises(TypeError):
        model(100, 3.5e9, los="NLOS")
    with pytest.raises(TypeError):
        model(100j, 3.5e9)


@pytest.mark.parametrize("height", [None, 0, 13, 18, np.nan])
def test_invalid_environment_height(height):
    with pytest.raises(ValueError, match="environment_height"):
        sdr.uma_path_loss(100, 3.5e9, terminal_height=16.5, environment_height=height)


def test_environment_height_outside_support():
    with pytest.raises(ValueError, match="environment_height"):
        sdr.uma_path_loss([18, 100], 3.5e9, terminal_height=16.5, environment_height=12)
