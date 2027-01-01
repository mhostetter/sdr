"""
A module containing functions for calculating path losses.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy.constants
from typing_extensions import Literal

from .._conversion import db
from .._helper import convert_output, export, verify_arraylike


@export
def free_space_path_loss(
    distance: npt.ArrayLike,
    freq: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    r"""
    Calculates the free-space path loss (FSPL) in dB.

    $$\text{FSPL} = 10 \log_{10} \left( \frac{4 \pi d f}{c} \right)^2$$

    Arguments:
        distance: The distance $d$ in meters between the transmitter and receiver.
        freq: The frequency $f$ in Hz of the signal.

    Returns:
        The free-space path loss (FSPL) in dB.

    Note:
        The free-space path loss equation is only valid in the far field. For $d < \lambda / 4 \pi$, the FSPL
        equation has a negative result, implying a path gain. This is not possible. So these path losses
        are set to 0 dB.

    Examples:
        Compute the free-space path loss for a 1 km link at 1 GHz.

        .. ipython:: python

            sdr.free_space_path_loss(1e3, 1e9)

        The free-space path loss is proportional to the square of the distance. So, doubling the distance
        results in a 6 dB increase in the free-space path loss.

        .. ipython:: python

            sdr.free_space_path_loss(2e3, 1e9)

        The free-space path loss is also proportional to the square of the frequency. So, doubling the frequency
        results in a 6 dB increase in the free-space path loss.

        .. ipython:: python

            sdr.free_space_path_loss(1e3, 2e9)

        Plot the free-space path loss at 1 GHz for distances up to 1 km.

        .. ipython:: python

            d = np.linspace(0, 1_000, 1000)  # m
            fspl = sdr.free_space_path_loss(d, 1e9)  # dB

            @savefig sdr_fspl_1.svg
            plt.figure(); \
            plt.plot(d, fspl); \
            plt.xlabel('Distance (m)'); \
            plt.ylabel('Free-space path loss (dB)');

        It is confusing why free-space path loss is proportional to the square of frequency. Is RF energy attenuated
        more at higher frequencies? The answer is no. The reason the FSPL equation has a frequency
        dependence is that it assumes omnidirectional, isotropic antennas are used at both the transmitter and
        receiver. The isotropic antenna has a gain of 0 dBi. The physical size of a roughly isotropic antenna
        (think dipole) is a function of frequency as well. So, as the frequency increases, the physical size of the
        isotropic antenna decreases. But what if the size of the antenna was fixed across frequency, as is the case
        with a parabolic dish antenna? You'll note that the gain of a parabolic dish antenna is also proportional to
        the square of the frequency, see :func:`sdr.parabolic_antenna`.

        It turns out that if omnidirectional antennas are used at both the transmitter and receiver, the total path
        loss increases with frequency. But if a parabolic reflector is used at one end, the total path loss is
        constant across frequency. Furthermore, if a parabolic reflector is used at both ends, as is the case in
        VSAT systems, the total path loss decreases with frequency.

        .. ipython:: python

            freq = np.linspace(1e6, 40e9, 1_001)

            # Free-space path loss at 1 km
            fspl = sdr.free_space_path_loss(1e3, freq)

            # Isotropic antenna gain in dBi
            iso = 0

            # 1-meter diameter parabolic dish antenna gain in dBi
            par = sdr.parabolic_antenna(freq, 1)[0]

            @savefig sdr_fspl_2.svg
            plt.figure(); \
            plt.plot(freq / 1e9, fspl - iso - iso, label="Isotropic -> Isotropic"); \
            plt.plot(freq / 1e9, fspl - iso - par, label="Isotropic -> Parabolic"); \
            plt.plot(freq / 1e9, fspl - par - par, label="Parabolic -> Parabolic"); \
            plt.legend(title="Antennas", loc="center right"); \
            plt.xlabel("Frequency (GHz), $f$"); \
            plt.ylabel("Path loss (dB)"); \
            plt.title("Path loss across center frequency");

    Group:
        link-budget-path-losses
    """
    distance = verify_arraylike(distance, float=True, non_negative=True)
    freq = verify_arraylike(freq, float=True, positive=True)

    # The free-space path loss equation is only valid in the far field. For very small distances, the FSPL
    # equation could have a negative result, implying a path gain. This is not possible. So for distances less
    # than lambda / (4 * pi), the path loss is set to 0 dB.
    lambda_ = scipy.constants.speed_of_light / freq
    distance = np.maximum(distance, lambda_ / (4 * np.pi))

    # The free-space path loss equation
    loss = db((4 * np.pi * distance * freq / scipy.constants.speed_of_light) ** 2)

    return convert_output(loss)


@export
def umi_path_loss(
    distance: npt.ArrayLike,
    freq: npt.ArrayLike,
    los: npt.ArrayLike = True,
    terminal_height: npt.ArrayLike = 1.5,
) -> npt.NDArray[np.float64]:
    r"""
    Calculates the 3GPP urban microcell (UMi) street canyon path loss in dB.

    Arguments:
        distance: The horizontal distance $10 \le d_{2D} \le 5000$ in meters between the base station and terminal.
        freq: The carrier frequency in Hz, strictly between 0.5 GHz and 100 GHz.
        los: `True` for line of sight (LOS) or `False` for non-line of sight (NLOS).
        terminal_height: The terminal antenna height $1.5 \le h_{UT} \le 22.5$ in meters.

    Returns:
        The basic outdoor path loss in dB, excluding shadow fading. The inputs are broadcast together.

    Notes:
        The base station antenna height is 10 m and the effective environment height is 1 m. The horizontal
        distance determines which side of the LOS breakpoint applies, while the loss depends on the 3-D distance
        $d_{3D} = \sqrt{d_{2D}^2 + (h_{BS} - h_{UT})^2}$. The NLOS loss is at least the LOS loss.

    References:
        - `3GPP TR 38.901 V19.2.0, Table 7.4.1-1, UMi - Street Canyon.
          <https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.02.00_60/tr_138901v190200p.pdf>`_

    Examples:
        Compare LOS and NLOS losses for a 100 m street canyon link at 28 GHz.

        .. ipython:: python

            sdr.umi_path_loss(100, 28e9, los=[True, False])

    Group:
        link-budget-path-losses
    """
    return _urban_path_loss("UMi", distance, freq, los, terminal_height)


@export
def uma_path_loss(
    distance: npt.ArrayLike,
    freq: npt.ArrayLike,
    los: npt.ArrayLike = True,
    terminal_height: npt.ArrayLike = 1.5,
    environment_height: npt.ArrayLike | None = None,
) -> npt.NDArray[np.float64]:
    r"""
    Calculates the 3GPP urban macrocell (UMa) path loss in dB.

    Arguments:
        distance: The horizontal distance $10 \le d_{2D} \le 5000$ in meters between the base station and terminal.
        freq: The carrier frequency in Hz, strictly between 0.5 GHz and 100 GHz.
        los: `True` for line of sight (LOS) or `False` for non-line of sight (NLOS).
        terminal_height: The terminal antenna height $1.5 \le h_{UT} \le 22.5$ in meters.
        environment_height: The effective environment height $h_E$ in meters. Defaults to 1 m when
            $d_{2D} \le 18$ m or $h_{UT} \le 13$ m. Otherwise, specify a realization for each link.

    Returns:
        The basic outdoor path loss in dB, excluding shadow fading. The inputs are broadcast together.

    Notes:
        The base station antenna height is 25 m. As in :func:`sdr.umi_path_loss`, the LOS breakpoint applies
        to the horizontal distance and the LOS loss is a lower bound on the NLOS loss.

        Note 1 of the table specifies a random $h_E$ per link: 1 m with probability $1/(1+C(d_{2D},h_{UT}))$,
        otherwise a uniform draw from $12, 15, 18, \ldots$ m up to $h_{UT}-1.5$ m. This function does not
        sample $h_E$. It uses the supplied value to compute the breakpoint, not the physical 3-D distance.

    References:
        - `3GPP TR 38.901 V19.2.0, Table 7.4.1-1, UMa.
          <https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.02.00_60/tr_138901v190200p.pdf>`_

    Examples:
        Compute LOS losses at 3.5 GHz for a terminal at street level and one on an upper floor.

        .. ipython:: python

            sdr.uma_path_loss(1000, 3.5e9)
            sdr.uma_path_loss(1000, 3.5e9, terminal_height=16.5, environment_height=15)

    Group:
        link-budget-path-losses
    """
    return _urban_path_loss("UMa", distance, freq, los, terminal_height, environment_height)


def _urban_path_loss(
    scenario: Literal["UMi", "UMa"],
    distance: npt.ArrayLike,
    freq: npt.ArrayLike,
    los: npt.ArrayLike,
    terminal_height: npt.ArrayLike,
    environment_height: npt.ArrayLike | None = None,
) -> npt.NDArray[np.float64]:
    distance = verify_arraylike(distance, float=True, inclusive_min=10, inclusive_max=5000).astype(float, copy=False)
    # Compare in double precision since 100 GHz is not exactly representable in float32.
    freq = verify_arraylike(freq, float=True).astype(float, copy=False)
    verify_arraylike(freq, exclusive_min=0.5e9, exclusive_max=100e9)
    terminal_height = verify_arraylike(terminal_height, float=True, inclusive_min=1.5, inclusive_max=22.5)
    if np.any(np.isnan(distance)) or np.any(np.isnan(freq)) or np.any(np.isnan(terminal_height)):
        raise ValueError("Distance, frequency, and terminal height must be finite.")
    los = verify_arraylike(los)
    if los.dtype != np.bool_:
        raise TypeError("Argument 'los' must be boolean.")

    h_ut = terminal_height.astype(float, copy=False)
    if scenario == "UMi":
        h_bs = 10.0
        h_e = 1.0
    else:
        h_bs = 25.0
        h_e = _uma_environment_height(distance, h_ut, environment_height)

    # Table 7.4.1-1, Notes 1 and 6: the breakpoint uses Hz and c = 3e8 m/s, the losses use GHz.
    d_bp = 4 * (h_bs - h_e) * (h_ut - h_e) * freq / 3e8
    log_d = np.log10(np.hypot(distance, h_bs - h_ut))
    log_f = np.log10(freq / 1e9)
    correction = np.log10(d_bp**2 + (h_bs - h_ut) ** 2)

    if scenario == "UMi":
        pl_1 = 32.4 + 21 * log_d + 20 * log_f
        pl_2 = 32.4 + 40 * log_d + 20 * log_f - 9.5 * correction
        pl_nlos = 35.3 * log_d + 22.4 + 21.3 * log_f - 0.3 * (h_ut - 1.5)
    else:
        pl_1 = 28.0 + 22 * log_d + 20 * log_f
        pl_2 = 28.0 + 40 * log_d + 20 * log_f - 9 * correction
        pl_nlos = 13.54 + 39.08 * log_d + 20 * log_f - 0.6 * (h_ut - 1.5)

    pl_los = np.where(distance <= d_bp, pl_1, pl_2)
    loss = np.where(los, pl_los, np.maximum(pl_los, pl_nlos))
    return convert_output(loss)


def _uma_environment_height(
    distance: npt.NDArray,
    terminal_height: npt.NDArray,
    environment_height: npt.ArrayLike | None,
) -> float | npt.NDArray:
    # C(d_2D, h_UT) in Note 1 is nonzero only when both thresholds are exceeded.
    variable = (distance > 18) & (terminal_height > 13)
    if environment_height is None:
        if np.any(variable):
            raise ValueError("Specify 'environment_height' for UMa links beyond 18 m with a terminal above 13 m.")
        return 1.0

    environment_height = verify_arraylike(environment_height, float=True)
    elevated = np.isin(environment_height, [12, 15, 18, 21]) & (environment_height <= terminal_height - 1.5)
    if np.any((environment_height != 1) & ~(variable & elevated)):
        raise ValueError("Argument 'environment_height' must be 1 m or a valid UMa height for each link.")
    return environment_height.astype(float, copy=False)
