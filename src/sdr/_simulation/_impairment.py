"""
A module containing functions for simulating various signal impairments.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .._conversion import linear
from .._farrow import FarrowResampler
from .._helper import (
    convert_output,
    export,
    verify_arraylike,
    verify_not_specified,
    verify_only_one_specified,
    verify_scalar,
)
from .._measurement import average_power


@export
def awgn(
    x: npt.ArrayLike,
    snr: float | None = None,
    noise: float | None = None,
    seed: int | None = None,
) -> npt.NDArray:
    r"""
    Adds additive white Gaussian noise (AWGN) to the time-domain signal $x[n]$.

    Arguments:
        x: The time-domain signal $x[n]$ to which AWGN is added.
        snr: The desired signal-to-noise ratio (SNR) in dB. If specified, the average signal power is measured
            explicitly. It is assumed that $x[n]$ contains signal only. If the signal power is known, the
            desired noise variance can be computed and passed in `noise`. If `snr` is `None`,
            `noise` must be specified.
        noise: The noise power (variance) in linear units. If `noise` is `None`, `snr` must be specified.
        seed: The seed for the random number generator. This is passed to :func:`numpy.random.default_rng`.

    Returns:
        The noisy signal $x[n] + w[n]$.

    Notes:
        The signal-to-noise ratio (SNR) is defined as

        $$
        \text{SNR} = \frac{P_{\text{signal,avg}}}{P_{\text{noise}}}
        = \frac{\frac{1}{N} \sum_{n=0}^{N-1} \left| x[n] \right|^2}{\sigma^2} ,
        $$

        where $\sigma^2$ is the noise variance. The output signal, with the specified SNR, is $y[n] = x[n] + w[n]$.

        For real signals:
        $$w \sim \mathcal{N}(0, \sigma^2)$$

        For complex signals:
        $$w \sim \mathcal{CN}(0, \sigma^2) = \mathcal{N}(0, \sigma^2 / 2) + j\mathcal{N}(0, \sigma^2 / 2)$$

    Examples:
        Create a real sinusoid and set its $S/N$ to 10 dB.

        .. ipython:: python

            x = np.sin(2 * np.pi * 5 * np.arange(100) / 100); \
            y = sdr.awgn(x, snr=10)

            @savefig sdr_awgn_1.svg
            plt.figure(); \
            sdr.plot.time_domain(x, label="$x[n]$"); \
            sdr.plot.time_domain(y, label="$y[n]$"); \
            plt.title("Input signal $x[n]$ and noisy output signal $y[n]$ with 10 dB SNR");

        Create a QPSK reference signal and set its $E_s/N_0$ to 10 dB. When the signal has 1 sample per symbol,
        $E_s/N_0$ is equivalent to the discrete-time $S/N$.

        .. ipython:: python

            psk = sdr.PSK(4, phase_offset=45); \
            s = np.random.randint(0, psk.order, 1_000); \
            x = psk.map_symbols(s); \
            y = sdr.awgn(x, snr=10)

            @savefig sdr_awgn_2.svg
            plt.figure(); \
            sdr.plot.constellation(x, label="$x[n]$", zorder=2); \
            sdr.plot.constellation(y, label="$y[n]$", zorder=1); \
            plt.title(f"QPSK constellations for $x[n]$ with $\\infty$ dB $E_s/N_0$\nand $y[n]$ with 10 dB $E_s/N_0$");

    Group:
        simulation-impairments
    """
    x = verify_arraylike(x, complex=True)
    verify_only_one_specified(snr, noise)

    if snr is not None:
        verify_scalar(snr, float=True)
        snr_linear = linear(snr)
        signal_power = average_power(x)
        noise_power = signal_power / snr_linear
    elif noise is not None:
        verify_scalar(noise, float=True, non_negative=True)
        noise_power = noise

    rng = np.random.default_rng(seed)
    if np.iscomplexobj(x):
        w = rng.normal(0, np.sqrt(noise_power / 2), x.shape) + 1j * rng.normal(0, np.sqrt(noise_power / 2), x.shape)
    else:
        w = rng.normal(0, np.sqrt(noise_power), x.shape)

    y = x + w

    return convert_output(y)


@export
def iq_imbalance(x: npt.ArrayLike, amplitude: float, phase: float = 0.0) -> npt.NDArray[np.complex128]:
    r"""
    Applies IQ imbalance to the complex time-domain signal $x[n]$.

    Arguments:
        x: The complex time-domain signal $x[n]$ to which IQ imbalance is applied.
        amplitude: The amplitude imbalance $A$ in dB. A positive value indicates that the in-phase component is
            larger than the quadrature component.
        phase: The phase imbalance $\phi$ in degrees. A positive value indicates that the quadrature component
            leads the in-phase component.

    Returns:
        The signal $x[n]$ with IQ imbalance applied.

    Notes:
        The IQ imbalance is applied by independently scaling and rotating the I and Q axes.

        $$g_I = 10^{(A/2)/20} \exp\left(j \frac{-\phi}{2} \frac{\pi}{180}\right)$$
        $$g_Q = 10^{(-A/2)/20} \exp\left(j \frac{\phi}{2} \frac{\pi}{180}\right)$$
        $$y[n] = g_I \operatorname{Re}\{x[n]\} + j g_Q \operatorname{Im}\{x[n]\}$$

    Examples:
        Positive amplitude imbalance horizontally stretches the constellation, while negative amplitude imbalance
        vertically stretches the constellation.

        .. ipython:: python

            psk = sdr.PSK(4, phase_offset=45); \
            s = np.random.randint(0, 4, 1_000); \
            x = psk.map_symbols(s); \
            y1 = sdr.iq_imbalance(x, 5, 0); \
            y2 = sdr.iq_imbalance(x, -5, 0)

            @savefig sdr_iq_imbalance_1.svg
            plt.figure(); \
            plt.subplot(1, 2, 1); \
            sdr.plot.constellation(x, label="$x[n]$"); \
            sdr.plot.constellation(y1, label="$y_1[n]$"); \
            plt.title("5 dB amplitude imbalance"); \
            plt.subplot(1, 2, 2); \
            sdr.plot.constellation(x, label="$x[n]$"); \
            sdr.plot.constellation(y2, label="$y_2[n]$"); \
            plt.title("-5 dB amplitude imbalance");

        Positive phase imbalance stretches to the northwest, while negative phase imbalance stretches to the
        northeast

        .. ipython:: python

            y1 = sdr.iq_imbalance(x, 0, 20); \
            y2 = sdr.iq_imbalance(x, 0, -20)

            @savefig sdr_iq_imbalance_2.svg
            plt.figure(); \
            plt.subplot(1, 2, 1); \
            sdr.plot.constellation(x, label="$x[n]$"); \
            sdr.plot.constellation(y1, label="$y_1[n]$"); \
            plt.title("20 deg phase imbalance"); \
            plt.subplot(1, 2, 2); \
            sdr.plot.constellation(x, label="$x[n]$"); \
            sdr.plot.constellation(y2, label="$y_2[n]$"); \
            plt.title("-20 deg phase imbalance");

    Group:
        simulation-impairments
    """
    x = verify_arraylike(x, complex=True, imaginary=True)
    verify_scalar(amplitude, float=True)
    verify_scalar(phase, float=True)

    phase = np.deg2rad(phase)

    # Split the phase imbalance symmetrically between the I and Q axes. With this
    # convention, positive phase rotates the I axis by -phi/2 and the Q axis by
    # +phi/2, so Q leads I by phi degrees.
    gain_i = linear(0.5 * amplitude, type="voltage") * np.exp(1j * -0.5 * phase)
    gain_q = linear(-0.5 * amplitude, type="voltage") * np.exp(1j * 0.5 * phase)

    y = gain_i * x.real + 1j * gain_q * x.imag

    return convert_output(y)


@export
def sample_rate_offset(
    x: npt.ArrayLike,
    offset: npt.ArrayLike,
    offset_rate: float = 0.0,
    sample_rate: float = 1.0,
) -> npt.NDArray:
    r"""
    Applies a sample rate offset to the time-domain signal $x[n]$.

    Arguments:
        x: The time-domain signal $x[n]$ to which the sample rate offset is applied.
        offset: The sample rate offset $\Delta f_s = f_{s,\text{new}} - f_{s}$ in samples/s. The offset can be a scalar
            or an array of the same size as $x[n]$.
        offset_rate: The sample rate offset rate $\Delta^2 f_s / \Delta t$ in samples/s^2.
        sample_rate: The current sample rate $f_s$ in samples/s.

    Returns:
        The signal $x[n]$ with sample rate offset applied.

    Notes:
        The sample rate offset is applied using a Farrow resampler. The resampling rate is calculated as follows.

        $$
        \Delta f_s(t) = \Delta f_s + \frac{\Delta f_s}{\Delta t} t
        $$

        $$
        \text{rate}(t) = \frac{f_{s,\text{new}}(t)}{f_s}
        = \frac{f_s + \Delta f_s(t)}{f_s}
        $$

    Examples:
        Consider a reference signal of slope 1. The value of the signal is equivalent to the input sample number.
        Then resample this signal with various constant sample rate offsets.

        .. ipython:: python

            x = np.arange(0, 20)

            @savefig sdr_sample_rate_offset_1.svg
            plt.figure(); \
            sdr.plot.time_domain(sdr.sample_rate_offset(x, 0), marker=".", label=0); \
            sdr.plot.time_domain(sdr.sample_rate_offset(x, -0.2), marker=".", label=-0.2); \
            sdr.plot.time_domain(sdr.sample_rate_offset(x, 0.2), marker=".", label=0.2); \
            plt.xlabel("Output sample, $n$"); \
            plt.ylabel("Input sample, $n$"); \
            plt.legend(title="Offset"); \
            plt.title("Constant sample rate offset");

        The same can be done with a constant sample rate offset rate.

        .. ipython:: python

            @savefig sdr_sample_rate_offset_2.svg
            plt.figure(); \
            sdr.plot.time_domain(sdr.sample_rate_offset(x, 0), marker=".", label=0); \
            sdr.plot.time_domain(sdr.sample_rate_offset(x, 0.2, offset_rate=0 / x.size), marker=".", label="0.2 + 0/n"); \
            sdr.plot.time_domain(sdr.sample_rate_offset(x, 0.2, offset_rate=-0.2 / x.size), marker=".", label="0.2 + -0.2/n"); \
            sdr.plot.time_domain(sdr.sample_rate_offset(x, 0.2, offset_rate=-0.4 / x.size), marker=".", label="0.2 + -0.4/n"); \
            sdr.plot.time_domain(sdr.sample_rate_offset(x, 0.2, offset_rate=-0.8 / x.size), marker=".", label="0.2 + -0.8/n"); \
            plt.xlabel("Output sample, $n$"); \
            plt.ylabel("Input sample, $n$"); \
            plt.legend(title="Offset"); \
            plt.title("Constant sample rate offset rate");

        Create a QPSK reference signal.

        .. ipython:: python

            psk = sdr.PSK(4, phase_offset=45); \
            s = np.random.randint(0, psk.order, 1_000); \
            x = psk.map_symbols(s)

        Add 10 ppm of sample rate offset. Since the default sample rate is 1 sample/s, this corresponds to an
        offset of $10^{-5}$ samples/s.

        .. ipython:: python

            y = sdr.sample_rate_offset(x, 10e-6)

            @savefig sdr_sample_rate_offset_3.svg
            plt.figure(); \
            sdr.plot.constellation(x, label="$x[n]$", zorder=2); \
            sdr.plot.constellation(y, label="$y[n]$", zorder=1); \
            plt.title("10 ppm sample rate offset");

        Add 100 ppm of sample rate offset. Since the default sample rate is 1 sample/s, this corresponds to an
        offset of $10^{-4}$ samples/s.

        .. ipython:: python

            y = sdr.sample_rate_offset(x, 100e-6)

            @savefig sdr_sample_rate_offset_4.svg
            plt.figure(); \
            sdr.plot.constellation(x, label="$x[n]$", zorder=2); \
            sdr.plot.constellation(y, label="$y[n]$", zorder=1); \
            plt.title("100 ppm sample rate offset");

    Group:
        simulation-impairments
    """
    x = verify_arraylike(x, complex=True, ndim=1)
    offset = verify_arraylike(offset, float=True, atleast_1d=True, sizes=[1, x.size])
    verify_scalar(offset_rate, float=True)
    verify_scalar(sample_rate, float=True, positive=True)

    farrow = FarrowResampler(3)

    n = x.size
    x_pad = np.append(x, np.zeros(farrow.delay, dtype=x.dtype))

    if offset.size != 1:
        offset = np.pad(offset, (0, farrow.delay), mode="edge")
    t = np.arange(0, x_pad.size) / sample_rate
    rate = (sample_rate + offset + offset_rate * t) / sample_rate

    y = farrow(x_pad, rate, mode="rate")

    # Trim to the expected number of outputs from the original input duration.
    n_outputs = int(np.ceil(n * np.max(rate[:n]) - 1e-12))
    y = y[:n_outputs]

    return convert_output(y)


@export
def frequency_offset(
    x: npt.ArrayLike,
    offset: npt.ArrayLike,
    offset_rate: float = 0.0,
    phase: float = 0.0,
    sample_rate: float = 1.0,
) -> npt.NDArray:
    r"""
    Applies a frequency and phase offset to the time-domain signal $x[n]$.

    Arguments:
        x: The time-domain signal $x[n]$ to which the frequency offset is applied.
        offset: The frequency offset $\Delta f = f_{\text{new}} - f$ in Hz.
        offset_rate: The frequency offset rate $\Delta^2 f / \Delta t$ in Hz/s. For example, a frequency
            offset varying from 1 kHz to 2 kHz over 1 ms, the offset rate is 1 kHz / 1 ms or 1 MHz/s.
        phase: The phase offset $\phi$ in degrees.
        sample_rate: The sample rate $f_s$ in samples/s.

    Returns:
        The signal $x[n]$ with frequency offset applied.

    Notes:
        The frequency offset is applied by multiplying the signal by a local oscillator. The local oscillator is
        calculated as follows.

        $$
        \Delta f(t) = \Delta f + \frac{\Delta^2 f}{\Delta t} t
        $$

        $$
        \theta(t) = 2 \pi \int_0^t \Delta f(\tau)\,d\tau + \phi
        = 2 \pi \left(\Delta f t + \frac{1}{2} \frac{\Delta^2 f}{\Delta t} t^2\right) + \phi
        $$

        $$
        \text{lo}[n] = e^{j\theta(n/f_s)}
        $$

        $$
        y[n] = x[n] \cdot \text{lo}[n]
        $$

    Examples:
        Create a reference signal with a constant frequency of 1 cycle per 100 samples.

        .. ipython:: python

            x = sdr.sinusoid(100, freq=1 / 100)

        Add a frequency offset of 1 cycle per 100 samples (the length of the signal). Notice that the signal now
        rotates through 2 cycles instead of 1.

        .. ipython:: python

            freq = 1 / 100
            y = sdr.frequency_offset(x, freq)

            @savefig sdr_frequency_offset_1.svg
            plt.figure(); \
            sdr.plot.time_domain(np.unwrap(np.angle(x)) / (2 * np.pi), label="$x[n]$"); \
            sdr.plot.time_domain(np.unwrap(np.angle(y)) / (2 * np.pi), label="$y[n]$"); \
            plt.ylabel("Absolute phase (cycles)"); \
            plt.title("Constant frequency offset (linear phase)");

        Add a frequency rate of change of 2 cycles per 100^2 samples. Notice that the signal now rotates through
        4 cycles instead of 2.

        .. ipython:: python

            freq_rate = 2 / 100**2
            y = sdr.frequency_offset(x, freq, freq_rate)

            @savefig sdr_frequency_offset_2.svg
            plt.figure(); \
            sdr.plot.time_domain(np.unwrap(np.angle(x)) / (2 * np.pi), label="$x[n]$"); \
            sdr.plot.time_domain(np.unwrap(np.angle(y)) / (2 * np.pi), label="$y[n]$"); \
            plt.ylabel("Absolute phase (cycles)"); \
            plt.title("Linear frequency offset (quadratic phase)");

    Group:
        simulation-impairments
    """
    x = verify_arraylike(x, complex=True, ndim=1)
    offset = verify_arraylike(offset, float=True, atleast_1d=True, sizes=[1, x.size])
    verify_scalar(offset_rate, float=True)
    verify_scalar(phase, float=True)
    verify_scalar(sample_rate, float=True, positive=True)

    t = np.arange(0, x.size) / sample_rate  # Time vector in seconds
    phase_rad = 2 * np.pi * (offset * t + 0.5 * offset_rate * t**2) + np.deg2rad(phase)
    lo = np.exp(1j * phase_rad)  # Local oscillator
    y = x * lo  # Apply frequency offset

    return convert_output(y)


@export
def clock_error(
    x: npt.ArrayLike,
    error: npt.ArrayLike,
    error_rate: float = 0.0,
    center_freq: float | None = None,
    sample_rate: float | None = None,
) -> npt.NDArray:
    r"""
    Applies a clock error to the time-domain signal $x[n]$.

    This clock error could be caused by transmitter clock error, receiver clock error, or Doppler effects.

    Arguments:
        x: The time-domain signal $x[n]$ to which the clock error is applied.
        error: The scalar fractional clock error $\epsilon$, which is unitless, with 0 representing no clock error.
            For example, 1e-6 represents 1 ppm of clock error.

            The fractional clock error can be calculated from a transmitter frequency offset $\Delta f = f_{c,\text{new}} - f_c$
            and carrier frequency $f_c$ as $\epsilon = \Delta f / f_c$. For example, a 1 kHz transmitter frequency
            error applied to a signal with a 1 GHz carrier frequency is 1e-6 or 1 ppm.

            The fractional clock error can also be calculated from transmitter sample rate offset
            $\Delta f_s = f_{s,\text{new}} - f_s$ and sample rate $f_s$ as $\epsilon = \Delta f_s / f_s$.
            For example, a 10 S/s transmitter sample rate offset applied to a signal with a 10 MS/s sample rate
            is 1e-6 or 1 ppm.

            The fractional clock error can also be calculated from relative velocity $\Delta v$ and speed of light
            $c$ as $\epsilon = \Delta v / c$. For example, a 60 mph (or 26.82 m/s) relative velocity between the
            transmitter and receiver (they are moving toward each other) is 8.946e-8 or 8.9 ppb.

            .. note::

                - For positive transmitter clock error $\epsilon$, pass $\epsilon$ for error.
                - For positive relative velocity $\Delta v$ between the transmitter and receiver (they are moving
                  toward each other), pass $\Delta v / c$ for error.
                - For positive receiver clock error $\epsilon$, pass $-\epsilon / (1 + \epsilon)$
                  for error. This is because the error effect in this function is applied to the transmitted signal.

        error_rate: The clock error $\Delta \epsilon / \Delta t$ in 1/s.
        center_freq: The center frequency $f_c$ of the complex baseband signal in Hz. If $x[n]$ is complex,
            this must be provided.

            .. note::

                For complex baseband signals, the timing resampling shifts the baseband frequency content, while
                `center_freq` is used to apply the additional carrier-derived frequency shift. Therefore, a tone at
                baseband frequency $f_b$ experiences an approximate total frequency shift of $\epsilon(f_c + f_b)$.

        sample_rate: The sample rate $f_s$ in samples/s. If $x[n]$ is complex, this must be provided.

    Returns:
        The signal $x[n]$ with clock error applied.

    Examples:
        This example demonstrates the effect of clock error on a real passband signal. The signal has a carrier
        frequency of 100 kHz. A frequency offset of 20 kHz is desired, corresponding to a clock error of 0.2.
        The clock error is added to the transmitter, and then removed at the receiver. Notice that the transmitted
        signal is compressed in time and shifted in frequency. Also notice that the corrected received signal
        matches the original.

        .. ipython:: python

            sample_rate = 2e6; \
            freq = 100e3; \
            duration = 1000e-6; \
            x = sdr.sinusoid(duration, freq, sample_rate=sample_rate, complex=False)

            freq_offset = 20e3; \
            error = freq_offset / freq; \
            print("Clock error:", error); \
            y = sdr.clock_error(x, error)

            error = -error / (1 + error); \
            print("Clock error:", error); \
            z = sdr.clock_error(y, error)

            @savefig sdr_clock_error_1.svg
            plt.figure(); \
            sdr.plot.time_domain(x - 0, sample_rate=sample_rate, label="No clock error"); \
            sdr.plot.time_domain(y - 3, sample_rate=sample_rate, label="Added Tx clock error"); \
            sdr.plot.time_domain(z - 6, sample_rate=sample_rate, label="Removed Tx clock error"); \
            plt.legend(loc="lower left"); \
            plt.title("Real passband signals with and without clock error");

            @savefig sdr_clock_error_2.svg
            plt.figure(); \
            sdr.plot.dtft(x, sample_rate=sample_rate, label="No clock error"); \
            sdr.plot.dtft(y, sample_rate=sample_rate, label="Added Tx clock error"); \
            sdr.plot.dtft(z, sample_rate=sample_rate, label="Removed Tx clock error"); \
            plt.axvline(freq, color="k", linestyle="--"); \
            plt.axvline(freq + freq_offset, color="k", linestyle="--"); \
            plt.xlim(80e3, 140e3);

        This example demonstrates the effect of clock error on a complex baseband signal. The signal has a carrier
        frequency of 1 MHz and sample rate of 2 MS/s. A frequency offset of 100 kHz is desired, corresponding to a
        clock error of ~0.1. The clock error is added to the transmitter, and then removed at the receiver. Notice that
        the transmitted signal is compressed in time and shifted in frequency. Also notice that the corrected received
        signal matches the original.

        .. ipython:: python

            sample_rate = 2e6; \
            center_freq = 1e6; \
            freq = 10e3; \
            duration = 1000e-6; \
            x = sdr.sinusoid(duration, freq, sample_rate=sample_rate)

            freq_offset = 100e3; \
            error = freq_offset / (center_freq + freq); \
            print("Clock error:", error); \
            y = sdr.clock_error(x, error, 0, center_freq, sample_rate=sample_rate)

            error = -error / (1 + error); \
            print("Clock error:", error); \
            z = sdr.clock_error(y, error, 0, center_freq, sample_rate=sample_rate)

            @savefig sdr_clock_error_3.svg
            plt.figure(); \
            sdr.plot.time_domain(x - 0 - 0j, sample_rate=sample_rate, label="No clock error"); \
            sdr.plot.time_domain(y - 3 - 3j, sample_rate=sample_rate, label="Added Tx clock error"); \
            sdr.plot.time_domain(z - 6 - 6j, sample_rate=sample_rate, label="Removed Tx clock error"); \
            plt.legend(loc="lower left"); \
            plt.title("Complex baseband signals with and without clock error");

            @savefig sdr_clock_error_4.svg
            plt.figure(); \
            sdr.plot.dtft(x, sample_rate=sample_rate, label="No clock error"); \
            sdr.plot.dtft(y, sample_rate=sample_rate, label="Added Tx clock error"); \
            sdr.plot.dtft(z, sample_rate=sample_rate, label="Removed Tx clock error"); \
            plt.axvline(freq, color="k", linestyle="--"); \
            plt.axvline(freq + freq_offset, color="k", linestyle="--"); \
            plt.xlim(-20e3, 120e3);

    Group:
        simulation-impairments
    """
    x = verify_arraylike(x, complex=True, ndim=1)
    error = verify_scalar(error, float=True)
    verify_scalar(error_rate, float=True)

    # Apply the timing effect of the clock error using resampling. A positive error means the transmitted clock is
    # faster by a factor of 1 + error, so the observed waveform is compressed in time. The resampling rate needed to
    # create that effect is 1 / (1 + error), because FarrowResampler evaluates y[k] = x[k / rate].
    #
    # Since sample_rate_offset() uses rate(t) = 1 + offset + offset_rate*t when sample_rate=1, convert the clock error
    # to an equivalent normalized sample-rate offset.
    sr_offset = 1 / (1 + error) - 1  # Normalized samples/s
    sr_offset_rate = -error_rate / (1 + error) ** 2  # Normalized samples/s^2, linearized about t = 0
    y = sample_rate_offset(x, sr_offset, sr_offset_rate)

    if np.issubdtype(x.dtype, np.floating):
        verify_not_specified(center_freq)

        # The carrier frequency was already shifted by the time compression
        z = y
    else:
        verify_scalar(sample_rate, float=True, positive=True)
        verify_scalar(center_freq, float=True, positive=True)

        # For complex baseband, the timing resampling shifts the baseband frequency component by error * f_bb.
        # The absolute RF carrier is not present in x[n], so apply the additional carrier-derived shift error * f_c.
        freq_offset = error * center_freq  # Hz
        freq_offset_rate = error_rate * center_freq  # Hz/s
        z = frequency_offset(y, freq_offset, freq_offset_rate, sample_rate=sample_rate)

    return convert_output(z)
