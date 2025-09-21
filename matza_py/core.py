#Used libraries:
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as sig
import sympy as sp

#################################################################################################
######################################--Signal Generation--######################################
#################################################################################################

################--Function declaration--################
def pulse_gen(amplitude, length, delay = 0,  plot = False):
    """
    Generate a discrete pulse signal.

    Parameters
    ----------
    amplitude : float
        Value of the pulse amplitude.
    length : int
        Number of samples in the pulse.
    delay : int, optional
        Starting index of the pulse (default 0).
    plot : bool, optional
        If True, plots the generated pulse.

    Returns
    -------
    pulse : ndarray
        The generated pulse signal.
    time_axis : ndarray
        The time axis corresponding to the pulse.
    """

    time_axis = np.arange(delay, length+delay)

    pulse = np.full_like(time_axis, amplitude, dtype=float)


    if plot:
        plt.vlines(time_axis, 0, pulse, colors="C0", linewidth=1.9)
        plt.plot(time_axis, pulse, "o", color="C0", markersize=5)
        plt.axhline(0, color="k", linewidth=0.8)
        plt.title(f"f[n] - discrete pulse (amplitude={amplitude})")
        plt.xlabel("n - time [samples]")
        plt.ylabel("Amplitude")
        plt.xlim(delay - 1, length + delay)
        plt.grid(True)
        plt.show()

    return pulse, time_axis
################--Function declaration--################

################--Function declaration--################
def sine_gen(f0, cycles, points_per, amplitude=1, phase=0, plot = False):
    """
    Generate a sine wave with user-defined parameters.

    Parameters
    ----------
    f0 : float
        Frequency of the sine wave (Hz).
    cycles : int
        Number of cycles to generate.
    points_per : int
        Number of samples per cycle.
    amplitude : float, optional
        Amplitude of the sine wave (default 1.0).
    phase : float, optional
        Phase shift in radians (default 0.0).
    plot : bool, optional
        If True, plots the generated sine wave.

    Returns
    -------
    signal : ndarray
        The generated sine wave samples.
    time_axis : ndarray
        The corresponding time axis.
    """

    total_points = cycles * points_per  # The total points on the graph
    total_time = cycles / f0  # The total time duration of the signal
    fs = f0 * points_per #The sampling rate needed to produce the signal
    dt = 1 / fs  # Sampling time interval

    #Defining the time axis to be at length of the total run time and with time interval dt between each time point.
    time_axis = np.linspace(0, total_time, total_points, endpoint=False)

    #producing the sine wave:
    w0 = 2 * np.pi * f0
    signal = amplitude * np.sin(w0 * time_axis + phase)

    # Plotting the sine wave:
    if plot:
        plt.plot(time_axis, signal)
        expr = f"{amplitude:.2f}*sin(2π{f0}*n + {phase:.2f})"
        plt.title(f"{expr}\n{cycles} cycles, {points_per} points/cycle → {total_points} samples")
        plt.xlabel("n - time [s]")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return signal, time_axis
################--Function declaration--################

##############--Function declaration--################
def wave_gen(f0, cycles, points_per=100, shape="sine", amplitude=1.0, phase=0.0, plot=False):
    """
    Generate a sinusoidal wave (sine, cosine, or complex exponential).

    Parameters
    ----------
    f0 : float
        Frequency of the wave (Hz).
    cycles : int
        Number of cycles to generate.
    points_per : int, optional
        Number of samples per cycle (default 100).
    shape : {"sine", "cos", "cosine", "complex"}, optional
        Type of wave to generate (default "sine").
    amplitude : float, optional
        Amplitude of the wave (default 1.0).
    phase : float, optional
        Phase shift in radians (default 0.0).
    plot : bool, optional
        If True, plots the generated wave.

    Returns
    -------
    signal : ndarray
        The generated waveform.
    time_axis : ndarray
        The corresponding time axis.
    """


    total_points = cycles * points_per  # The total points on the graph
    total_time = cycles / f0  # The total time duration of the signal
    fs = f0 * points_per  # The sampling rate needed to produce the signal
    dt = 1 / fs  # Sampling time interval
    rad = phase * np.pi / 180 # Converting degrees to radians

    time_axis = np.linspace(0, total_time, total_points, endpoint=False)
    w0 = 2 * np.pi * f0

    # Use Euler’s formula and pick real or imag part
    shape_map = {
        "sine": np.imag,
        "cos": np.real,
        "cosine": np.real,
    }

    if shape.lower() not in shape_map:
        raise ValueError('shape must be "sine", "cos" or "cosine"')

    extractor = shape_map[shape.lower()]
    signal = amplitude * extractor(np.exp(1j * (w0 * time_axis - rad)))

    if plot:
        plt.figure(figsize=(10, 4))
        plt.plot(time_axis, signal)

        # Expression for title
        freq_expr = f"2π{f0}·n"
        phase_expr = f" + {phase:.2f}" if phase != 0 else ""
        base_expr = f"{shape.lower()}({freq_expr}{phase_expr})"
        expr = f"{amplitude:.2f}·{base_expr}" if amplitude != 1 else base_expr

        plt.title(f"{expr} — {cycles} cycles, {points_per} points/cycle → {total_points} samples")
        plt.xlabel("n - time [s]")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return signal, time_axis
################--Function declaration--################

#################################################################################################
#########################################--Convolution--#########################################
#################################################################################################

################--Function declaration--################
def lin_conv(s1, time1, s2, time2, plot = False):
    """
    Compute the linear convolution of two discrete signals.

    Parameters
    ----------
    s1, s2 : array_like
       Input sequences.
    time1, time2 : array_like
       Time axes of the input sequences.
    plot : bool, optional
       If True, plots the convolution result.

    Returns
    -------
    conv : ndarray
       The convolution result.
    n : ndarray
       The corresponding time axis.
    """


    #Length of the convolution
    l = len(s1)+len(s2)-1

    n = np.arange(time1[0]+time2[0], time1[-1]+time2[-1]+1, 1)

    conv = np.zeros_like(n, dtype=int)


    #Checking which of the two sequences is longer
    if len(s1) >= len(s2):
        print("First sequence is longer or they are both the same length")

        rows = len(s2)
        cols = len(s1)

        #Initializing the NxL matrix
        g = np.zeros((rows, l))

        #Filling the matrix, where every row has a zero in its index number
        for i in range(rows):
            for j in range(cols):
                g[i, j + i] = s1[j] * s2[i]


    #Second case
    else:
        print("Second sequence is longer")

        rows = len(s1)
        cols = len(s2)

        g = np.zeros((rows, l))

        #The main difference here is that with every iteration of the nested loop we run on the second(longer) sequence
        #whereas before we ran on the first sequence
        for i in range(rows):
            for j in range(cols):
                g[i, j + i] = s2[j] * s1[i]


    for j in range(0, len(n)):
         for i in range(rows):
            conv[j] = conv[j] + g[i, j]


    #Plotting the convolution:
    if plot:
        plt.figure(figsize=(10, 4))
        plt.vlines(n, 0, conv, colors="C0", linewidth=1)  # vertical stems
        plt.plot(n, conv, "o", color="C0", markersize=5)  # markers
        plt.axhline(0, color="k", linewidth=0.8)  # baseline
        plt.xlabel("n")
        plt.ylabel("Magnitude")
        plt.title("Linear Convolution")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return conv, n
################--Function declaration--################

#################################################################################################
######################################--Fourier Transform--######################################
#################################################################################################

################--Function declaration--################
def dtft(f_n ,res=200, centre = np.pi,  plot = False):
    """
    Compute the Discrete-Time Fourier Transform (DTFT) of a discrete-time signal.

    Parameters
    ----------
    f_n : array_like
        Input time-domain signal.
    res : int, optional
        Number of frequency samples (default 200).
    centre : float, optional
        Centre of frequency axis: np.pi for [0, 2π], -np.pi for [-π, π].
    plot : bool, optional
        If True, plots the magnitude of the DTFT.

    Returns
    -------
    f_w : ndarray
        DTFT of the input signal (complex values).
    frequency : ndarray
        Frequency axis (rad/sample).
    """

    n = len(f_n)

    if centre == np.pi:
        frequency = np.linspace(0, 2 * np.pi, res)
        xi = np.linspace(0, 2 * np.pi, 9)  # 0, π/4, π/2, ..., 2π
        x_labels = ['0', 'π/4', 'π/2', '3π/4', 'π', '5π/4', '3π/2', '7π/4', '2π']

    else:
        frequency = np.linspace(-np.pi, np.pi, res)
        xi = np.linspace(-np.pi, np.pi, 9)  # -π, -3π/4, ..., π
        x_labels = ['-π', '-3π/4', '-π/2', '-π/4', '0', 'π/4', 'π/2', '3π/4', 'π']


    # Calculating the DTFT:
    f_w = np.zeros_like(frequency, dtype=complex)

    for i in range(res):
        for j in range(n):
            f_w[i] = f_w[i] + f_n[j] * np.exp(-1j * j * frequency[i])


    # Plotting the graph:
    plt.figure(figsize=(10, 4))

    if res < 75:
        plt.stem(frequency, np.abs(f_w), basefmt="k", use_line_collection=True)
        plt.title(f"DTFT magnitude with {res} samples (low resolution)")

    else:
        plt.plot(frequency, np.abs(f_w))
        plt.title(f"DTFT magnitude with {res} samples (high resolution)")


    plt.xlabel('Ω - normalized frequency [rad/smp]')
    plt.ylabel('Magnitude')
    plt.xticks(xi, x_labels)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return f_w, frequency
################--Function declaration--################

################--Function declaration--################
def dft(signal, time_axis, res = 0, plot = False):

    x = signal
    N = len(x)

    if res == 0:
        res = N

    elif res < N:
        print ('Error - cannot compute dft with small resolution')
        return 0


    M = res - N

    #Frequency resolution
    Omega = 2 * np.pi/(N+M)

    W = np.exp(-1j*Omega)

    frequency = np.linspace(0, 2 * np.pi, num = res)

    X = np.zeros_like(frequency, dtype=complex)

    for r in range(res):
        for n in range(N):
            X[r] += x[n]*W**(r*time_axis[n])

    if plot:
        plt.stem(frequency, np.abs(X))
        plt.xlabel('n - frequency [Hz]')
        plt.ylabel('Magnitude')
        plt.title('Discrete Fourier Transform')
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return X
################--Function declaration--################

################--Function declaration--################
def idft(signal, time_axis, res = 0, plot = False):

    N = len(time_axis)

    if res == 0:
        res = N

    if res < N:
        print ('Error - cannot compute dft with small resolution')
        return None

    M = res - N

    X = np.pad(signal, (0, M), mode='constant')

    #Frequency resolution
    Omega = 2 * np.pi/(N+M)
    W = np.exp(1j*Omega)

    x = np.zeros(res, dtype=complex)

    print(len(x))

    for n in range(res):
        for r in range(N):
            x[n] += X[r]*W**(r*time_axis[n])

    x /= N

    if plot:
        plt.stem(time_axis, np.real(x))
        plt.xlabel('n - time [sec]')
        plt.ylabel('Magnitude')
        plt.title('Inverse Discrete Fourier Transform')
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return x
################--Function declaration--################

################--Function declaration--################
def dft_z(F_z, res):

    Ω = frequency = np.linspace(0, 2 * np.pi, res)

    z_eval = np.exp(1j * Ω)

    # symbolic variable
    z_sym = sp.Symbol('z')
    F_num = sp.lambdify(z_sym, F_z, 'numpy')

    H = F_num(z_eval)

    x = ['0', 'π/4', 'π/2', '3π/4', 'π', '5π/4', '3π/2', '7π/4', '2π']

    xi = np.linspace(0, 2*np.pi, len(x))

    plt.plot(frequency, np.abs(H))
    plt.title('Frequency resopnse')

    plt.xlabel('Ω - normalized frequency [rad/smp]')
    plt.ylabel('Magnitude')

    plt.xticks(xi, x)
    plt.tight_layout()

    plt.grid(True)
    plt.show()
################--Function declaration--################

################--Function declaration--################
def signal_frequency_fft(signal, time_interval):
#Finds the frequency of a signal using FFT (This will be useful when sampling).
#Returns the frequency.

    signal_fft = np.fft.fft(signal)
    signal_spectrum = np.fft.fftfreq(len(signal), d = time_interval)

    # Next we will isolate the positive values of the spectrum:
    positive_spectrum = signal_spectrum > 0
    signal_spectrum = signal_spectrum[positive_spectrum]
    magnitude_spectrum = np.abs(signal_fft[positive_spectrum])
    signal_frequency = signal_spectrum[np.argmax(magnitude_spectrum)]

    return signal_frequency
################--Function declaration--################

################--Function declaration--################
def sample_signal(signal, time, sampling_rate, plot = False):
#samples a sine wave by a desired sampling frequency and plots the sampled signal graph.
#Returns the sampled sine wave, its time axis and the sampled signal frequency.


    #Finding parameters of the input signal: Its duration and frequency:
    signal_duration = time[-1] - time[0] + (time[1] - time[0]) #Calculating the input signal's time duration
    dt = time[1] - time[0] #Input signal time interval

    #To find the frequency of the input signal we use FFT:
    signal_frequency = int(signal_frequency_fft(signal, dt))

    #Calculating useful parameters with the sampling rate: Sampling resolution(number of points)
    #and sampling time interval(distance between each point in time)

    sampled_signal_res = signal_duration*sampling_rate #From that we can find the number of point we'll need for the sampled signal
    sampling_interval = 1 / sampling_rate  # The time interval at which we sample the input signal

    time_axis = np.arange(0, signal_duration, sampling_interval)

    w0 = 2 * np.pi * signal_frequency

    sampled_signal = np.sin(w0 * time_axis)

    sampled_signal_frequency = signal_frequency_fft(sampled_signal, time_axis[1] - time_axis[0])

    if plot:
        plt.plot(time_axis, sampled_signal)
        plt.xlabel('n - time [seconds]')
        plt.ylabel('Amplitude')
        plt.title('sin(2pi%d*n) - sampled at frequency of %d Hz - %d points total' %(signal_frequency, sampling_rate, sampled_signal_res))
        plt.grid(True)
        plt.show()

    return sampled_signal ,time_axis, sampled_signal_frequency
################--Function declaration--################

################--Function declaration--################
def dft_fft(signal, time, plot=False):
    # Calculated the DFT of a signal using FFT (for faster computation), then plots it.

    # Finding parameters of the input signal: Its duration and frequency:
    signal_duration = time[-1] - time[0] + (time[1] - time[0])  # Calculating the input signal's time duration
    dt = time[1] - time[0]  # Input signal time interval

    total_points = len(signal)
    signal_frequency = signal_frequency_fft(signal, dt)
    sampling_frequency = total_points / signal_duration

    print('sampling frequency', sampling_frequency)

    # Calculation the DFT using the FFT algorithm
    normalized_dft = np.fft.fft(signal) / (total_points / 2)
    signal_dft = 20 * np.log10(np.abs(normalized_dft))
    frequency_axis = np.linspace(0, sampling_frequency, total_points)

    if plot:
        plt.plot(frequency_axis, signal_dft)
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('Magnitude [dB]')
        plt.title('Frequency spectrum of the signal')
        plt.grid(True)
        plt.show()
################--Function declaration--################

#################################################################################################
###########################################--Filters--###########################################
#################################################################################################

################--Function declaration--################
def kaiser_window(filter_type, cutoff_frequency, pass_frequency, stop_frequency, delta):
    #Calculate the range betwen band-pass and band-stop
    delta_frequency = stop_frequency - pass_frequency

    A = -20*np.log10(delta)

    if A>50:
        beta = 0.1102*(A-8.7)

    elif 21<=A<=50:
        beta = 0.5842*((A-21)**0.4)+0.07886*(A-21)

    else:
        beta = 0


    N = int(np.ceil((A-8)/(2.285*delta_frequency)))

    if ((N - 1) % 2)==0 and (filter_type == 'HPF' or filter_type == 'BSF'):
        N+=1

    order = N - 1

    M = N / 2

    hd = np.zeros(N)


    if filter_type == 'LPF':
        for i in range(N):
            if i == M:
                hd[i] = cutoff_frequency / np.pi

            else:
                hd[i] = np.sin(cutoff_frequency * (i - M)) / (np.pi * (i - M))

    if filter_type == 'HPF':

        for i in range(N):
            if i == M:
                hd[i] = 1-(cutoff_frequency / np.pi)

            else:
                hd[i] = -np.sin(cutoff_frequency * (i - M)) / (np.pi * (i - M))


    if filter_type == 'BPF':
        for i in range(N):
            if i == M:
                hd[i] = (delta_frequency / np.pi)

            else:
                hd[i] = (np.sin(stop_frequency * (i - M))-np.sin(pass_frequency * (i - M))) / (np.pi * (i - M))


    if filter_type == 'BSF':

        for i in range(N):
            if i == M:
                hd[i] = 1-(delta_frequency / np.pi)

            else:
                hd[i] = (np.sin(pass_frequency * (i - M))-np.sin(stop_frequency * (i - M))) / (np.pi * (i - M))


    w = np.zeros(N)
    for i in range(N):

        w[i] = (np.i0(beta*np.sqrt(1-((i-M)/M)**2)))/(np.i0(beta))


    h = hd*w

    H, frequency_axis = dtft(h, 1000)

    xi = np.linspace(0, 2 * np.pi, 9)  # 0, π/4, π/2, ..., 2π
    x_labels = ['0', 'π/4', 'π/2', '3π/4', 'π', '5π/4', '3π/2', '7π/4', '2π']

    # x = ['0', 'π/4', 'π/2', '3π/4', 'π']
    # xi = np.zeros(len(x))
    # for i in range(len(x)):
    #     xi[i] = np.pi * i / 4

    plt.plot(frequency_axis, 20*np.log10(np.abs(H)))
    plt.xlabel('Ω - normalized frequency [rad/smp]')
    plt.ylabel('Magnitude')
    plt.title("%s - Kaiser window - order %d" % (filter_type, order))
    plt.xticks(xi, x_labels)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print("A = ", A)
    print("beta = ", beta)
    print("N = ", N)

    return h

################--Function declaration--################

################--Function declaration--################
def filter_window():
    print('Filtering window')
################--Function declaration--################

#################################################################################################
###########################################--Plotting--##########################################
#################################################################################################

################--Function declaration--################
def zp_map(num, den):
    z = sp.Symbol('z')

    # --- Handle case where num/den are symbolic expressions ---
    if not isinstance(num, (list, np.ndarray)):
        num = sp.expand(num)
        num = sp.Poly(num, z).all_coeffs()
        num = [complex(c) for c in num]  # make sure they are numbers

    if not isinstance(den, (list, np.ndarray)):
        den = sp.expand(den)
        den = sp.Poly(den, z).all_coeffs()
        den = [complex(c) for c in den]

    # Convert to numpy arrays
    num = np.array(num, dtype=np.complex128)
    den = np.array(den, dtype=np.complex128)

    # Get poles and zeros
    z_roots, p_roots, k = sig.tf2zpk(num, den)

    # Define unit circle
    theta = np.linspace(0, 2 * np.pi, 300)
    plt.plot(np.cos(theta), np.sin(theta), 'k-', alpha=0.5)

    # Function to group points with tolerance and count multiplicity
    def group_points(points, tol=1e-6):
        grouped = {}
        for pt in points:
            key = (np.round(np.real(pt)/tol)*tol, np.round(np.imag(pt)/tol)*tol)
            grouped[key] = grouped.get(key, 0) + 1
        return grouped

    zeros_grouped = group_points(z_roots)
    poles_grouped = group_points(p_roots)

    # Plot zeros
    for (x, y), count in zeros_grouped.items():
        plt.scatter(x, y, marker='o', facecolors='none', edgecolors='b', s=100)
        if count > 1:
            plt.text(x, y+0.05, f"×{count}", color='b', ha='center')

    # Plot poles
    for (x, y), count in poles_grouped.items():
        plt.scatter(x, y, marker='x', color='r', s=100)
        if count > 1:
            plt.text(x, y+0.05, f"×{count}", color='r', ha='center')

    # Annotate conjugates
    def annotate_conjugates(points, color):
        used = set()
        for i, pt in enumerate(points):
            if i in used:
                continue
            conj_pt = np.conj(pt)
            for j, other in enumerate(points):
                if j != i and np.allclose(conj_pt, other, atol=1e-6):
                    used.add(i); used.add(j)
                    x, y = np.real(pt), np.imag(pt)
                    plt.plot([x, x], [y, -y], linestyle='--', color=color, alpha=0.5)
                    break

    annotate_conjugates(z_roots, 'b')  # zeros
    annotate_conjugates(p_roots, 'r')  # poles

    # Legend and formatting
    plt.scatter([], [], marker='o', facecolors='none', edgecolors='b', s=100, label='Zeros')
    plt.scatter([], [], marker='x', color='r', s=100, label='Poles')
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(0, color='black', linewidth=0.5)
    plt.title("Pole-Zero Map in Z-plane")
    plt.xlabel("Re")
    plt.ylabel("Im")
    plt.grid()
    plt.axis("equal")
    plt.legend()
    plt.show()
################--Function declaration--################

