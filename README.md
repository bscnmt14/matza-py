<<<<<<< HEAD
# matza-py
DSP related python functions
=======
# dsp-lib

A Python library for Digital Signal Processing (DSP).  
Includes utilities for signal generation, Fourier transforms, convolution, and filter design.

## Installation
```bash
pip install matza-py
```

## Usage
```python
import matza-py as dsp

signal, t = dsp.sine_gen(f0=5, cycles=3, points_per=100, amplitude=1, plot=True)
```

## Features
- Signal generation (`pulse_gen`, `sine_gen`, `wave_gen`)
- Convolution (`lin_conv`)
- Fourier transforms (`dft`, `idft`, `dtft`, `dft_fft`)
- Filtering (Kaiser window, etc.)
- Pole-zero maps
>>>>>>> 0e5314b (Initial commit)
