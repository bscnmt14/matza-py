import matza-py as dsp

def test_sine_gen_length():
    signal, t = dsp.sine_gen(5, 1, 100)
    assert len(signal) == 100
    assert len(t) == 100
