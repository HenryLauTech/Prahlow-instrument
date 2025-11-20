import numpy as np
import sounddevice as sd
from pynput import mouse, keyboard
from threading import Lock
import time

# ===== CONFIG =====
fs = 44100
amp = 0.25
blocksize = 512

# Input mode: "mouse" or "strip"
input_mode = "mouse"

# Frequency range controlled by input (C4 → C6 by default)
min_freq = 220   # A3
max_freq = 1174.66   # D6

# Reverb parameters
reverb_mix = 0.4
reverb_decay = 0.6

# Warble (vibrato) parameters
warble_rate = 7.0
warble_depth = 0.012

# ===== STATE =====
current_freq = 0.0
current_volume = amp
playing = False
phase = 0.0
_lock = Lock()

# Envelope state
release_time = 0.1
release_samples = int(fs * release_time)
release_countdown = 0
current_amp = 0.0
target_amp = 0.0

# Reverb state
delay_times = [0.0297, 0.0371, 0.0411]
delay_buffers = [np.zeros(int(fs * d)) for d in delay_times]
delay_indices = [0 for _ in delay_times]

# Get screen size for scaling (only used in mouse mode)
try:
    import tkinter as tk
    root = tk.Tk()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    root.destroy()
except Exception:
    screen_width = 1920
    screen_height = 1080

# Mouse button state
mouse_down = False


# Force mouse down always if set to true (for testing without clicking)
AlwaysMouseDown = True


def freq_to_note_name(freq):
    """Approximate note name from frequency."""
    A4 = 440.0
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F',
                  'F#', 'G', 'G#', 'A', 'A#', 'B']
    half_steps = round(12 * np.log2(freq / A4))
    note_index = (half_steps + 9) % 12  # A4 = index 9
    octave = 4 + (half_steps + 9) // 12
    return f"{note_names[note_index]}{octave}"


def Sine_wave(hz: float, vol: float):
    """Start playing a sine tone at frequency hz (Hz) and volume (0–amp)."""
    global current_freq, playing, target_amp, current_amp, current_volume
    with _lock:
        current_freq = float(hz)
        current_volume = vol
        playing = True
        target_amp = vol
        current_amp = vol


def stop_sine():
    """Fade out instead of instantly stopping."""
    global release_countdown, target_amp
    with _lock:
        target_amp = 0.0
        release_countdown = release_samples


# ===== AUDIO CALLBACK =====
def callback(outdata, frames, timeinfo, status):
    if AlwaysMouseDown==True:
        global mouse_down
        mouse_down=True
    global phase, delay_buffers, delay_indices
    global current_amp, target_amp, release_countdown, playing, current_volume
    with _lock:
        freq = current_freq
        is_playing = playing

    t = np.arange(frames) / fs

    if (is_playing or release_countdown > 0) and freq > 0.0:
        warble = 1.0 + warble_depth * np.sin(2 * np.pi * warble_rate * (t + phase))
        inst = phase + 2.0 * np.pi * freq * np.cumsum(warble) / fs
        raw = np.sin(inst).astype(np.float32)

        if release_countdown > 0:
            fade = np.linspace(current_amp, target_amp, frames, endpoint=False)
            current_amp = fade[-1]
            release_countdown = max(0, release_countdown - frames)
            if release_countdown == 0 and target_amp == 0.0:
                playing = False
        else:
            fade = np.full(frames, current_amp, dtype=np.float32)

        dry = raw * fade
        phase = inst[-1] % (2.0 * np.pi)
    else:
        dry = np.zeros(frames, dtype=np.float32)

    wet = np.zeros(frames, dtype=np.float32)
    for i, (buf, idx) in enumerate(zip(delay_buffers, delay_indices)):
        for n in range(frames):
            delayed = buf[idx]
            x = dry[n] + delayed * reverb_decay
            wet[n] += delayed
            buf[idx] = x
            idx = (idx + 1) % len(buf)
        delay_indices[i] = idx

    wet /= len(delay_buffers)
    block = (1.0 - reverb_mix) * dry + reverb_mix * wet

    outdata[:, 0] = block
    outdata[:, 1] = block


# ===== STRIP INPUT (stub) =====
def read_strip_value():
    """
    Replace this with your hardware input.
    Should return a value in [0.0, 1.0].
    For now, it just sweeps left to right slowly.
    """
    t = time.time() % 5.0  # loop every 5 seconds
    return t / 5.0


# ===== MOUSE HANDLING =====
def on_move(x, y):
    if input_mode != "mouse":
        return
    global current_freq, current_volume
    if mouse_down:
        ratio_x = np.clip(x / screen_width, 0.0, 1.0)
        hz = min_freq + ratio_x * (max_freq - min_freq)

        ratio_y = 1.0 - np.clip(y / screen_height, 0.0, 1.0)
        vol = ratio_y * amp

        Sine_wave(hz, vol)
        note_name = freq_to_note_name(hz)
        print(f"Note: {note_name:3s} | Freq: {hz:7.2f} Hz | Vol: {vol/amp*100:5.1f}%   ", end="\r")


def on_click(x, y, button, pressed):
    if input_mode != "mouse":
        return
    global mouse_down
    if button == mouse.Button.left: #change from right to left click here!!!!
        mouse_down = pressed
        if pressed:
            ratio_x = np.clip(x / screen_width, 0.0, 1.0)
            hz = min_freq + ratio_x * (max_freq - min_freq)
            ratio_y = 1.0 - np.clip(y / screen_height, 0.0, 1.0)
            vol = ratio_y * amp
            Sine_wave(hz, vol)
        else:
            stop_sine()


# ===== KEY HANDLING (ESC to quit) =====
def on_press(key):
    if key == keyboard.Key.esc:
        print("\nExiting...")
        stop_sine()
        stream.stop()
        stream.close()
        return False


# ===== RUN =====
if __name__ == "__main__":
    stream = sd.OutputStream(channels=2, callback=callback,
                             samplerate=fs, blocksize=blocksize, dtype='float32')
    stream.start()

    print(f"Running in {input_mode.upper()} mode. Press ESC to quit.")
    print("          |D5         |E5    |F5            |G5             |A5                |B5       |C6                  |D6")

    if input_mode == "mouse":
        from pynput import mouse as pynput_mouse
        with pynput_mouse.Listener(on_move=on_move, on_click=on_click) as m_listener, \
             keyboard.Listener(on_press=on_press) as k_listener:
            m_listener.join()
            k_listener.join()

    elif input_mode == "strip":
        try:
            while True:
                value = read_strip_value()
                value = np.clip(value, 0.0, 1.0)
                hz = min_freq + value * (max_freq - min_freq)
                vol = amp  # could also map strip pressure → vol if available
                Sine_wave(hz, vol)
                note_name = freq_to_note_name(hz)
                print(f"Note: {note_name:3s} | Freq: {hz:7.2f} Hz | Vol: {vol/amp*100:5.1f}%   ", end="\r")
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass

    stream.stop()
    stream.close()
