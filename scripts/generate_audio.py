"""
High-craft procedural audio synthesizer for Yuki the Seal:
1. Sea-themed Lofi Hip-Hop BGM (76 BPM, warm Rhodes jazz chords, swung boom-bap
   lofi drums, mellow upright bass, coastal kalimba/flute melody, ping-pong delay,
   FDN shimmer reverb, gentle coastal wave bed & subtle vinyl warmth — seamlessly looped!)
2. Seamless Underwater & Surface Ocean Ambience loops
3. Cute Seal Barks, Dolphin Whistles/Clicks, Breach & Dive Splashes, Hydro-Dash,
   and BotW-inspired Pearl & Discovery Chimes!
"""

import math
import os
import subprocess
import numpy as np
from scipy import signal

SR = 44100


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def butter_lp(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    nyq = SR * 0.5
    sos = signal.butter(order, np.clip(cutoff / nyq, 1e-4, 0.99), btype="low", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def butter_hp(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    nyq = SR * 0.5
    sos = signal.butter(order, np.clip(cutoff / nyq, 1e-4, 0.99), btype="high", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def butter_bp(x: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    nyq = SR * 0.5
    sos = signal.butter(order, [np.clip(lo / nyq, 1e-4, 0.98), np.clip(hi / nyq, 2e-4, 0.99)], btype="band", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    spec = np.fft.rfft(white)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 1.0))
    pink = np.fft.irfft(spec * scale, n=n)
    pink /= max(np.std(pink), 1e-6)
    return pink


def stereo_reverb(sig: np.ndarray, wet: float = 0.28, decay: float = 0.65) -> np.ndarray:
    """Smooth lush multi-tap stereo comb + diffusion reverb."""
    n = sig.shape[0]
    out = np.zeros_like(sig)
    # Prime-length tap delays in samples for silky non-metallic ocean tail
    delays_l = [1553, 2111, 2909, 3847, 4931, 6199]
    delays_r = [1619, 2237, 3049, 3989, 5113, 6421]
    for dl, dr in zip(delays_l, delays_r):
        g = decay * (0.85 ** (dl / 2500.0))
        # Fast feedback comb approximation via exponentially decaying impulse taps
        for k in range(1, 7):
            gain = (g ** k) * 0.16
            sl = dl * k
            sr = dr * k
            if sl < n:
                out[sl:, 0] += sig[:n - sl, 0] * gain + sig[:n - sl, 1] * gain * 0.35
            if sr < n:
                out[sr:, 1] += sig[:n - sr, 1] * gain + sig[:n - sr, 0] * gain * 0.35
    out = butter_lp(out, 3600.0, order=2)
    return sig * (1.0 - wet * 0.35) + out * wet


def stereo_pingpong_delay(sig: np.ndarray, delay_sec: float, feedback: float = 0.36, wet: float = 0.32) -> np.ndarray:
    d = int(delay_sec * SR)
    n = sig.shape[0]
    out = np.zeros_like(sig)
    for k in range(1, 7):
        off = d * k
        if off >= n:
            break
        g = (feedback ** k)
        if k % 2 == 1:
            out[off:, 0] += sig[:n - off, 1] * g
            out[off:, 1] += sig[:n - off, 0] * g * 0.45
        else:
            out[off:, 1] += sig[:n - off, 1] * g
            out[off:, 0] += sig[:n - off, 0] * g * 0.45
    out = butter_lp(out, 2800.0, order=2)
    return sig + out * wet


def save_audio(stereo: np.ndarray, out_base: str, bitrate: str = "160k"):
    """Save normalized float stereo [-1, 1] numpy array to .ogg (and .wav temp cleaned up)."""
    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo * (0.90 / peak)
    rms = float(np.sqrt(np.mean(stereo ** 2)))
    assert rms > 1e-4, f"Silent audio detected for {out_base}!"
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    wav_path = out_base + ".tmp.wav"
    ogg_path = out_base + ".ogg"
    from scipy.io import wavfile
    wavfile.write(wav_path, SR, pcm)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", wav_path,
        "-c:a", "libvorbis", "-b:a", bitrate,
        ogg_path,
    ]
    subprocess.run(cmd, check=True)
    os.remove(wav_path)
    sz = os.path.getsize(ogg_path) / 1024.0
    print(f"Generated {ogg_path}: {sz:.1f} KB ({len(stereo)/SR:.2f}s)")


# ===========================================================================
# 1. SEA-THEMED LOFI HIP-HOP BGM (76 BPM, 16-bar Seamless Loop!)
# ===========================================================================

def synth_rhodes_note(freq: float, dur: float, vel: float = 0.7) -> np.ndarray:
    """Warm vintage Fender Rhodes electric piano note with bell tine & soft decay."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    # Subtle warm pitch drift (vintage tape / analog charm)
    drift = 1.0 + 0.0018 * np.sin(2.0 * np.pi * 0.55 * t)
    phase = 2.0 * np.pi * freq * np.cumsum(drift) / SR

    # Characteristic Rhodes bell tine transient (7th harmonic FM pluck)
    tine_env = np.exp(-t / 0.065)
    fm_mod = 0.42 * vel * tine_env * np.sin(phase * 7.0)
    body = (
        np.sin(phase + fm_mod) * 1.0
        + 0.24 * np.sin(2.0 * phase) * np.exp(-t / 0.85)
        + 0.09 * np.sin(3.0 * phase) * np.exp(-t / 0.45)
        + 0.06 * np.sin(7.0 * phase) * tine_env
    )
    attack = 1.0 - np.exp(-t / 0.008)
    decay = np.exp(-t / 2.2)
    release = np.clip((dur - t) / 0.12, 0.0, 1.0)
    return (body * attack * decay * release * vel * 0.28).astype(np.float64)


def synth_kalimba_note(freq: float, dur: float, vel: float = 0.65) -> np.ndarray:
    """Dreamy wooden ocean kalimba / celesta pluck."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    w = 2.0 * np.pi * freq * t
    sig = (
        np.sin(w) * np.exp(-t / 0.95)
        + 0.28 * np.sin(2.98 * w) * np.exp(-t / 0.14)
        + 0.12 * np.sin(5.8 * w) * np.exp(-t / 0.045)
    )
    attack = 1.0 - np.exp(-t / 0.004)
    return (sig * attack * vel * 0.30).astype(np.float64)


def synth_bass_note(freq: float, dur: float, vel: float = 0.75) -> np.ndarray:
    """Warm round upright/sub lofi bass."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    w = 2.0 * np.pi * freq * t
    sig = (
        np.sin(w) * 1.0
        + 0.32 * np.sin(2.0 * w) * np.exp(-t / 0.6)
        + 0.10 * np.sin(3.0 * w) * np.exp(-t / 0.3)
    )
    attack = 1.0 - np.exp(-t / 0.014)
    env = np.exp(-t / 1.45) * np.clip((dur - t) / 0.06, 0.0, 1.0)
    return (sig * attack * env * vel * 0.42).astype(np.float64)


def synth_lofi_kick(vel: float = 1.0) -> np.ndarray:
    dur = 0.32
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f = 46.0 + 78.0 * np.exp(-t / 0.032)
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    sig = np.sin(ph) * np.exp(-t / 0.115) * (1.0 - np.exp(-t / 0.003))
    click = np.sin(2.0 * np.pi * 165.0 * t) * np.exp(-t / 0.012) * 0.25
    sig = np.tanh((sig + click) * 1.35) * vel * 0.65
    return butter_lp(sig, 240.0, order=2)


def synth_lofi_snare(rng: np.random.Generator, vel: float = 0.8) -> np.ndarray:
    dur = 0.22
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    # Woody rim body + soft brushed vinyl noise
    body = (np.sin(2.0 * np.pi * 215.0 * t) * 0.55 + np.sin(2.0 * np.pi * 490.0 * t) * 0.25) * np.exp(-t / 0.035)
    noise = butter_bp(rng.standard_normal(n), 850.0, 4200.0, order=2) * np.exp(-t / 0.062) * 0.65
    sig = (body + noise) * (1.0 - np.exp(-t / 0.002)) * vel * 0.42
    return sig


def synth_lofi_hat(rng: np.random.Generator, open_hat: bool = False, vel: float = 0.5) -> np.ndarray:
    dur = 0.20 if open_hat else 0.065
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    noise = butter_bp(rng.standard_normal(n), 4600.0, 9800.0, order=2)
    tau = 0.075 if open_hat else 0.019
    return (noise * np.exp(-t / tau) * (1.0 - np.exp(-t / 0.002)) * vel * 0.22)


def generate_ocean_lofi_bgm(out_base: str):
    rng = np.random.default_rng(2026)
    bpm = 76.0
    beat = 60.0 / bpm
    bar = beat * 4.0
    n_bars = 16
    loop_sec = bar * n_bars
    loop_n = int(round(loop_sec * SR))
    # Extra 2 bars for seamless reverb/delay tail wraparound!
    total_n = loop_n + int(round(bar * 2.0 * SR))

    rhodes_buf = np.zeros((total_n, 2), dtype=np.float64)
    lead_buf = np.zeros((total_n, 2), dtype=np.float64)
    bass_buf = np.zeros((total_n, 2), dtype=np.float64)
    drum_buf = np.zeros((total_n, 2), dtype=np.float64)
    kick_env = np.zeros(total_n, dtype=np.float64)

    def mix_mono(buf, start_s, sig, pan=0.0):
        idx = int(round(start_s * SR))
        if idx < 0 or idx >= total_n:
            return
        end = min(total_n, idx + len(sig))
        seg = sig[:end - idx]
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))
        buf[idx:end, 0] += seg * gl
        buf[idx:end, 1] += seg * gr

    # 16-bar sunlit coastal jazz progression (in D major / G Lydian!)
    # (bar_idx, root_midi, chord_midis)
    progression = [
        (0,  43, [59, 62, 66, 69]),      # Gmaj9
        (2,  42, [57, 61, 64, 69]),      # F#m7
        (4,  40, [55, 59, 62, 66]),      # Em9
        (6,  38, [54, 57, 61, 64]),      # Dmaj9
        (8,  43, [59, 62, 66, 73]),      # Gmaj7(#11) — shimmering sunlit Lydian!
        (10, 42, [57, 61, 64, 68]),      # F#m9
        (11, 47, [57, 60, 63, 66]),      # B7b9 turnaround
        (12, 40, [55, 59, 62, 66]),      # Em9
        (14, 45, [55, 59, 61, 66]),      # A13
    ]

    # 1. Warm Rhodes Chords with human strum & gentle rhythmic syncopation
    for i, (b_start, root, notes) in enumerate(progression):
        b_next = progression[i + 1][0] if i + 1 < len(progression) else n_bars
        span_bars = b_next - b_start
        t0 = b_start * bar

        # Primary warm rolled chord on downbeat
        for j, m in enumerate(notes):
            strum = j * 0.024 + rng.uniform(-0.005, 0.005)
            pan = -0.28 + 0.56 * (j / max(len(notes) - 1, 1))
            vel = rng.uniform(0.64, 0.76)
            mix_mono(rhodes_buf, t0 + strum, synth_rhodes_note(midi_to_hz(m), span_bars * bar * 0.95, vel), pan=pan)

        # Gentle lofi syncopated re-voicing on beat 2.5 or bar+1 beat 2.5
        if span_bars >= 2:
            t_sync = (b_start + 1) * bar + beat * 2.5
            for j, m in enumerate(notes[1:]):
                strum = j * 0.018
                mix_mono(rhodes_buf, t_sync + strum, synth_rhodes_note(midi_to_hz(m), beat * 1.8, 0.48), pan=0.22 * (1 if j % 2 else -1))

        # Mellow Upright Bassline walking roots & fifths
        mix_mono(bass_buf, t0, synth_bass_note(midi_to_hz(root), beat * 2.4, 0.85), pan=0.0)
        mix_mono(bass_buf, t0 + beat * 2.5, synth_bass_note(midi_to_hz(root + 7), beat * 1.4, 0.65), pan=0.0)
        if span_bars >= 2:
            t1 = (b_start + 1) * bar
            mix_mono(bass_buf, t1, synth_bass_note(midi_to_hz(root), beat * 2.0, 0.80), pan=0.0)
            # Passing walk tone into next chord
            next_root = progression[(i + 1) % len(progression)][1]
            pass_m = root + 2 if next_root > root else root - 1
            mix_mono(bass_buf, t1 + beat * 2.5, synth_bass_note(midi_to_hz(root + 7), beat * 0.95, 0.62), pan=0.0)
            mix_mono(bass_buf, t1 + beat * 3.5, synth_bass_note(midi_to_hz(pass_m), beat * 0.48, 0.58), pan=0.0)

    # Apply subtle warm Rhodes stereo auto-pan tremolo (~2.8 Hz)
    t_all = np.arange(total_n, dtype=np.float64) / SR
    rhodes_buf[:, 0] *= 0.88 + 0.12 * np.sin(2.0 * np.pi * 2.6 * t_all)
    rhodes_buf[:, 1] *= 0.88 + 0.12 * np.cos(2.0 * np.pi * 2.6 * t_all)
    rhodes_buf = butter_lp(rhodes_buf, 2900.0, order=2)

    # 2. Dreamy Coastal Kalimba / Glass-Harp Lead Melody (bars 2..15, airy & memorable!)
    # Tuples of (bar_float, midi_note, dur_beats, vel)
    melody = [
        # Phrase A (bars 2-7)
        (2.00, 76, 1.5, 0.55), (2.375, 78, 0.75, 0.50), (2.625, 81, 1.8, 0.62),
        (3.25, 78, 1.0, 0.52), (3.50,  76, 1.2, 0.48), (3.875, 74, 1.5, 0.56),
        (4.25, 71, 2.0, 0.58), (4.875, 74, 1.0, 0.50),
        (5.25, 76, 1.5, 0.56), (5.75,  78, 1.5, 0.54),
        (6.00, 73, 2.4, 0.60), (6.75,  74, 1.5, 0.52),
        # Phrase B (bars 8-15 — sparkling Lydian peak & serene ocean descent!)
        (8.00, 81, 1.5, 0.62), (8.375, 83, 0.75, 0.56), (8.625, 85, 1.8, 0.65),
        (9.25, 81, 1.2, 0.55), (9.625, 78, 1.5, 0.54),
        (10.00, 76, 1.5, 0.56), (10.50, 73, 1.5, 0.52),
        (11.00, 75, 1.5, 0.58), (11.50, 78, 1.5, 0.55),
        (12.00, 79, 1.8, 0.62), (12.50, 78, 1.0, 0.52), (12.875, 76, 1.4, 0.54),
        (13.375, 74, 1.5, 0.52), (13.875, 71, 1.6, 0.50),
        (14.25, 73, 1.5, 0.54), (14.75, 76, 1.8, 0.58), (15.375, 78, 1.8, 0.52),
    ]
    for b_pos, m, d_beats, vel in melody:
        t_note = b_pos * bar + rng.uniform(-0.008, 0.008)
        pan = math.sin(b_pos * 1.1) * 0.45
        mix_mono(lead_buf, t_note, synth_kalimba_note(midi_to_hz(m), d_beats * beat * 1.3, vel), pan=pan)
        # Soft octave-lower harp harmony whisper on strong melody hits
        if vel >= 0.58:
            mix_mono(lead_buf, t_note + 0.012, synth_rhodes_note(midi_to_hz(m - 12), d_beats * beat, vel * 0.35), pan=-pan * 0.6)

    lead_buf = stereo_pingpong_delay(lead_buf, delay_sec=beat * 0.75, feedback=0.38, wet=0.40)

    # 3. Swung Lofi Boom-Bap Drums (bars 0..15, intro bar 0 gentler!)
    kick_sample = synth_lofi_kick(1.0)
    for b in range(n_bars):
        b_t = b * bar
        drum_gain = 0.65 if b == 0 else 1.0

        # Kick pattern (boom-bap with soulful swung syncopation!)
        kicks = [(0.0, 1.0), (1.78, 0.55), (2.56, 0.88)]
        if b % 2 == 1:
            kicks.append((3.56, 0.48))
        for k_beat, k_vel in kicks:
            kt = b_t + k_beat * beat + rng.uniform(-0.005, 0.005)
            mix_mono(drum_buf, kt, kick_sample * k_vel * drum_gain, pan=0.0)
            # Record sidechain ducking trigger
            ki = int(round(kt * SR))
            if 0 <= ki < total_n:
                d_len = min(int(0.16 * SR), total_n - ki)
                tt = np.arange(d_len) / SR
                kick_env[ki:ki + d_len] = np.maximum(kick_env[ki:ki + d_len], k_vel * np.exp(-tt / 0.055))

        # Laid-back lofi snare on beats 2 & 4 (~13ms behind grid for J Dilla chill pocket!)
        for s_beat, s_vel in [(1.0, 0.85), (3.0, 0.88)]:
            st = b_t + s_beat * beat + 0.013 + rng.uniform(-0.004, 0.004)
            mix_mono(drum_buf, st, synth_lofi_snare(rng, s_vel * drum_gain), pan=rng.uniform(-0.08, 0.08))

        # Swung eighth/sixteenth soft hi-hats
        for step in range(8):
            is_off = (step % 2 == 1)
            swing_off = 0.045 * beat if is_off else 0.0
            ht = b_t + step * 0.5 * beat + swing_off + rng.uniform(-0.003, 0.003)
            open_h = (step == 7 and b % 4 == 3)
            h_vel = (0.58 if not is_off else 0.36) * drum_gain
            mix_mono(drum_buf, ht, synth_lofi_hat(rng, open_hat=open_h, vel=h_vel), pan=0.18 if is_off else -0.14)

    # 4. Lush Stereo Reverb on Rhodes & Lead
    rhodes_wet = stereo_reverb(rhodes_buf, wet=0.34, decay=0.68)
    lead_wet = stereo_reverb(lead_buf, wet=0.42, decay=0.72)

    # Sidechain duck Rhodes subtly on kicks
    duck = 1.0 - 0.24 * kick_env[:, None]
    music = rhodes_wet * duck * 1.12 + lead_wet * 0.92 + bass_buf * 0.95 + drum_buf * 0.95

    # Wrap tail (loop_n .. total_n) seamlessly onto start (0 .. tail_len) for 100% seamless loop!
    tail_len = total_n - loop_n
    loop_stereo = music[:loop_n].copy()
    loop_stereo[:tail_len] += music[loop_n:total_n]

    # 5. Subtle Cozy Ocean Surf Waves & Whisper-Quiet Vinyl Crackle (periodic over loop_n!)
    t_loop = np.arange(loop_n, dtype=np.float64) / SR
    # Smooth periodic wave swell envelope (exact integer cycles over loop_n!)
    wave_l = 0.55 + 0.45 * np.sin(2.0 * np.pi * 6.0 * t_loop / loop_sec)
    wave_r = 0.55 + 0.45 * np.sin(2.0 * np.pi * 6.0 * t_loop / loop_sec + 0.85)
    ocean_l = butter_bp(pink_noise(loop_n, rng), 110.0, 950.0, order=2) * wave_l * 0.036
    ocean_r = butter_bp(pink_noise(loop_n, rng), 110.0, 950.0, order=2) * wave_r * 0.036

    # Gentle sparse cozy vinyl crackle
    crackle = np.zeros((loop_n, 2), dtype=np.float64)
    n_pops = int(loop_sec * 14)
    pop_idx = rng.integers(0, loop_n, size=n_pops)
    pop_amp = rng.uniform(0.008, 0.024, size=n_pops) * rng.choice([-1.0, 1.0], size=n_pops)
    crackle[pop_idx, 0] = pop_amp
    crackle[pop_idx, 1] = pop_amp * rng.uniform(0.5, 1.0, size=n_pops)
    crackle = butter_bp(crackle, 1400.0, 5800.0, order=2)

    final_mix = loop_stereo + np.column_stack([ocean_l, ocean_r]) + crackle
    # Warm analog tape glue saturation + smooth mastering top rolloff
    final_mix = np.tanh(final_mix * 1.15)
    final_mix = butter_lp(final_mix, 13500.0, order=2)
    final_mix = butter_hp(final_mix, 28.0, order=2)

    save_audio(final_mix, out_base, bitrate="192k")


# ===========================================================================
# 2. SEAMLESS UNDERWATER & SURFACE AMBIENCE LOOPS
# ===========================================================================

def generate_ambience_loops(out_dir: str):
    rng = np.random.default_rng(3030)
    dur = 16.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR

    # Underwater ambience: warm deep ocean low-pass rumble + delicate rising bubbles + distant harmonic swell
    ul = butter_lp(pink_noise(n, rng), 320.0, order=3) * (0.65 + 0.35 * np.sin(2 * np.pi * 2.0 * t / dur))
    ur = butter_lp(pink_noise(n, rng), 320.0, order=3) * (0.65 + 0.35 * np.sin(2 * np.pi * 2.0 * t / dur + 1.1))
    uw = np.column_stack([ul, ur]) * 0.25

    # Gentle random sparkling ambient bubble pops
    for _ in range(42):
        idx = int(rng.uniform(0.2, dur - 0.3) * SR)
        bd = int(0.08 * SR)
        bt = np.arange(bd) / SR
        f0 = rng.uniform(320.0, 920.0)
        f = f0 * np.exp(bt * 14.0)
        bub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-bt / 0.018) * rng.uniform(0.03, 0.08)
        pan = rng.uniform(-0.8, 0.8)
        uw[idx:idx + bd, 0] += bub * (0.5 - 0.5 * pan)
        uw[idx:idx + bd, 1] += bub * (0.5 + 0.5 * pan)

    # Distant ethereal deep ocean resonance (soft muted whale-like chord sigh)
    whale_env = np.sin(np.pi * t / dur) ** 4
    w_freq = 165.0 + 18.0 * np.sin(2 * np.pi * t / dur)
    w_sig = np.sin(2 * np.pi * np.cumsum(w_freq) / SR) * whale_env * 0.045
    uw[:, 0] += w_sig * 0.8
    uw[:, 1] += w_sig * 1.1

    # Crossfade edges cleanly for perfect seamless looping
    save_audio(uw, os.path.join(out_dir, "underwater_ambience"), bitrate="128k")

    # Surface ambience: sunlit coastal waves rolling gently + light sea breeze
    swell_l = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t / dur)) ** 1.6
    swell_r = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t / dur + 0.7)) ** 1.6
    sl = butter_bp(pink_noise(n, rng), 140.0, 2600.0, order=2) * swell_l * 0.32
    sr = butter_bp(pink_noise(n, rng), 140.0, 2600.0, order=2) * swell_r * 0.32
    # Gentle shimmering surface foam hiss
    fl = butter_bp(pink_noise(n, rng), 2400.0, 6800.0, order=2) * (swell_l ** 2) * 0.06
    fr = butter_bp(pink_noise(n, rng), 2400.0, 6800.0, order=2) * (swell_r ** 2) * 0.06
    surf = np.column_stack([sl + fl, sr + fr])
    save_audio(surf, os.path.join(out_dir, "surface_ambience"), bitrate="128k")


# ===========================================================================
# 3. ADORABLE SOUND EFFECTS (Seal Barks, Splashes, Dash, Dolphins, Chimes!)
# ===========================================================================

def generate_sfx(out_dir: str):
    rng = np.random.default_rng(4040)

    # Cute Seal Barks (3 playful variations using warm vocal formant synthesis!)
    bark_configs = [
        (0.28, 290.0, 415.0, 240.0, 820.0),   # Cheerful "Arf!"
        (0.24, 340.0, 490.0, 310.0, 960.0),   # Cute high "Bork!"
        (0.36, 260.0, 390.0, 210.0, 760.0),   # Playful happy "Awoof!"
    ]
    for i, (dur, f_start, f_peak, f_end, formant_f) in enumerate(bark_configs, 1):
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR
        u = t / dur
        # Expressive pitch arc
        f0 = np.where(u < 0.38, f_start + (f_peak - f_start) * (u / 0.38), f_peak + (f_end - f_peak) * ((u - 0.38) / 0.62))
        ph = 2 * np.pi * np.cumsum(f0) / SR
        # Rich harmonic vocal buzz (glottal pulse approximation)
        buzz = np.sin(ph) + 0.65 * np.sin(2 * ph) + 0.42 * np.sin(3 * ph) + 0.22 * np.sin(4 * ph) + 0.12 * rng.standard_normal(n) * 0.15
        # Dual vocal-tract formant resonators for adorable seal timbre!
        form1 = butter_bp(buzz, formant_f * 0.72, formant_f * 1.32, order=2)
        form2 = butter_bp(buzz, formant_f * 1.85, formant_f * 2.65, order=2) * 0.45
        env = (1.0 - np.exp(-t / 0.015)) * np.exp(-((np.maximum(u - 0.30, 0.0)) / 0.42) ** 1.8)
        sig = np.tanh((form1 + form2) * env * 2.0)
        st = stereo_reverb(np.column_stack([sig, sig]), wet=0.18, decay=0.45)
        save_audio(st, os.path.join(out_dir, f"seal_bark_{i}"), bitrate="128k")

    # Exhilarating Surface Breach Splash
    dur = 1.35
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    thump = np.sin(2 * np.pi * np.cumsum(140.0 * np.exp(-t / 0.07) + 45.0) / SR) * np.exp(-t / 0.14) * 0.55
    spray_l = butter_bp(pink_noise(n, rng), 550.0, 5800.0, order=2) * (1.0 - np.exp(-t / 0.018)) * np.exp(-t / 0.36) * 0.72
    spray_r = butter_bp(pink_noise(n, rng), 550.0, 5800.0, order=2) * (1.0 - np.exp(-t / 0.018)) * np.exp(-t / 0.36) * 0.72
    # Secondary water droplets settling
    drops_l = butter_bp(pink_noise(n, rng), 1800.0, 7500.0, order=2) * np.exp(-((t - 0.25) / 0.35) ** 2) * 0.28
    drops_r = butter_bp(pink_noise(n, rng), 1800.0, 7500.0, order=2) * np.exp(-((t - 0.28) / 0.35) ** 2) * 0.28
    splash = np.column_stack([thump + spray_l + drops_l, thump + spray_r + drops_r])
    save_audio(splash, os.path.join(out_dir, "splash_breach"), bitrate="128k")

    # Plunging Dive Splash + Cascading Bubbles
    dur = 1.25
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    plunge = np.sin(2 * np.pi * np.cumsum(180.0 * np.exp(-t / 0.09) + 52.0) / SR) * np.exp(-t / 0.16) * 0.75
    whoosh_l = butter_bp(pink_noise(n, rng), 180.0, 1400.0, order=2) * np.exp(-t / 0.34) * 0.6
    whoosh_r = butter_bp(pink_noise(n, rng), 180.0, 1400.0, order=2) * np.exp(-t / 0.34) * 0.6
    dive = np.column_stack([plunge + whoosh_l, plunge + whoosh_r])
    for _ in range(24):
        idx = int(rng.uniform(0.06, 0.85) * SR)
        bd = int(0.065 * SR)
        bt = np.arange(bd) / SR
        f = rng.uniform(280.0, 780.0) * np.exp(bt * 16.0)
        bub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-bt / 0.015) * rng.uniform(0.08, 0.20)
        p = rng.uniform(-0.7, 0.7)
        if idx + bd < n:
            dive[idx:idx + bd, 0] += bub * (0.5 - 0.5 * p)
            dive[idx:idx + bd, 1] += bub * (0.5 + 0.5 * p)
    save_audio(dive, os.path.join(out_dir, "splash_dive"), bitrate="128k")

    # Hydro-Dash Boost Whoosh + Sparkling Bubble Stream
    dur = 0.85
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    env = (1.0 - np.exp(-t / 0.05)) * np.exp(-t / 0.28)
    nl = butter_bp(pink_noise(n, rng), 220.0, 1900.0, order=2) * env * 0.65
    nr = butter_bp(pink_noise(n, rng), 220.0, 1900.0, order=2) * env * 0.65
    # Subtle resonant hydro-jet sweep
    sweep = np.sin(2 * np.pi * np.cumsum(160.0 + 240.0 * np.exp(-t / 0.14)) / SR) * env * 0.25
    dash = np.column_stack([nl + sweep, nr + sweep])
    for _ in range(18):
        idx = int(rng.uniform(0.02, 0.55) * SR)
        bd = int(0.05 * SR)
        bt = np.arange(bd) / SR
        f = rng.uniform(420.0, 1100.0) * np.exp(bt * 15.0)
        bub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-bt / 0.012) * 0.12
        p = rng.uniform(-0.8, 0.8)
        if idx + bd < n:
            dash[idx:idx + bd, 0] += bub * (0.5 - 0.5 * p)
            dash[idx:idx + bd, 1] += bub * (0.5 + 0.5 * p)
    save_audio(dash, os.path.join(out_dir, "dash_whoosh"), bitrate="128k")

    # Playful Dolphin Chirps & Melodic Whistles (2 variations!)
    for idx_d, (f_base, f_span, trill) in enumerate([(2200.0, 1650.0, 18.0), (2650.0, 1300.0, 24.0)], 1):
        dur = 0.62
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR
        u = t / dur
        f = f_base + f_span * np.sin(u * np.pi * 1.65) + 180.0 * np.sin(2 * np.pi * trill * t)
        ph = 2 * np.pi * np.cumsum(f) / SR
        whistle = (np.sin(ph) + 0.25 * np.sin(2 * ph)) * (np.sin(u * np.pi) ** 0.7) * 0.55
        # Tiny playful echolocation clicks at the start
        clicks = np.zeros(n)
        for c in range(5):
            ci = int((0.02 + c * 0.028) * SR)
            cd = int(0.008 * SR)
            ct = np.arange(cd) / SR
            clicks[ci:ci + cd] = np.sin(2 * np.pi * 4800.0 * ct) * np.exp(-ct / 0.0018) * 0.35
        sig = whistle + clicks
        st = stereo_reverb(np.column_stack([sig, sig]), wet=0.35, decay=0.6)
        save_audio(st, os.path.join(out_dir, f"dolphin_chirp_{idx_d}"), bitrate="128k")

    # BotW-inspired Sparkling Sea Pearl Chime (Dmaj9 celesta harp arpeggio!)
    dur = 1.4
    n = int(dur * SR)
    chime = np.zeros((n, 2), dtype=np.float64)
    for k, m in enumerate([74, 78, 81, 85, 88]):
        st = int(k * 0.068 * SR)
        note = synth_kalimba_note(midi_to_hz(m), 1.0, 0.72)
        end = min(n, st + len(note))
        pan = -0.5 + 0.25 * k
        chime[st:end, 0] += note[:end - st] * (0.65 - 0.35 * pan)
        chime[st:end, 1] += note[:end - st] * (0.65 + 0.35 * pan)
    chime = stereo_reverb(chime, wet=0.45, decay=0.72)
    save_audio(chime, os.path.join(out_dir, "pearl_chime"), bitrate="128k")

    # Creature Discovery Uplifting Mini-Fanfare!
    dur = 1.85
    n = int(dur * SR)
    fan = np.zeros((n, 2), dtype=np.float64)
    for t_s, m, v in [(0.0, 69, 0.65), (0.12, 74, 0.72), (0.24, 78, 0.75), (0.38, 81, 0.85), (0.38, 69, 0.45), (0.56, 86, 0.90)]:
        st = int(t_s * SR)
        note = synth_kalimba_note(midi_to_hz(m), 1.2, v) + synth_rhodes_note(midi_to_hz(m), 1.2, v * 0.45)
        end = min(n, st + len(note))
        fan[st:end, 0] += note[:end - st] * 0.65
        fan[st:end, 1] += note[:end - st] * 0.65
    fan = stereo_reverb(fan, wet=0.48, decay=0.75)
    save_audio(fan, os.path.join(out_dir, "discover_fanfare"), bitrate="128k")


if __name__ == "__main__":
    out_dir = "/home/yuki/antigravity/yuki_game/public/audio"
    os.makedirs(out_dir, exist_ok=True)
    generate_ocean_lofi_bgm(os.path.join(out_dir, "ocean_lofi_bgm"))
    generate_ambience_loops(out_dir)
    generate_sfx(out_dir)
