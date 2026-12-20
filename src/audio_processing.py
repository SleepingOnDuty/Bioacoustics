# Helper functions to load audio, check if it's silent/broken, and draw plots.

import io
import os
import tempfile
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def validate_audio_array(signal, sr, min_duration_sec=0.25, silence_rms_threshold=1e-4):
    warnings = []

    if signal is None or len(signal) == 0:
        raise ValueError("Audio file is empty.")
    if sr <= 0:
        raise ValueError(f"Bad sample rate: {sr}")
    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio contains NaN or Inf values (file might be corrupted).")

    duration = len(signal) / sr
    if duration < min_duration_sec:
        warnings.append(
            f"Clip is very short ({duration:.2f}s). Results might not be accurate."
        )

    rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(signal)))
    is_silent = rms < silence_rms_threshold

    if is_silent:
        warnings.append(
            f"Audio looks silent (RMS={rms:.2e}). Silence does NOT mean disturbance."
        )
    if peak >= 0.999:
        warnings.append("Audio peak is hitting 1.0 - it might be clipped.")

    return is_silent, rms, peak, warnings


def load_audio(
    source,
    target_sr=22050,
    mono=True,
    normalize=False,
    min_duration_sec=0.25,
    silence_rms_threshold=1e-4,
    source_name=None,
):
    # leave normalize off by default so quiet and loud habitats can still be compared by RMS
    tmp_path = None
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
            if path.stat().st_size == 0:
                raise ValueError(f"File is empty: {path}")
            load_path = str(path)
            name = source_name or path.name
        else:
            # use getvalue() when available so clicking Analyze twice doesn't hit EOF
            if hasattr(source, "getvalue"):
                raw_bytes = source.getvalue()
            elif hasattr(source, "read"):
                if hasattr(source, "seek"):
                    source.seek(0)
                raw_bytes = source.read()
            else:
                raw_bytes = source

            if not raw_bytes:
                raise ValueError("Uploaded audio is empty.")
            name = source_name or getattr(source, "name", "uploaded_audio.wav")
            suffix = Path(name).suffix.lower() or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            load_path = tmp_path

        try:
            orig_sr = int(sf.info(load_path).samplerate)
        except Exception:
            orig_sr = 0

        try:
            y, sr = librosa.load(load_path, sr=target_sr, mono=mono)
        except Exception as err:
            if Path(name).suffix.lower() == ".mp3":
                raise RuntimeError(
                    f"Could not read MP3 '{name}'. Check if ffmpeg is installed. Error: {err}"
                )
            raise ValueError(f"Could not decode audio '{name}': {err}")

        if orig_sr == 0:
            orig_sr = int(sr)

        y = y.astype(np.float32)

        if normalize and len(y) > 0:
            peak_val = float(np.max(np.abs(y)))
            if peak_val > 0:
                y = y / peak_val

        is_silent, rms, peak, warnings = validate_audio_array(
            y, sr, min_duration_sec, silence_rms_threshold
        )

        return {
            "signal": y,
            "sample_rate": int(sr),
            "duration_sec": len(y) / sr,
            "original_sample_rate": orig_sr,
            "is_silent": is_silent,
            "rms_overall": rms,
            "peak_amplitude": peak,
            "source_name": name,
            "normalized": normalize,
            "warnings": warnings,
        }
    finally:
        # Clean up temp file if we made one
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def save_audio_to_temp_wav(audio, directory=None):
    # BirdNET needs a file path on disk, so we save a temp wav
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir=directory) as tmp:
        sf.write(tmp.name, audio["signal"], audio["sample_rate"])
        return tmp.name


def plot_waveform(signal, sr, title="Waveform"):
    fig, ax = plt.subplots(figsize=(9, 3), dpi=100)
    times = np.linspace(0, len(signal) / sr, num=len(signal), endpoint=False)
    ax.plot(times, signal, linewidth=0.6, color="#1f6f8b")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, max(len(signal) / sr, 0.01))
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_mel_spectrogram(signal, sr, n_mels=128, n_fft=2048, hop_length=512, title="Mel Spectrogram (dB)"):
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=100)
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length, fmax=sr / 2
    )
    max_val = float(np.max(mel))
    if max_val <= 1e-12:
        # Avoid log(0) warnings on completely silent clips
        mel_db = np.full_like(mel, -80.0, dtype=np.float32)
    else:
        mel_db = librosa.power_to_db(mel, ref=max_val)

    img = librosa.display.specshow(
        mel_db,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        hop_length=hop_length,
        fmax=sr / 2,
        ax=ax,
        cmap="magma",
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    return buf.read()
