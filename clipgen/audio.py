"""Audio analysis with Librosa: loudness and onset strength over time."""
import os
import subprocess
import tempfile

import librosa
import numpy as np


def analyse_audio(path, sr=22050, hop=512):
    """Return (times, rms, onset) arrays, or None if the video has no audio track."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), wav]
        if subprocess.run(cmd).returncode != 0 or not os.path.exists(wav):
            return None
        y, sr = librosa.load(wav, sr=sr)
    if len(y) == 0:
        return None
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    n = min(len(rms), len(onset))
    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop)
    return times, rms[:n], onset[:n]
