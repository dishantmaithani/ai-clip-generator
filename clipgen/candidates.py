"""Build candidate clips from scenes and score them with audio and motion features."""
import numpy as np


def build_windows(scenes, duration, min_len=30.0, max_len=40.0):
    """Start a window at every scene start and extend it to the first scene end past min_len."""
    ends = [e for _, e in scenes]
    windows = []
    for start, _ in scenes:
        if duration - start < min_len:
            break
        end = next((e for e in ends if e - start >= min_len), duration)
        windows.append((start, min(end, start + max_len)))
    if not windows and duration > 0:
        windows.append((0.0, min(duration, max_len)))
    return windows


def _mean_in(times, values, start, end):
    mask = (times >= start) & (times < end)
    return float(values[mask].mean()) if mask.any() else 0.0


def score_windows(windows, scenes, motion, audio):
    """Return one dict per window with normalised features (0 to 1) and a combined score."""
    m_t = np.array([t for t, _ in motion]) if motion else np.array([])
    m_v = np.array([v for _, v in motion]) if motion else np.array([])
    m_max = (float(m_v.max()) if len(m_v) else 0.0) or 1.0
    if audio is not None:
        a_t, rms, onset = audio
        rms_max = float(rms.max()) or 1.0
        onset_max = float(onset.max()) or 1.0
    cut_times = [s for s, _ in scenes[1:]]

    out = []
    for i, (start, end) in enumerate(windows):
        loud = _mean_in(a_t, rms, start, end) / rms_max if audio is not None else 0.0
        peaks = _mean_in(a_t, onset, start, end) / onset_max if audio is not None else 0.0
        move = _mean_in(m_t, m_v, start, end) / m_max if len(m_v) else 0.0
        cuts = sum(start < c < end for c in cut_times)
        pace = min(cuts / ((end - start) / 10.0) / 2.0, 1.0)  # 2 cuts per 10 s counts as fast
        score = float(0.4 * loud + 0.2 * peaks + 0.3 * move + 0.1 * pace)
        out.append({
            "id": i, "start": round(start, 2), "end": round(end, 2),
            "loudness": round(float(loud), 3), "audio_peaks": round(float(peaks), 3),
            "motion": round(float(move), 3), "scene_cuts": cuts, "score": round(score, 3),
        })
    return out


def drop_overlaps(ranked, max_overlap=0.5):
    """Keep clips in ranked order, skipping any that overlap an already chosen clip too much."""
    chosen = []
    for c in ranked:
        length = c["end"] - c["start"]
        if all(max(0.0, min(c["end"], k["end"]) - max(c["start"], k["start"])) / length <= max_overlap
               for k in chosen):
            chosen.append(c)
    return chosen
