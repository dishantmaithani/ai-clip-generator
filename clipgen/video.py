"""Scene detection and frame (motion) analysis with OpenCV, in one pass over the video."""
import cv2
import numpy as np


def analyse_video(path, sample_fps=4, cut_threshold=0.45, min_scene_len=1.0):
    """Return (scenes, motion, duration).

    scenes: list of (start, end) in seconds.
    motion: list of (time, value) where value is the mean frame difference (0 to 1).
    A scene cut is declared when the colour histogram of two sampled frames differs strongly.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / sample_fps))

    cuts, motion = [0.0], []
    prev_hist = prev_gray = None
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            small = cv2.resize(frame, (160, 90))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            t = i / fps
            if prev_hist is not None:
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                motion.append((t, float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0))
                if diff > cut_threshold and t - cuts[-1] >= min_scene_len:
                    cuts.append(t)
            prev_hist, prev_gray = hist, gray
        i += 1
    cap.release()

    duration = i / fps
    scenes = [(cuts[k], cuts[k + 1] if k + 1 < len(cuts) else duration) for k in range(len(cuts))]
    return scenes, motion, duration
