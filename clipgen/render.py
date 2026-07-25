"""Cut the chosen clips out of the source video with FFmpeg."""
import os
import subprocess


def render_clip(src, start, end, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", src,
           "-t", f"{end - start:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-movflags", "+faststart", out_path]
    subprocess.run(cmd, check=True)
    return out_path
