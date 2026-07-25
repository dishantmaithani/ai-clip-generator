"""Command line entry point:  python -m clipgen video.mp4 --top 3"""
import argparse
import json
import os

from .audio import analyse_audio
from .candidates import build_windows, drop_overlaps, score_windows
from .rank import rank
from .render import render_clip
from .video import analyse_video


def main():
    p = argparse.ArgumentParser(description="Turn a long video into short highlight clips.")
    p.add_argument("video")
    p.add_argument("--out", default="clips", help="output folder (default: clips)")
    p.add_argument("--top", type=int, default=3, help="number of clips to render")
    p.add_argument("--min", type=float, default=30, dest="min_len", help="minimum clip length in seconds")
    p.add_argument("--max", type=float, default=40, dest="max_len", help="maximum clip length in seconds")
    p.add_argument("--model", default="llama3", help="Ollama model used for ranking")
    p.add_argument("--no-llm", action="store_true", help="rank with the heuristic score only")
    args = p.parse_args()

    print("1/5 Detecting scenes and measuring motion (OpenCV)...")
    scenes, motion, duration = analyse_video(args.video)
    print(f"    {len(scenes)} scenes in {duration:.1f} s")

    print("2/5 Analysing audio (Librosa)...")
    audio = analyse_audio(args.video)
    if audio is None:
        print("    no audio track found; using video features only")

    print("3/5 Building and scoring candidate clips...")
    windows = build_windows(scenes, duration, args.min_len, args.max_len)
    candidates = score_windows(windows, scenes, motion, audio)
    print(f"    {len(candidates)} candidates")

    print("4/5 Ranking candidates...")
    ranked, reasons, method = rank(candidates, use_llm=not args.no_llm, model=args.model)
    chosen = drop_overlaps(ranked)[: args.top]
    print(f"    ranked by: {method}")

    print("5/5 Rendering clips (FFmpeg)...")
    report = []
    for n, c in enumerate(chosen, 1):
        path = render_clip(args.video, c["start"], c["end"], os.path.join(args.out, f"clip_{n:02d}.mp4"))
        report.append({**c, "file": path, "reason": reasons.get(c["id"], "")})
        print(f"    {path}: {c['start']:.1f} s to {c['end']:.1f} s (score {c['score']})")

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump({"source": args.video, "ranked_by": method, "clips": report}, f, indent=2)
    print(f"Done. Report saved to {os.path.join(args.out, 'report.json')}")


if __name__ == "__main__":
    main()
