# AI Clip Generator

Turns a long video into short highlight clips (30 to 40 seconds by default).

It finds scene changes, measures how loud and how active each part of the video is, asks a local LLM to rank the best candidates, and cuts the winners out with FFmpeg.

## How it works

| Step | What happens | Tool |
|---|---|---|
| 1. Scene detection | Compares colour histograms of sampled frames; a big change is a scene cut | OpenCV |
| 2. Frame analysis | Measures motion as the average difference between frames | OpenCV |
| 3. Audio analysis | Measures loudness (RMS) and sudden sounds (onset strength) | Librosa |
| 4. Candidates | Builds 30 to 40 s windows that start and end on scene cuts, and scores each one | NumPy |
| 5. Ranking | Sends the best candidates and their features to Llama 3, which orders them and gives a reason | Ollama |
| 6. Rendering | Cuts the top clips from the source video | FFmpeg |

The LLM does not watch the video. It receives the measured features of each candidate (loudness, audio peaks, motion, number of cuts) as JSON and returns a ranking as JSON. If Ollama is not running, the tool falls back to a weighted score:

```
score = 0.4 * loudness + 0.2 * audio_peaks + 0.3 * motion + 0.1 * pace
```

Clips that overlap an already chosen clip by more than half are skipped, so the results are different moments.

## Setup

You need Python 3.10+, [FFmpeg](https://ffmpeg.org/) on your PATH, and optionally [Ollama](https://ollama.com/) for the LLM ranking.

```bash
pip install -r requirements.txt
ollama pull llama3        # optional
```

## Usage

```bash
python -m clipgen my_video.mp4 --top 3
```

| Option | Default | Meaning |
|---|---|---|
| `--out` | `clips` | Output folder |
| `--top` | `3` | Number of clips to render |
| `--min` / `--max` | `30` / `40` | Clip length limits in seconds |
| `--model` | `llama3` | Ollama model used for ranking |
| `--no-llm` | off | Use the heuristic score only |

The output folder gets `clip_01.mp4`, `clip_02.mp4`, ... and a `report.json` with each clip's times, features, score and the LLM's reason.

## Project layout

```
clipgen/
  video.py        scene detection + motion (OpenCV)
  audio.py        loudness + onsets (Librosa)
  candidates.py   build windows, score them, remove overlaps
  rank.py         Llama 3 ranking through Ollama, with fallback
  render.py       FFmpeg cutting
  __main__.py     command line
```

## Limits

- The ranking uses audio and motion features only. It does not understand speech or what is shown on screen. Adding a transcript (for example with Whisper) to the prompt is the natural next step.
- Histogram-based scene detection can miss slow fades.
- Tested on synthetic test videos with the heuristic ranking and with a mocked Ollama response.
