"""Rank candidate clips with a local LLM (Llama 3 through Ollama), with a heuristic fallback."""
import json
import urllib.request

PROMPT = """You are a video editor choosing highlight clips for social media.
Each candidate clip below has measured features, all scaled from 0 (low) to 1 (high):
loudness, audio_peaks (sudden sounds such as cheering or impacts), motion (movement on screen),
and scene_cuts (number of camera cuts inside the clip).

Candidates:
{candidates}

Rank the clips from most to least engaging. Prefer clips that are loud, energetic and full of movement.
Reply with JSON only, in this form:
{{"ranking": [clip ids in order], "reasons": {{"<id>": "short reason"}}}}"""


def rank_with_llm(candidates, model="llama3", host="http://localhost:11434", timeout=120):
    """Ask the LLM to order the candidates. Returns (ordered list, reasons dict). Raises on failure."""
    slim = [{k: c[k] for k in ("id", "start", "end", "loudness", "audio_peaks", "motion", "scene_cuts")}
            for c in candidates]
    body = json.dumps({
        "model": model, "stream": False, "format": "json",
        "prompt": PROMPT.format(candidates=json.dumps(slim, indent=1)),
    }).encode()
    req = urllib.request.Request(host + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        answer = json.loads(json.loads(resp.read())["response"])

    by_id = {c["id"]: c for c in candidates}
    order = [int(i) for i in answer.get("ranking", []) if int(i) in by_id]
    order += [i for i in by_id if i not in order]  # keep any clip the model forgot
    reasons = {int(k): str(v) for k, v in answer.get("reasons", {}).items() if str(k).lstrip("-").isdigit()}
    return [by_id[i] for i in order], reasons


def rank(candidates, use_llm=True, shortlist=8, **llm_args):
    """Sort by heuristic score, then let the LLM re-rank the shortlist if it is available."""
    by_score = sorted(candidates, key=lambda c: c["score"], reverse=True)
    if not use_llm:
        return by_score, {}, "heuristic"
    try:
        top, reasons = rank_with_llm(by_score[:shortlist], **llm_args)
        return top + by_score[shortlist:], reasons, "llm"
    except Exception as err:  # Ollama not running, model missing, bad JSON, ...
        print(f"LLM ranking unavailable ({err}); using the heuristic score.")
        return by_score, {}, "heuristic"
