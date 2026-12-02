#!/usr/bin/env python3
"""Spike #46: how often gpt-oss-120b ends an A3 reply with no text, served aggregated or 1P1D.

Starts one aggregated TP2 server (or, with --pd, pd_load.py's 1P1D stack), sends every prompt
of an AIPerf inputs.json --reps times as AIPerf does (default temperature), and counts replies
whose content and reasoning are both empty: AIPerf records each as an InvalidInferenceResultError.

  empty_replies.py --gpus 0,1 --inputs RUN/aiperf/inputs.json --reps 100 --out DIR [-- server args]
  empty_replies.py --pd --gpus 0,1,2,3 --inputs ... --sessions session_000018,... --env K=V ... --out DIR [-- server args]
"""
import argparse, json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pd_load import MODEL, PYPATH, launch, start, stop, vram, wait

PORT = 18130  # 18100, the router, with --pd


def ask(port, payload):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    body = json.load(urllib.request.urlopen(req, timeout=600))
    choice = body["choices"][0]
    msg = choice["message"]
    return {"finish": choice["finish_reason"], "tokens": body["usage"]["completion_tokens"],
            "empty": not (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", required=True), ap.add_argument("--inputs", required=True), ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=100), ap.add_argument("--sessions", help="comma-separated; default all")
    ap.add_argument("--pd", action="store_true"), ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--concurrency", type=int, default=32)
    # A reply that stops with no text stops within its first few tokens; longer replies are cut, not counted.
    ap.add_argument("--max-tokens", type=int, default=8)
    a, extra = ap.parse_known_args()
    extra = [x for x in extra if x != "--"]
    busy = {g: v for g, v in vram(a.gpus.split(",")).items() if v}
    if busy:
        sys.exit(f"GPUs not idle (VRAM %): {busy}")
    out = Path(a.out)
    out.mkdir(parents=True)
    payloads = []
    for s in json.loads(Path(a.inputs).read_text())["data"]:
        if a.sessions and s["session_id"] not in a.sessions.split(","):
            continue
        p = dict(s["payloads"][0], stream=False, max_completion_tokens=a.max_tokens)
        payloads += [(s["session_id"], p)] * a.reps
    procs, port = [], 18100 if a.pd else PORT
    try:
        if a.pd:
            launch(a, out, extra, procs)
        else:
            env = dict(os.environ, PYTHONPATH=PYPATH, ATOM_USE_TRITON_MOE="1", HIP_VISIBLE_DEVICES=a.gpus,
                       ATOM_DP_MASTER_PORT="29910", ATOM_DP_BASE_PORT="29920", **dict(e.split("=", 1) for e in a.env))
            procs.append(start([sys.executable, "-m", "atom.entrypoints.openai_server", "--model", MODEL, "-tp", "2",
                                "--host", "127.0.0.1", "--server-port", str(PORT), "--port", str(PORT + 1), *extra],
                               out / "server.log", env))
            wait(lambda: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200,
                 f"server :{PORT}", 1200, procs)
        with ThreadPoolExecutor(a.concurrency) as pool:
            replies = list(pool.map(lambda sp: {"session": sp[0], **ask(port, sp[1])}, payloads))
    finally:
        stop(procs)
    (out / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in replies))
    empty = [r for r in replies if r["empty"]]
    print(json.dumps({"requests": len(replies), "empty": len(empty), "empty_stop": sum(r["finish"] == "stop" for r in empty),
                      "empty_by_session": {s: sum(r["session"] == s for r in empty) for s in sorted({r["session"] for r in empty})},
                      "empty_tokens": sorted(r["tokens"] for r in empty)}))


if __name__ == "__main__":
    main()
