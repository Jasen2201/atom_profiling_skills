"""One generate() call of an ATOM engine that runs one step of a given shape.

L3 launches this under rocprofv3; it starts no profiler of its own. With
`--from-label`, the prompts and output length come from an L2 step label, so
the engine schedules exactly that step's batch; prompts are token-id lists, so
no tokenizer decides their length. Run it with `--enforce-eager` and the
served instance's TP.
"""
import random
import re

from atom import SamplingParams
from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser


def step_plan(label, input_length=None):
    """(prompt lengths, output length) that reproduce the step `label` names.

    `label` is an ATOM step label (`build_run_label`): `prefill[...]`,
    `eager_decode[...]` or the CUDAGraph `decode[...]`. A prefill gets prompts
    summing to its scheduled tokens and output length 1; a decode gets prompts
    one token short of its context, since the decode step's context counts the
    token the prefill generated, and output length 2.
    """
    m = re.fullmatch(r"(prefill|eager_decode|decode)\[(.*)\]", label)
    if not m:
        raise ValueError(f"not a real prefill or decode step label: {label!r}")
    kind, body = m.groups()
    bs = re.search(r"\bbs=(\d+)(?:/(\d+))?", body)
    if not bs:
        raise ValueError(f"no bs= in {label!r}")
    if kind == "decode":
        # The graph's rows, what the replayed kernels ran at; no ctx on this path.
        return [input_length or 1024] * int(bs.group(2) or bs.group(1)), 2
    b = int(bs.group(1))
    ctx = re.search(r"\bctx=(?:(\d+)|\[([\d, ]*)\](\.\.\.)?)", body)
    if not ctx:
        raise ValueError(f"no ctx= in {label!r}")
    shown = [int(ctx.group(1))] if ctx.group(1) else [int(c) for c in ctx.group(2).split(",")]
    all_shown = not ctx.group(3)
    if kind == "eager_decode":
        if all_shown:
            return [c - 1 for c in shown], 2
        return [round(sum(shown) / len(shown)) - 1] * b, 2
    tok = re.search(r"\btok=(\d+)", body)
    if not tok:
        raise ValueError(f"no tok= in {label!r}")
    t = int(tok.group(1))
    if all_shown and sum(shown) == t:
        return shown, 1
    q, r = divmod(t, b)
    return [q + 1] * r + [q] * (b - r), 1


def main(argv=None):
    p = FlexibleArgumentParser()
    EngineArgs.add_cli_args(p)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--input-length", type=int, default=None, help="default 1024")
    p.add_argument("--output-length", type=int, default=1)
    p.add_argument("--from-label", help="an L2 step label; sets the prompts and output length")
    a = p.parse_args(argv)
    if a.from_label:
        lengths, out_len = step_plan(a.from_label, a.input_length)
        if a.from_label.startswith("prefill"):
            # Keep the prefill in one chunk, as the step ran.
            a.max_num_batched_tokens = max(a.max_num_batched_tokens, sum(lengths))
    else:
        lengths, out_len = [a.input_length or 1024] * a.bs, a.output_length
    llm = EngineArgs.from_cli_args(a).create_engine()
    rng = random.Random(0)
    vocab = llm.tokenizer.vocab_size
    prompts = [[rng.randrange(vocab) for _ in range(n)] for n in lengths]
    print(f"l3_one_step: {len(lengths)} prompts of {lengths} tokens, output length {out_len}", flush=True)
    out = llm.generate(prompts, SamplingParams(max_tokens=out_len, ignore_eos=True))
    print("l3_one_step: done,", len(out), "outputs", flush=True)


# The guard matters: the engine spawns workers, which re-import this file.
if __name__ == "__main__":
    main()
