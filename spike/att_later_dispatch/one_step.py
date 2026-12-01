# One generate() call of an ATOM engine with no profiler of its own (spike #7's
# one_step.py). With ONE_STEP_REGION=1, every model runner wraps its first
# non-dummy prefill forward in roctxProfilerResume(0) / roctxProfilerPause(0).
# The patch sits at module level because spawn re-imports this file in every
# runner process as __mp_main__; ATOM itself is unchanged.
import os

from atom import SamplingParams
from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser

if os.environ.get("ONE_STEP_REGION") == "1":
    import ctypes

    import torch
    from atom.model_engine.model_runner import ModelRunner

    _roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    _forward = ModelRunner.forward

    def forward(self, batch):
        if batch.is_dummy_run or not batch.total_tokens_num_prefill or getattr(self, "_region_done", False):
            return _forward(self, batch)
        self._region_done = True
        torch.cuda.synchronize()
        _roctx.roctxProfilerResume(0)
        print("ONE_STEP_REGION resume pid", os.getpid(), batch.total_tokens_num_prefill, flush=True)
        try:
            return _forward(self, batch)
        finally:
            torch.cuda.synchronize()
            _roctx.roctxProfilerPause(0)

    ModelRunner.forward = forward

p = FlexibleArgumentParser()
EngineArgs.add_cli_args(p)
p.add_argument("--bs", type=int, default=1)
p.add_argument("--input-length", type=int, default=128)
p.add_argument("--output-length", type=int, default=1)


def main():
    a = p.parse_args()
    llm = EngineArgs.from_cli_args(a).create_engine()
    prompt = "hello " * a.input_length
    out = llm.generate([prompt] * a.bs, SamplingParams(max_tokens=a.output_length, ignore_eos=True))
    print("ONE_STEP_DONE", len(out))


if __name__ == "__main__":
    main()
