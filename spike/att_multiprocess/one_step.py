# One generate() call of an ATOM engine with no profiler of its own; output length 1 is one prefill step.
from atom import SamplingParams
from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser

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
