# Stand-in for ATOM's process tree: main -> spawned EngineCore-DP0 -> one spawned
# ModelRunner<i>/<n> per GPU, named as ATOM names them. Each runner runs fp16
# GEMMs (Cijk kernels) and one all-reduce. With --go/--release, runners wait for
# the go file before the GEMMs and for the release file before exiting (attach).
import argparse
import multiprocessing as mp
import os
import time


def wait_for(path):
    while path and not os.path.exists(path):
        time.sleep(0.1)


def runner(rank, n, a):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{a.port}", rank=rank, world_size=n)
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    dist.all_reduce(x)
    torch.cuda.synchronize()
    print("rank", rank, "pid", os.getpid(), "ready", flush=True)
    wait_for(a.go)
    for _ in range(3):
        y = x @ x
    dist.all_reduce(y)
    torch.cuda.synchronize()
    print("rank", rank, "done", flush=True)
    wait_for(a.release)
    dist.destroy_process_group()


def engine_core(a):
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=runner, name=f"ModelRunner{i}/{a.n}", args=(i, a.n, a)) for i in range(a.n)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    raise SystemExit(max(abs(p.exitcode) for p in procs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--port", type=int, default=29517)
    ap.add_argument("--go")
    ap.add_argument("--release")
    a = ap.parse_args()
    p = mp.get_context("spawn").Process(target=engine_core, name="EngineCore-DP0", args=(a,))
    p.start()
    p.join()
    print("standin exit", p.exitcode, flush=True)
    raise SystemExit(p.exitcode)
