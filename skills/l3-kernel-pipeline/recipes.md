# L3 reading recipes

How to produce and read each native output of the kernel-pipeline layer.

## KTRACE

FlyDSL's in-kernel wave tracing; its guide is `docs/ktrace_guide.md` in the
FlyDSL checkout. Events exist only where the kernel is annotated, and one
process traces one device.

**Annotating.** Coarse ranges around whole phases, in the snapshot's copy:

```python
from flydsl.expr import ktrace

with ktrace.range("load_sum"):
    for tile_i in range_constexpr(NUM_VEC_ITERS):
        ...
with ktrace.range("block_reduce"):
    ...
```

Each wave records at most 255 events per launch and a range costs two, so
keep ranges out of loops; use `ktrace.range_start`/`range_stop` tokens only
when a phase spans loop iterations.

**Collecting.** With tracing switched on by `FLYDSL_KTRACE_ENABLE=1`, records
stay in the device buffer until `ktrace.collect` reads them. Run the test
through this wrapper (first argument the kernel name for the file name):

```bash
python3 -c 'import json, os, sys, pytest
from flydsl.expr import ktrace
rc = pytest.main(sys.argv[2:])
print(ktrace.collect(sys.argv[1]))
out = os.path.join(os.environ["FLYDSL_KTRACE_DUMP_DIR"], "ktrace_summary.json")
json.dump(ktrace.summary(), open(out, "w"), indent=1)
sys.exit(rc)' <kernel> <test>::<case> -p no:cacheprovider
```

When collection fails on overflow, its error names a buffer size: set
`FLYDSL_KTRACE_BUFFER_BYTES` to it, or narrow the test to one case and shape.

**Reading `ktrace_summary.json`.** `waves` traced, `records`, and per phase
`count` (waves that recorded it) and `total_ns`; the per-wave phase time is
`total_ns / count`. This is what an agent reads.

**Reading `<kernel>_ktrace.pftrace.gz`.** Gzipped Perfetto protobuf for humans:
open it in Perfetto UI (<https://ui.perfetto.dev>). Tracks nest kernel,
launch, CU (`XCD/SE/SH/CU`), `WG(x, y, z)`, `WaveN`; each wave starts with a
`Wave Span` slice and its ranges nest inside; a range still open at the
wave's last event is labelled `(unclosed)`. Repeated launches are separate
launch tracks.

**Caveats.** Timestamps are `s_memrealtime` at 100 MHz, so a phase under
about 40 ns can show as zero. Loads are issued without waiting: a phase that
only issues loads looks short, and the phase holding their first use carries
the memory wait. Reading the clock can also drain outstanding LDS and scalar
traffic. Compare the traced kernel's mean duration with the untraced run before
trusting phase times.
