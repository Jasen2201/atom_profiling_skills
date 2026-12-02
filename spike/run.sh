#!/bin/bash
# One rocprofv3 --kernel-trace run of a spike variant on 4 GPUs.
# Usage: spike/run.sh <variant> <out_dir> <gpus, e.g. 0,1,2,3>
#   today         l3_one_step.py as L3 runs it: random token ids, output length 2, eager
#   text          prompts of real text, same lengths and output length, eager
#   text16        text with output length 16, eager
#   text16_graph  text16 without --enforce-eager (CUDAGraph decodes)
set -u
V=$1; OUT=$2; GPUS=$3
REPO=$(cd "$(dirname "$0")/.." && pwd)
SPIKE=(python3 "$REPO/spike/moe_decode.py" run)
case $V in
  today)        CMD=(python3 "$REPO/skills/l3-kernel-pipeline/l3_one_step.py" --enforce-eager) ;;
  text)         CMD=("${SPIKE[@]}" --enforce-eager) ;;
  text16)       CMD=("${SPIKE[@]}" --output-length 16 --enforce-eager) ;;
  text16_graph) CMD=("${SPIKE[@]}" --output-length 16) ;;
  *) echo "unknown variant $V" >&2; exit 2 ;;
esac
mkdir -p "$OUT" && cd "$OUT" || exit 1
# The served instance's environment (L2 run's server_env), minus host noise.
env -i HOME=/root LANG=C.UTF-8 HF_HOME=/root/.cache/huggingface \
  PATH=/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin LD_LIBRARY_PATH=/opt/rocm/lib \
  PYTHONPATH=/workspace/aiter:/workspace/dsl_study/FlyDSL/build-fly/python_packages:/workspace/.cache/atom-profiling/pydeps/jsonschema-4.26.0 \
  ATOM_USE_TRITON_MOE=1 ATOM_ENABLE_METRICS_DEVICE_TIMER=1 ATOM_SHUTDOWN_TIMEOUT_S=600 \
  HIP_VISIBLE_DEVICES="$GPUS" \
  timeout -s KILL 1800 rocprofv3 --kernel-trace -d . -o run_%pid% -- \
  "${CMD[@]}" --model /data/gpt-oss-120b -tp 4 --from-label 'decode[bs=32 tok=32 d=32]' > run.log 2>&1
RC=$?
echo "rc=$RC" >> run.log
exit $RC
