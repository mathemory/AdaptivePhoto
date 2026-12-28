#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/.envs/adaptivephoto/bin:$PATH" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 GRADIO_ANALYTICS_ENABLED=False NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 MPLBACKEND=Agg
test ! -e full && test ! -e full.partial || exit 2
exec 2>>logs/error.log
trap 'echo "exit $? $(date -Is)" >>logs/status.log' EXIT
python -m pip check
python -m pip freeze > requirements_server.txt
~/miniconda3/bin/conda env export -p "$PWD/.envs/adaptivephoto" | sed -e '1cname: adaptivephoto' -e '/^prefix:/d' -e '\|^  /|d' > environment.yml
python -u preflight.py >logs/preflight.log
nvidia-smi >>logs/status.log
echo "start $(date -Is)" >>logs/status.log
python -u train.py --epochs 50 > logs/train.log &
pid=$!
echo "pid $pid" >>logs/status.log
(
echo "time,gpu_pct,gpu_mib,cpu_pct,rss_kib,available_kib,checkpoints,progress"
while kill -0 "$pid" 2>/dev/null; do
  echo "$(date -Is),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits),$(ps -p "$pid" -o pcpu=,rss= |awk '{print $1","$2}'),$(awk '/MemAvailable/{print $2}' /proc/meminfo),$(find full.partial -name '*.pt' 2>/dev/null |wc -l),$(tail -1 logs/train.log)"
  sleep 5
done
) >logs/resources.csv &
wait "$pid"
echo "end $(date -Is)" >>logs/status.log
python check.py >logs/check.log
