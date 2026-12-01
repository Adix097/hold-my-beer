#!/usr/bin/env bash
set -euo pipefail
REPEATS=5
mkdir -p build
OUT=benchmarks/results_raw.txt
: > "$OUT"

echo "building CTorch (release)..."
gcc -std=c11 -O3 -march=native -fno-math-errno -D_POSIX_C_SOURCE=200809L -Iinclude \
    $(find src -name '*.c') examples/mnist.c -o build/mnist_release -lm

PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python

{
  echo "# machine"
  lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core"
  echo "gcc: $(gcc --version | head -1)"
  echo "torch: $($PY -c 'import torch; print(torch.__version__)' 2>/dev/null)"
  echo "os: $(uname -srm)"
  echo
} | tee -a "$OUT"

run() { # label, command...
  local label="$1"; shift
  for i in $(seq 1 $REPEATS); do
    local rss="n/a" log
    log=$(mktemp)
    if [ -x /usr/bin/time ]; then
      /usr/bin/time -v "$@" > "$log.out" 2> "$log" || true
      rss=$(grep "Maximum resident" "$log" | awk '{print $NF}')
    else
      "$@" > "$log.out" 2> "$log" || true
    fi
    line=$(grep RESULT "$log.out")
    echo "$label run $i: $line rss_kb=$rss" | tee -a "$OUT"
    rm -f "$log" "$log.out"
  done
}

run ctorch      ./build/mnist_release
run torch-1t    $PY benchmarks/python/bench_mnist.py 1
run torch-16t   $PY benchmarks/python/bench_mnist.py 16

echo
echo "# summary (median [min-max] of total training seconds over 5 epochs)"
$PY - "$OUT" <<'EOF'
import sys, re, statistics, collections
d = collections.defaultdict(list)
for line in open(sys.argv[1]):
    m = re.match(r"(\S+) run \d+: RESULT train_s=([\d.]+) acc=([\d.]+) rss_kb=(\S+)", line)
    if m: d[m[1]].append((float(m[2]), float(m[3]), m[4]))
for k, v in d.items():
    t = [x[0] for x in v]; a = [x[1] for x in v]
    print(f"{k:9s} train {statistics.median(t):6.2f}s [{min(t):.2f}-{max(t):.2f}]  "
          f"per epoch {statistics.median(t)/5:5.2f}s  acc {statistics.median(a):.2f}%  "
          f"peak RSS {v[0][2]} KB")
EOF