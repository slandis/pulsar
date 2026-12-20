#!/bin/bash
# timed, so strictly one server after another and nothing beside them
S=$(cd "$(dirname "$0")/.." && pwd); O=$S/measure-out/shared; R=$(dirname "$S"); T=$(date '+%F %T'); V=; bad=0; P=18093; N=()
mkdir -p "$O"
F=$HOME/models/unsloth/Qwen3.8-Flash-Next-UD-IQ4_XS; MTP=$HOME/models/unsloth/Qwen3.8-Flash-Next-MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf
end() { [ -n "$V" ] && kill $V 2>/dev/null && wait $V; journalctl -k --since "$T" --no-pager | grep -iE "reset|timeout|fault|out of memory" || echo "no kernel errors"; echo "FINISHED with $1"; exit $1; }
pgrep -xl "pulsar|vega-moe|final|new[0-9]+|llama-server" && { echo "an engine is running"; exit 1; }
run() { n=$1; w=$2; shift 2; N+=($n)
  timeout -k 10 900 $R/target/release/pulsar serve -m $F --mtp $MTP --port $P "$@" > $O/serve-$n.txt 2>&1 & V=$!; echo "== $n"
  until curl -sf -o /dev/null localhost:$P/health; do kill -0 $V 2>/dev/null || { echo "  it did not start:"; tail -3 $O/serve-$n.txt; V=; bad=1; return; }; sleep 1; done
  timeout 700 python3 $S/tools/shared_ask.py $P $O/$n.json $w || { echo "  SOMETHING IS WRONG"; bad=1; }
  grep -iE "request failed|panic|error" $O/serve-$n.txt; kill -0 $V 2>/dev/null || { echo "  the server ended by itself"; bad=1; }
  kill $V 2>/dev/null; wait $V; V=; }
for c in 128 512 64 256; do run three-$c "1 3" --gpus all --parallel 4 --shared-chunk $c; done
for c in 128 512 64 256; do run two-$c "1" --gpus 0,2 --parallel 2 --shared-chunk $c; done
run three-128b "1 3" --gpus all --parallel 4 --shared-chunk 128
echo "== summary"; python3 $S/tools/shared_sum.py $S $F three-64 three-128 three-128b three-256 three-512 two-64 two-128 two-256 two-512 || bad=1
end $bad
