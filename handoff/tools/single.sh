#!/bin/bash
S=$(cd "$(dirname "$0")/.." && pwd); O=$S/measure-out/single; R=$(dirname "$S"); T=$(date '+%F %T'); V=; bad=0; P=18093
mkdir -p "$O"
F=$HOME/models/unsloth/Qwen3.8-Flash-Next-UD-IQ4_XS; MTP=$HOME/models/unsloth/Qwen3.8-Flash-Next-MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf; DF=$HOME/models/incoai/Qwen3.8-Flash-Next-DFlash2/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf
end() { [ -n "$V" ] && kill $V 2>/dev/null && wait $V; journalctl -k --since "$T" --no-pager | grep -iE "reset|timeout|fault|out of memory" || echo "no kernel errors"; echo "FINISHED with $1"; exit $1; }
pgrep -xl "pulsar|vega-moe|final|new[0-9]+|llama-server" && { echo "an engine is running"; exit 1; }
serve() { n=$1; shift; timeout -k 10 900 $R/target/release/pulsar serve --gpus all -m $F --mtp $MTP --port $P "$@" > $O/serve-$n.txt 2>&1 & V=$!; echo "== $n"
  until curl -sf -o /dev/null localhost:$P/health; do kill -0 $V 2>/dev/null || { echo "  it did not start:"; tail -3 $O/serve-$n.txt; V=; end 1; }; sleep 1; done
  grep -E "room|context" $O/serve-$n.txt | sed 's/^/  /'
  python3 $S/tools/one_ask.py $P $O/$n.json || { echo "  WRONG"; bad=1; }
  python3 $S/tools/long8_ask.py $P $S/measure-out/long/inputs.json speed || { echo "  WRONG"; bad=1; }
  grep -iE "request failed|panic" $O/serve-$n.txt && bad=1; kill $V; wait $V; V=; }
serve mtp-1; serve dflash-1 --dflash $DF; serve dflash-2 --dflash $DF; serve mtp-2
echo "== summary"; python3 $S/tools/single_sum.py $S || bad=1
end $bad
