#!/bin/bash
# all runs use the cards, so strictly one after another
S=$(cd "$(dirname "$0")/.." && pwd); O=$S/measure-out/par2; R=$(dirname "$S"); T=$(date '+%F %T'); V=; bad=0; P=18093
mkdir -p "$O"
F=$HOME/models/unsloth/Qwen3.8-Flash-Next-UD-IQ4_XS; MTP=$HOME/models/unsloth/Qwen3.8-Flash-Next-MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf
end() { [ -n "$V" ] && kill $V 2>/dev/null && wait $V; journalctl -k --since "$T" --no-pager | grep -iE "reset|timeout|fault|out of memory" || echo "no kernel errors"; echo "FINISHED with $1"; exit $1; }
pgrep -xl "pulsar|vega-moe|final|new[0-9]+|llama-server" && { echo "an engine is running"; exit 1; }
serve() { n=$1; ask=$2; a=$3; must=$4; shift 4
  timeout -k 10 1800 $R/target/release/pulsar serve --gpus 0,2 -m $F --port $P "$@" > $O/serve-$n.txt 2>&1 & V=$!
  echo "== $n (${*//*\//})"
  until curl -sf -o /dev/null localhost:$P/health; do kill -0 $V 2>/dev/null || { echo "  it did not start:"; grep "^Error" $O/serve-$n.txt || tail -3 $O/serve-$n.txt; V=; [ $must = must ] && bad=1; return; }; sleep 1; done
  grep -E "room|context" $O/serve-$n.txt | sed 's/^/  /'
  timeout 1500 python3 $S/tools/$ask $P $O/$n.json $a || { echo "  SOMETHING IS WRONG"; bad=1; }
  grep -iE "request failed|panic|error" $O/serve-$n.txt; grep -oE "drafts [0-9]+/[0-9]+" $O/serve-$n.txt | awk -F'[ /]' '{a+=$2;b+=$3} END{if(b) printf "  drafts that stood: %d of %d\n",a,b}'
  kill -0 $V 2>/dev/null || { echo "  the server ended by itself"; bad=1; }
  kill $V 2>/dev/null; wait $V; V=; }
serve mtp2 par2_ask.py extra must --parallel 2 --mtp $MTP
serve plain2 par2_ask.py "" must --parallel 2 --drafts 0
serve mtp4 par_ask.py "" may --parallel 4 --mtp $MTP
echo "== against three cards"; python3 $S/tools/par2_same.py $S mtp2 plain2 mtp4
end $bad
