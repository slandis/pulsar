#!/bin/bash
# Flash-Next on cards 0 and 2 with --parallel 2 and long prompts; strictly one run after another
S=$(cd "$(dirname "$0")/.." && pwd); R=$(dirname "$S"); O=$S/measure-out/longpar; P=18093; V=; bad=0; T=$(date '+%F %T')
F=$HOME/models/unsloth/Qwen3.8-Flash-Next-UD-IQ4_XS; MTP=$HOME/models/unsloth/Qwen3.8-Flash-Next-MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf
stop() { [ -n "$V" ] && kill $V 2>/dev/null && wait $V; V=; }
mkdir -p "$O"
trap stop EXIT
kern() { journalctl -k --since "$T" --no-pager | grep -iE "reset|timeout|fault|out of memory"; }
pgrep -xl "pulsar|llama-server" && { echo "an engine is running"; exit 1; }
serve() { n=$1; shift; echo "== $n: $*" | sed "s#$HOME/##g"
  timeout -k 10 5400 $R/target/release/pulsar serve --gpus 0,2 --parallel 2 -m $F --port $P "$@" > $O/serve-$n.txt 2>&1 & V=$!
  until curl -sf -o /dev/null localhost:$P/health; do
    kill -0 $V 2>/dev/null || { echo "  it did not start:"; grep "^Error" $O/serve-$n.txt || tail -5 $O/serve-$n.txt; wait $V; V=; return 1; }; sleep 1; done
  grep -E "room|context" $O/serve-$n.txt | sed 's/^/  /'; }
fin() { grep -iE "request failed|panic|error" $O/serve-$n.txt
  kill -0 $V 2>/dev/null || { echo "  the server ended by itself"; bad=1; }
  stop; kern && { echo "KERNEL ERRORS, stopping here"; exit 2; }; }
ask() { python3 $S/tools/longpar_ask.py $P $S/measure-out/long/inputs.json $C $1 $O/$n.json || { echo "  $n: SOMETHING IS WRONG"; bad=1; }; }
C=65536
if ! serve mtp --ctx $C --mtp $MTP; then
  kern && { echo "KERNEL ERRORS, stopping here"; exit 2; }
  C=$(grep -oE "at most [0-9]+" $O/serve-mtp.txt | grep -oE "[0-9]+" | head -1)
  [ -n "$C" ] || { echo "no context named; FINISHED with 1"; exit 1; }
  cp $O/serve-mtp.txt $O/serve-mtp-refused.txt
  serve mtp --ctx $C --mtp $MTP || { echo "FINISHED with 1"; exit 1; }
fi
ask full; fin
if serve plain --ctx $C --drafts 0; then ask brief; fin; else bad=1; fi
kern || echo "no kernel errors"
echo "FINISHED with $bad"; exit $bad
