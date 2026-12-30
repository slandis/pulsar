# Handoff: pulsar

State on 2026-12-29: `main` holds all work, including the four-card figures, `--pairs` (two pairs of cards) and the single-token hyper-connection and expert kernels. Muse-Glimmer is on its own branch, `glimmer`, not merged. The README has the design, options and all speeds; this has what it does not.

## What it is

An LLM inference engine and OpenAI-compatible server in Rust and HIP for AMD gfx900 cards. It was called `vega-moe` until
`d2edded`. It runs Qwen4-35B-A3B (all in VRAM) and Qwen3.8-Flash-Next (experts in system RAM, cached on the cards).
Nothing has ever been pushed and there is no remote. pulsar stays AMD gfx900 only: a CUDA backend was tried on a branch in
December 2026 and dropped without merging.

## Machine

- EPYC 7402P (4 NUMA nodes), 247 GiB RAM, 4x WX 9100 16 GB since 2026-12-25 (3 before), all at 150 W. They ran at 170 W
  before; at 200 W one card's temperature became critical.
- HIP index: 0 = c3:00.0, 1 = 83:00.0 (the fourth card), 2 = 43:00.0, 3 = 03:00.0. `--gpus 0,2,3` is the old three. Cargo is in
  `~/.cargo/bin`, which is not on PATH.
- Models: `~/models/unsloth/Qwen4-35B-A3B/UD-Q4_K_XL`, `~/models/unsloth/Qwen3.8-Flash-Next/UD-IQ4_XS`; drafters in
  `~/models/unsloth/Qwen3.8-Flash-Next/MTP`, `~/models/incoai/Qwen3.8-Flash-Next-DFlash2`, `~/models/gufo-org/Qwen4-35B-A3B-DFlash2`, and Qwen4's updated draft
  layer (2026-12-07, downloaded 2026-12-25, sha256 `da9dd83a...8ae265`) in `~/models/Goldd1/Qwen4-35B-A3B-MTP-GGUF`. The UD-Q4_K_XL
  file has the old draft layer: all 30 tensors differ.

## Settings for Flash-Next

Three or four cards: `--gpus all --mtp FILE`, for several users `--parallel 4` (not yet measured on four). Two cards: `--gpus 0,2 --mtp FILE`, at most `--parallel 2`.
Leave `--dflash` out. One card is refused. `--shared-chunk` is 256 by default here, 128 for Qwen4.

## Open

- Card 1 (then 44:00.0; the bus numbers have changed since) hung twice at engine startup on 2026-12-19, before any output; the driver reset it. Cause unknown, not seen
  since. If it happens again: stop using the card, record the engine's state before restarting anything.
- Not tested: Flash-Next on two cards with DFlash 2.
- Tested on 2026-12-19: Flash-Next on two cards with prompts up to 65,322 tokens and `--ctx 65536`, one request at a time. Facts
  found, follow-ups, the context limit and llama.cpp's answer (`ref60k.json`) were all right; speeds are in the README.
- Tested on 2026-12-20: the same with `--parallel 2` and `--ctx 43008`, the most that fits with the draft layer, with prompts up to
  42,630 tokens. Facts, follow-ups, answers against those alone and both conversations at the limit were all right.
- Tested on 2026-12-25 on four cards (`--gpus all`), all passed: `compare` with Qwen4 (`--paths-only --lengths 66`), without
  drafts and with the draft layer of 2026-12-07; with Flash-Next (`--lengths 18`, `handoff/ref/flash_cmp.json`), without drafts
  and with its draft layer, the same three short prompts parting from llama.cpp at its second choice as before; and
  `ref60k.json` (`--mtp`, `--ctx 65536`): all 45 tokens llama.cpp's, read token by token and in chunks (34 min).

## Ideas from ruby-gfx900

`~/ruby-gfx900` (MIT, read only, looked at on 2026-12-25) is another engine for gfx900. It writes Qwen4 at 113 tokens/s without
drafts on two MI25s (its own figures, at 250 W), against pulsar's 68. Not through faster kernels: pulsar's single-token
products read weights at about 350 GB/s (`pulsar verify`), near what a WX 9100 gives, and a token is 14.5 ms of kernels
reading about 4.8 GB, one card after another, so more cards do not write faster. Ruby cuts every matrix of a layer by output
rows over both cards, each expert too, so each card reads half the weights of every token (bit for bit the one-card
result), and exchanges the halves inside long-running kernels through flags in the other card's memory.

- Measured here on 2026-12-25 with `handoff/tools/p2p.hip` (how to build it is at its top): every card has peer access to every other
  and all 16 GiB of its memory visible; copies run at about 8 GB/s each way; a flag passed back and forth between kernels on
  two cards takes 3.7 us a round trip through card memory, 4.1 through pinned host memory. The 25 us of the expert split's
  round trip is therefore mostly pulsar's own (launches, events, the waiting kernel), and a layer split over all four cards,
  with some 80 exchanges a token, looks worth a try. It is a large change.
- Stage 0 of the layer split, measured on 2026-12-25 with `handoff/tools/gather.hip` (build line at its top): four cards
  gather a vector inside one kernel in 7 us a round when each card's share is up to 2 KB (Qwen4's 2048 values), 16 us at
  8 KB (the 8192-wide residual), 44 us at 32 KB, with one block copying (more blocks should help the large ones); through
  pinned host memory 12, 17 and 48 us; as one kernel a round 10, 19 and 47 us. Two cards: 4, 5 and 12 us. A kernel costs at
  least 4.4 us back to back. Estimate from the profile of a token: products and experts a quarter each (at least 4.4 us a
  kernel) 2.9 ms, the kernels every card still runs 2.0 ms, some 200 gathers 1.4 ms: about 6.3 ms a token against 14.5,
  so 125 to 155 tokens/s without drafts against 68.
- Stage 1 (2026-12-25, merged with `--pairs` on 2026-12-26): `--rows` (2 or 4 cards, Qwen4) gives every card a quarter of the rows of
  every expert (some 5 GiB more a card; `--split-from` is then off) and runs each single token's experts on all cards
  (`kernels/rows.h`, `moe_rows` in src/engine.rs): `moe_gup` (the layer's card posts the token, every block posts its rows
  of h to all cards) and `moe_downp` (the others post their rows of y to the layer's card), mailboxes in uncached memory on
  each card, a flag a block, plain stores. Bit for bit the one-card answer: `compare --paths-only --lengths 66` with
  `--drafts 0` matches `--split-from 0` in every number. But no faster: 66.9 to 68.9 tokens/s against 69.8 (with 7 kernels
  a layer, 66.0). Timed with `PULSAR_EVENTS=1` (below), less some 7 us an event pair adds, on the layer's card a layer:
  gate | up 44 to 51 us on one card (10.6 MB, some 240 GB/s), 37 to 38 us split (2.65 MB, some 70 GB/s); down some 30 us
  on one card, some 45 us split with the waits for the others' h and y (27 us on the others). A quarter of the rows is a
  quarter of the blocks, 18 gate | up blocks for 64 compute units, each as slow as before; the trades take the rest. The
  experts are some 3.7 of the 18.1 ms a token takes timed with events, so even a perfect split would give some 85 tokens/s.
  To gain, a card would have to spread its quarter over some 72 blocks again (more waves a row group, fewer columns each),
  which changes the order of the sums (one fma chain a row), so no longer bit for bit; the same could help the one-card
  gate | up kernels (now `moe_guq`, see "A single token's experts" below). The stage-0 estimate is therefore wrong for one token. One bench run hung (a card at 100 %, the others idle) and 8 runs after it did not; cause
  not found, so `--rows` stays experimental. It cannot run under PULSAR_PROFILE, which waits after each launch.
- `PULSAR_EVENTS=1` (src/hip.rs): every launch on a card's main stream is timed between two events, by kernel and card,
  with nothing waiting, so kernels that wait for other cards can be timed; `Gpu::tag` adds a label (`moe_rows` tags " home"
  and " other"). Each launch costs some 7 us more, and writing runs at some 48 tokens/s instead of 70.
- Two pairs (2026-12-26), proposed: cards 0+1 hold layers 0 to 19 and cards 2+3 layers 20 to 39, as two cards do now,
  and within a pair every layer is cut in half across the two cards (ruby's way), so that a token reads half the weights a
  card where today one card reads them all. `handoff/tools/p2p.hip` again: every pair alike (8.1 to 8.4 GB/s, a flag's
  round trip 3.7 to 3.8 us), so which cards pair does not matter. From `PULSAR_PROFILE=1 bench` on four cards without
  drafts (14.6 ms of kernels a token), by what a two-way split does to each part: the large Q8_0 products (the recurrent
  layers' qkv_gate 26.7 MB and ssm_out 8.9 MB, attention's q, k, v and output; 80 of the 161 `mm_8` launches a token)
  some 4.5 ms, halved; the output head 1.08 ms, halved; the experts 3.3 ms (83 us a layer), some 58 us a layer with
  gate | up split by rows and the down by the same columns, so that nothing passes between them (gate | up 38 us as
  measured in stage 1, a down wave one column block, some 15 us, one 8 KB sum 5 us); the hyper-connections' products
  (8192 columns by 260 rows and 256 by 8192) some 2.0 ms, halved only if the residual is split too; `gdn_core`, `attn`,
  `gdn_conv` 1.6 ms, of which `gdn_core` does not shrink by heads (a block a head, 32 blocks for 64 units) but does by the
  rows of each head's state, which are updated apart; some 2.0 ms of small kernels (router, top 8, combine, norms, prep)
  that both cards would run in full; 2 exchanges of 8 KB a layer, some 0.4 ms. In all 9.8 to 11.3 ms a token, some 88 to
  100 tokens/s against 70, near ruby's 113 on two MI25s. Four ways would halve the large products again but not the
  some 4 ms of small kernels and the floors, which is why stage 0's estimate was too high. Step 1: the large products
  and the head only, some 80 tokens/s.
- Two pairs, step 1 (`--pairs`, 2026-12-26, on main): cards 0+1 hold layers 0 to 21, 2+3 layers 22 to 39 and the
  head, each card of a pair all its pair's weights (11.0 to 11.2 GiB). For a single token the large products (qkv_gate,
  ssm_out, attention's qkv and output) and the head are cut by row groups: `mmp_*` (kernels/pair.h) writes each block's
  rows also into the other card's uncached mailbox and raises a flag a block (release, system scope); `pair_take` waits
  for the other card's flags and copies its rows in. Two mailboxes alternate by count, so no card overwrites what the
  other has yet to read. The host queues the two cards of a pair layer by layer. Windows, prompts and drafts run whole on
  both cards (the draft layer, on the last card only, never splits). Bit for bit as `--gpus 0,2` (200 tokens of `run`,
  `compare --paths-only --lengths 66` with and without the draft layer). Writing without drafts 78.0 / 76.8 / 72.0
  tokens/s after 128 / 1024 / 4096 tokens against 69.3 / 67.8 / 63.9 on four cards; with drafts (`pulsar drafts`) 100.4
  new, 149.2 repeating against 111.5 and 170.7, since windows are not cut and the four-card window expert split is off;
  reading 944 / 1503 / 1722 against 1151 / 2366 / 3066 (two stages, not four). PULSAR_PROFILE cannot run with pairs.
- Two pairs, windows: windows of 4 and 8 split the same products (a window is one token block, so the other card's
  rows are one stretch; `pair_send` copies a block's rows in 16 bytes a lane: storing each row's TB values straight to
  the other card, words 4 TB bytes apart, made split windows slower than whole ones). The head stays whole for windows.
  A window's experts: `pair_strike` deals its different experts out by number, the first two to card 1 (card 0 has the
  shared expert, Q8_0, some two experts' weight), then by turns, so an expert's picks stay on one card; `pair_rows`
  swaps the rows of jy each card made, and both sum all picks: bit for bit (dealt by parity card 0 had more, 21.4 ms
  for a window of 4 against 20.4). Still as `--gpus 0,2` in every number of `compare`, with and without the draft
  layer. Windows of 1 / 4 / 8 tokens 13.0 / 20.4 / 30.9 ms against 14.6 / 20.2 / 28.4 on four cards; with drafts 112.6
  new, 168.9 repeating, 222.2 numbered against 111.5, 170.7, 235.6; without 78.9 / 76.8 / 71.4 after 128 / 1024 / 4096
  tokens. Half a product is not half the time: half of ssm_out is 16 blocks on 64 compute units, half of qkv_gate 97
  (one token: in 46.5 us, out 27.9 with events). 16 shorter waves were worse for the inputs (130 us for one token) and
  3 to 6 us better for the outputs, at the price of the order of the sums: dropped.
- Two pairs, a single token's experts: by rows. `moe_gu1p` makes half the row groups of every pick's gate | up and sends
  them (`pair_take_h` brings the other half of h), then `moe_down1p` half of y's row groups from the whole h, which
  `pair_take` brings over: bit for bit, `compare` still as `--gpus 0,2` with and without the draft layer. A token 12.2 ms
  against 13.0; without drafts 83.7 / 81.6 / 72.9 tokens/s after 128 / 1024 / 4096 tokens (four cards 69.3 / 67.8 /
  63.9); with drafts unchanged (112.6 new, 168.7 repeating, 219.8 numbered). Gate | up 52 -> 33 us a launch, down only
  37 -> 33 (half is 16 blocks); down whole on both cards, one swap fewer, came out even, within the noise of a few
  tokens/s between runs. Left on a token: the split mixer products (37 us each), the hyper-connections' products, which
  both cards make whole (splitting them means splitting the 8192-wide residual), and the swaps (some 10 us a launch
  with events).
- Two pairs, prompts on four stages (2026-12-26, on main): a prompt pass (16-token blocks) runs as on four
  cards, card 0 the first half of pair 0's layers, card 1 the second (`Card::forward`'s `half`; card 1 now has an
  inbox too), and chunks are sized for four stages again. `pair_dirty` keeps the tokens read so; before the next pass
  of both cards of a pair, and before a snapshot is saved, `sync_pairs` has each card send the other its half's
  recurrent states (s, both conv and both inp buffers), the engram layer's past inputs (`hist`) and the attention
  caches' rows of those tokens (rounded out to 4, as `copy_start`), and the other's stream waits for it. The draft layer
  now runs on the last card only: card 2 has it too, as card 3's twin, and on four stages it took the place of the
  residual card 2 hands on. Without `hist` the twins drifted apart and then hung in `pair_rows`, as they no longer
  dealt out the same experts. `compare --paths-only --lengths 66` with and without the draft layer as `--gpus all
  --split-from 0` in every number (same chunks). Reading 1156 / 2342 / 3040 / 3415 tokens/s for 128 / 1024 / 4096 /
  16384 tokens against 1152 / 2349 / 3041 / 3390 there (before: 949 / 1585 / 1732); writing without drafts 82.0 / 81.3
  / 75.8 / 74.8 against 66.3 / 67.8 / 63.9 / 63.1; with drafts 112.6 new, 165.6 repeating, 223.0 numbered.
- Chunk sweep (2026-12-26, on main), four cards, Qwen4: `chunk_for` takes sqrt(root n / 3) tokens a chunk,
  at most `--chunk`. Root 48 instead of 32: 1569 / 2011 / 2472 / 2858 / 3073 / 3272 / 3406 tokens/s read for 256 / 512 /
  1024 / 2048 / 4096 / 8192 / 16384 tokens against 1567 / 1959 / 2349 / 2811 / 3003 / 3172 / 3430 (2 to 3 runs each; runs
  of one setting differ by some 1%). 8, 16, 64, 128 and 256 worse somewhere and better nowhere (64: 256 tokens 4% slower).
  `--chunk` 1024 or 2048 level or 1 to 4% slower at 16384 and 32768 tokens: 512 stays. Flash-Next's root (80) not swept.
  The new chunks made `compare` fail with `--pairs` ("windows do not predict", layer 11 just after a save and resume):
  not the engine (the windows' figures were those of four cards) but its records of the experts, which a pair's second
  card kept on itself on four stages, so a layer's records went out of order; they now go with the pair's first card.
  Pairs still as `--split-from 0` in every number.
- Bigger expert jobs for prompts (2026-12-26), counted, not built: `moe_jobs` gives an expert a job of up to 16 of a
  chunk's picks, and each job reads and decodes the expert's weights. Counted on four cards in 256-token chunks (a
  4096-token prompt at root 48): on real text (README, ARCHITECTURE, src/engine.rs, kernels/engine.hip through `pulsar
  score --before 4096`; 10240 layer-chunks) 2048 picks a layer and chunk go to 147 different experts in 227 jobs, 176.5
  with jobs of up to 32; 49% of the picks come after their expert's 16th, 71 experts have 1 to 4 picks and 24 have 5
  to 8, and one expert is picked by all 256 tokens in every chunk. On bench's made-up ids routing is narrower: 96
  experts, 193 jobs (137 of 32), 67% past the 16th. Jobs of one expert run back to back, so the second likely finds the
  weights in the 4 MB L2; jobs of 32 would mostly save decoding the weights again, some 10% of the expert kernels if
  decoding is half of a job, so some 4% of reading (the experts are some 36% of it), nothing on writing. Not worth it:
  `moe_gu16` and `moe_down16` hold a job's 16 inputs in 64 scalar registers, and two sets sharing a decode would need
  128 of gfx900's 102, so the inner loop would have to be rebuilt.
- Fusing the small prompt kernels (2026-12-26), tried and dropped. Reading 4096 tokens on four cards is some 1000 us of
  kernels a token (events): `to_half` 3.0% (3376 launches, some 5 a layer and chunk), `hc_combine_16` 3.1%,
  `copy_words` (the residual through host memory) 1.7%, `hc_lo` 1.6%; `hc_mix` 4.1% is a product. Tried: `hc_mix`
  leaves `mixed` also in halves as `to_half` would (bit for bit, `compare` unchanged), so the mixer's input products and
  the router go straight to `mm_half`; `hc_lo` then needs buffers of its own. 1280 fewer `to_half` launches, but those
  were the cheap ones (2048 columns): `to_half` 29.8 -> 24.9 us a token, `hc_mix` 41.3 -> 47.5 with wave 0 making the
  halves (16 maxima over the lanes) and 44.6 with each wave 4 tokens. Net some 1.6 us of 1000; bench 1571 / 2474 / 2986
  to 3073 / 3428 tokens/s for 256 / 1024 / 4096 / 16384 against 1569 / 2472 / 3073 / 3406: noise. Prompt kernels are
  queued well ahead and stream memory back to back, so a fusion saves a launch but not the traffic. The `to_half` left
  are `xr`'s (8192 columns), which in `hc_combine` would add some 25% to what it writes.
- Bigger tiles for the prompt products (2026-12-26), tried and dropped. `mh_8_4` (Q8_0 in halves) is a third of
  reading: some 3.4 GFLOP a token in 315 us, some 10.8 TFLOP/s while it runs, 44% of gfx900's packed 16-bit peak.
  `mh2` (two token blocks a block: a wave decodes 8 weights, then takes them through block A's inputs and block B's in
  the same scalar registers, every sum in the same order, bit for bit) halves the decoding and the weights' reads, and
  was no faster: `mh2_8_4` 412.9 us a launch against 403.7, `mh2_0_4` 142 against 85; reading 1407 / 2361 / 3055 /
  3425 tokens/s for 256 / 1024 / 4096 / 16384 against 1573 / 2480 / some 3040 / 3421 (fewer blocks, and 76 VGPRs, 3
  waves a SIMD against 4). So these products are bound neither by decoding nor by the weights, but by latency, likely
  the wait for the scalar loads of the inputs every 8 columns. Occupancy helps a little: `mh`'s cross-wave sum in two
  halves of 8 tokens (8 KB of LDS instead of 16, 5 waves a SIMD instead of 4, the sums in the same order) read 3087 /
  3427 against some 3040 / 3420 (1.5% at 4096, nothing clear elsewhere): not kept. Next to try, if anything: the
  inputs staged in LDS so that their loads can be issued ahead, a larger rewrite of the loop.
- A single token's hyper-connection step (2026-12-29, on main), three cards, Qwen4. With `PULSAR_EVENTS` a
  token's 81 steps were `hc_combine` 9.9 us, the down product (320 x 8192, 2.8 MB) 19.3 and `hc_up_8_1` (2.2 MB) 20.4.
  Kept: `hc_up` on two waves a stream for one token as for windows (`hc_halves`), and `hc_step_8_1`, the combine, the
  down product and `hc_up` in one launch of 32 blocks with two grid barriers (`grid_bar`: a count that only grows; all
  32 blocks must be resident at once, which 64 compute units give; a barrier gives up after some 0.25 s rather than hang).
  Its combine sums squares as `hc_combine_1` does, so `compare --paths-only` prints the same to the bit with the step and
  with the three kernels. Not for the last layer's Q5_K step, whose inject is a matrix of its own. Writing 128 / 1024 /
  4096: 70.7 / 68.9 / 64.7 against 69.1 / 67.4 / 63.5 on main (two rounds each); reading the same; Flash-Next the same.
  Alone, on random weights: the three kernels 25.0 us back to back, the step 23.1 (down some 12, up 9.4, combine 1.7,
  launch and barriers 4.5); a kernel boundary costs only some 1 us more than a grid barrier. Dropped, all slower: the down
  product on 16 waves (`mf`, 19.3 to 32 us a launch; writing 69 to 64.5); its columns cut into 2, 4 or 8 parts that `hc_up`
  adds (writing 68.6 / 68.0 / 65.6 at 128 against 69.3); the up weights touched into L2 by the 12 blocks idle during the
  down product (22.1 us alone, but writing 0.5 tokens/s slower) and the down weights during the combine (26.2 us; touching
  a word of every 64 bytes takes as long as reading them all). What is left is memory latency: bursts of 2 to 3 MB come
  at some 250 to 280 GB/s, so these steps are near their floor.
- A single token's experts (2026-12-29, on main), three cards, Qwen4. Timed alone on the model's own experts
  (500 launches back to back; the trial timing is not kept): `moe_gu1` 41.4 us for Q4_K | Q8_0 (11.7 MB, some 285 GB/s),
  47.4 for Q5_K; `moe_down1` some 29.5 for Q5_K and Q6_K. Kept: `moe_guq` (`kernels/wide.h`, from branch `wide-gu`), each
  row group's gate | up over two blocks, 40.0 and 45.1 us; and `moe_down2`, the down rows over two blocks a row group
  (`moe_down1` had 32 blocks for 64 compute units), 23.9 us for Q5_K and 26.1 for Q6_K (some 290 to 307 GB/s), the
  second block of a pair adding the two halves. Writing 128 / 1024 / 4096: 71.4 / 69.6 / 65.6 against 70.3 / 68.6 / 64.5
  (two rounds each; `moe_down2` alone some 1%); reading the same; Flash-Next (which takes `moe_down2` but not `moe_guq`)
  the same. The sums come in another order: `verify` now checks Qwen4's experts too (3.8e-7 to 5.2e-7 from scalar sums
  against 5.0e-7 to 7.4e-7 before), and in `compare --paths-only --lengths 66` windows and single steps part at a near
  tie between experts at token 574 of 1036 (21 other best tokens after it; all 20545 steps with inputs as good as equal
  agree). Dropped: the loads of 256 columns issued at once in `unpack256` for the K types (72 VGPRs, writing 66.7
  against 70.8) and a cell ahead (47 VGPRs, 66.8; alone 44.5 us against 41.4, the same answers): these kernels are not
  bound by the wait for memory. Without the shared expert (Q8_0, 2.2 MB) `moe_gu1` takes 32.5 us, so it goes with the
  bytes, not with its slowest block.
- Smaller ones: copying that goes on after a break with 2 matching tokens, and carries a renamed word into later copies; a
  layer's router, experts and sum in one kernel; HIP graphs (1 to 2%); several requests' tokens in one pass, for serving.
- Taken: the updated draft layer for Qwen4, and copying that also searches the prompt without its line numbers (README).
- Tried and dropped on 2026-12-25: more than 3 drafts (a window of 5 tokens costs 25.7 ms against 20.0 for 4, so 4 to 6 drafts
  were slower) and copied windows of 16 tokens. The latter need a 32-bit path for 16 tokens through the experts, the
  recurrence and the attention (the 16-token kernels are the prompt's, in 16 bits), and a pass of 16 costs about twice one of
  8 (a Q8_0 product 157 against 104 us; up to 144 experts against 72), which leaves little to gain. Worth another look
  with the layer split.

## Learned the hard way

- Never remove the waits between cards: that hung a card.
- The kernel moving memory the cards can reach freezes them; the memory policy and `HSA_USERPTR_FOR_PAGED_MEM=0` prevent it.
- An expert cache needs slots for a third of a layer's experts (see `cache_plan` in `kernels/cache.h`).
- Copying more experts at once, or prompt steps above 512 (`--chunk`), did not make Flash-Next faster.
- Where a prompt is split into steps changes its logits a little, and at times a lot: 700 tokens read as 600 + 100 were KL 0.076
  from those read in one go on two cards, without any snapshot. So `compare` holds a resumed conversation against the same steps
  without the snapshot, to the last bit, and only prints how far one read in full is.
- Windows of drafts and single steps may part at near ties between experts. `compare` tells that from bugs; do not loosen its
  limits.
- `cargo test --release` does not rebuild `target/release/pulsar`.
- The API key variable is `PULSAR_API_KEY`; the old `VEGA_API_KEY` is ignored without a warning.

## How we work

- New work goes on a branch. Commit, merge and push only when the user says so. `session.dat` is not ours: never commit it.
- No global git identity: take name and email from `git log -1`, and pass them with `git -c user.name=... -c user.email=...`.
- `ref/` is read only. Runs on the cards go strictly one after another, with nothing else running while speed is measured.
- Check for running engines first (`pgrep -x pulsar`), and never stop the user's server.
- No `rm` with variable paths in scripts.

## Tests kept in `handoff/`

Scripts start their own server on port 18093 and write to `handoff/measure-out/`. Builds and unit tests come first:
`cargo build --release`, `cargo test --release` (9 tests).

- `handoff/tools/single.sh`: MTP against MTP with DFlash 2, one request at a time (10 min)
- `handoff/tools/par2.sh`: parallel requests on two cards (15 to 20 min)
- `handoff/tools/longpar.sh`: long prompts with `--parallel 2` on two cards, at the longest context that fits (about 20 min)
- `handoff/tools/shared.sh`: `--shared-chunk` sizes (15 to 20 min)
- `pulsar compare -m MODEL --gpus all --drafts 0 --lengths 18 handoff/ref/flash_cmp.json`: every path against the others, and
  Flash-Next's answers against llama.cpp's. For Qwen4 add `--paths-only` and use `--lengths 66`; the answers in the file are
  Flash-Next's.
- `handoff/measure-out/long/ref60k.json`: llama.cpp's answer to a prompt of 59,990 tokens, which took it 30 minutes.
  `compare` also reads it a token at a time, about half an hour.
- `handoff/measure-out/par/plain.json`: Flash-Next's answers to the eight test prompts without drafts; all setups gave the same.
  One prompt contains `src/sample.rs`, so a change to that file changes its answer.
- `handoff/tools/fref.py`, `long_ref.py`: make new references with a running `llama-server`.
