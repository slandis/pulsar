# Handoff: pulsar

State on 2026-12-25: `main` at `3cca703`, four-card figures on the branch `four-cards`. The README has the design, options and all speeds; this has what it does not.

## What it is

An LLM inference engine and OpenAI-compatible server in Rust and HIP for AMD gfx900 cards. It was called `vega-moe` until
`d2edded`. It runs Qwen4-35B-A3B (all in VRAM) and Qwen3.8-Flash-Next (experts in system RAM, cached on the cards).
Nothing has ever been pushed and there is no remote. pulsar stays AMD gfx900 only: NVIDIA work went to a separate project,
`~/lumen`, cloned on 2026-12-22 from the branch `cuda` here (a CUDA backend beside HIP, never merged; keep or delete it).

## Machine

- EPYC 7402P (4 NUMA nodes), 247 GiB RAM, 4x WX 9100 16 GB since 2026-12-25 (3 before), all at 150 W. They ran at 170 W
  before; at 200 W one card's temperature became critical.
- HIP index: 0 = c3:00.0, 1 = 83:00.0 (the fourth card), 2 = 43:00.0, 3 = 03:00.0. `--gpus 0,2,3` is the old three. Cargo is in
  `~/.cargo/bin`, which is not on PATH.
- Models: `~/models/unsloth/Qwen4-35B-A3B/UD-Q4_K_XL`, `~/models/unsloth/Qwen3.8-Flash-Next/UD-IQ4_XS`; drafters in
  `~/models/unsloth/Qwen3.8-Flash-Next/MTP`, `~/models/incoai/Qwen3.8-Flash-Next-DFlash2`, `~/models/gufo-org/Qwen4-35B-A3B-DFlash2`.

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
