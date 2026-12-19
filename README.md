# vega-moe

An inference engine and OpenAI-compatible server in Rust and HIP for AMD gfx900 cards (Radeon Instinct MI25, Radeon Pro
WX 9100). It runs Qwen4-35B-A3B, splits it over the installed cards, and keeps the 10.7 GiB engram table in system RAM.

## Build and run

Needs Rust, `hipcc` and the HIP runtime. rocBLAS is not used.

    cargo build --release
    vega-moe serve    -m MODEL_DIR --gpus all            # http://127.0.0.1:8080/v1
    vega-moe run      -m MODEL_DIR --gpus all "Hello"
    vega-moe bench    -m MODEL_DIR --gpus all
    vega-moe drafts   -m MODEL_DIR --gpus all            # writing speed on real prompts, with and without drafts
    vega-moe verify   -m MODEL_DIR                       # matrix kernels against a scalar reference, and their speed
    vega-moe compare  -m MODEL_DIR --gpus all REF.json   # greedy token ids against another engine's
    vega-moe draft-log -m MODEL_DIR --dflash FILE        # every drafter's guesses at every position, to choose rules from
    vega-moe tokenize -m MODEL_DIR < texts.json

`--gpus all` ignores `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES`; without `--gpus` they apply. Other options:
`--ctx`, `--chunk`, `--snapshots`, `--drafts 0` (no drafting), `--lookup 0` (no copying), `--engram-mmap` (leave the table in its file, in the page cache), `--threads N` (CPU threads that prepare the input, 8 by default; loading uses every core), `--low-cpu` (sleep while waiting for the cards); for `serve` also
`--host`, `--port`, `--api-key`, `--parallel N` (requests worked on at once, 1 by default), `--shared-chunk`. `VEGA_PROFILE=1` with `bench` prints the time of every kernel.

The server has `/v1/chat/completions` (streaming, reasoning, tool calls), `/v1/completions`, `/v1/models` and `/health`.

## How it works

- Each card holds a contiguous run of layers, chosen so that the fullest card holds as little as possible. While a prompt
  is read the cards overlap on successive chunks; a single token passes through them in turn.
- With 3 or more cards, a window runs its experts on all of them at once (`kernels/share.h`). Each card also holds its share
  of the other cards' experts, 4.3 to 4.6 GiB with 3 cards. The layer's card posts the tokens in host memory and raises a
  flag, the others wait for it in a kernel and post their sums back: about 25 us a round trip for one token, where HIP's
  copies and events take 45 between two cards. Single tokens are not split: a third of the experts takes over half the
  time. `--split-from 0` turns this off and saves the memory; it is off by itself where the experts do not fit (2 cards).
  If a card does not answer, the request fails after about 20 s and the next one starts clean.
- With `--parallel` above 1, each request has its own caches and their passes follow each other through the cards, so that the
  cards work on different requests at the same time; a pass still holds one request's tokens only. Answers are the same as
  alone, but for the rounding of prompts read in smaller steps (below). Memory for every request is set aside at the start, which can shorten the default context. The experts are not
  split then unless `--split-from` is given: that would take most of the context and only helps while one request is
  alone. With DFlash 2 the last card gets two layers fewer, to make up for the drafter's time. A follow-up goes on from its
  saved state.
- Waits for the cards spin; with `--low-cpu` they sleep. HIP never reuses the signals of a stream that has loaded weights, nor,
  while waits sleep, those its own copies between card and host or card and card take. Each signal can hold one of the 4096
  events the kernel driver gives a process to wake threads with, and without any left sleeping threads spin too. So the
  stream is made anew once the weights are loaded (`Gpu::loaded`), every pass copies with a kernel (`copy_words`), and cards
  hand over through system RAM. Either way one thread of the HSA runtime takes most of a core while there is work; with
  `--low-cpu` because its wait for events returns at once.
- Several prompts are read one at a time, the one with the least left first, so that each gets its answer as early as possible
  and writers are held up by one only. After waiting 30 s a prompt goes before shorter ones.
- A beginning shared by different conversations is read once. The recurrent layers can only go on from a saved state, so
  reading stops once to keep one where the system prompt and the tools end, and where the prompt parts from a conversation
  the cards hold (which helps from the third such request on). Another conversation copies that state and the K/V up to it,
  on the cards. Requests that arrive while such a beginning is being read wait for it. It is found as long as a snapshot
  (`--snapshots`) and a conversation that starts with it remain, and from 256 shared tokens on. Text that changes early in
  the system prompt, such as the time, prevents it.
- Weights keep the GGUF's exact values, rearranged so that each lane of a wave owns a row (`src/pack.rs`, `kernels/common.h`).
- The host picks 16 engram rows a token by hash and sends them to the first card.
- Drafting: the model's own draft layer (MTP, on the last card) guesses up to 3 tokens ahead, and the model checks them in
  one window. A guess stands only when it is the token the model picks itself, so drafts change the speed and not the
  distribution of answers. Rounding differs a little between a window and single tokens, so a near-tie can fall the other
  way. A window of 2 to 4 tokens costs about 1.5 single steps, one of 5 to 8 about 1.9 to 2.2; `--draft-min` and
  `--draft-gain` say when the layer's guesses are worth one.
- Copying: when the last 3 or more tokens have occurred before in the conversation, the text that followed them there is a
  second source of guesses. It is used only when the draft layer's first guess agrees with it: 3 tokens, or 7 when 8 or
  more tokens match. `--drafts 0` turns this off too.
- DFlash 2 (`--dflash DRAFTER.gguf`, optional): a small model that guesses up to 7 tokens in one go, from what layers 20, 24,
  28, 32 and 36 feed their mixers (`src/dflash.rs`, `kernels/dflash.h`). The draft layer still gives the first guess; only
  where it gives that guess a chance of 0.8 or more (`--dflash-from`) the drafter runs too, and as many of its guesses are
  tried as are expected to pay for the window. It needs up to 0.5 GiB more on the last card.
- A window reads each expert's weights once for up to 4 of the tokens that picked it (8 tokens pick about 35 different
  experts, not 64), and small matrix products are cut into more, shorter waves: their time is that of one wave.
- Taking guesses back costs no copies: the recurrent state stays at the last confirmed token and the next run first
  applies the tokens that stood (`gdn_core` in `kernels/engine.hip`).
- Copies of the recurrent state let a follow-up message continue without reading the conversation again.

## Measured

3x WX 9100 at 150 W, Qwen4-35B-A3B-UD-Q4_K_XL. Writing, tokens/s, up to 256 tokens a prompt (`vega-moe drafts`):

| prompt | no drafts | draft layer | with copying | with copying, temperature 1 | with copying and DFlash 2 | the same, experts split |
|---|---|---|---|---|---|---|
| story | 68 | 78 | 76 | 75 | 79 | 81 |
| explanation | 68 | 85 | 83 | 85 | 98 | 105 |
| code | 69 | 107 | 106 | 103 | 139 | 157 |
| arithmetic | 69 | 101 | 100 | 99 | 134 | 151 |
| JSON | 66 | 121 | 134 | 130 | 177 | 204 |
| Chinese prose | 68 | 76 | 74 | 72 | 76 | 79 |
| **new text, all** | 68 | 92 | 92 | 90 | 106 | 114 |
| rename in a file | 67 | 107 | 202 | 191 | 206 | 254 |
| extend a class | 68 | 104 | 149 | 176 | 176 | 196 |
| summary of a document | 67 | 91 | 102 | 90 | 113 | 124 |
| quotes from a document | 66 | 99 | 127 | 118 | 138 | 161 |
| **repeating text, all** | 67 | 101 | 141 | 135 | 155 | 177 |

Only the last column has the experts split. Split, at temperature 1: 108 (new) and 166 (repeating). Split without DFlash 2:
99 and 160; in the same session neither split nor DFlash 2: 93 and 142.

The copying rule was tuned on these prompts. On a separate conversation, without drafts and with copying: adding comments
to a file 61 and 170, returning that code again 64 and 207, a short question about it 63 and 94.
Two cards, with copying: 92 for new text, 141 for repeating text.

DFlash 2 is the Q4_K_M file; in the same session the engine without it wrote 93 and 143 (new, repeating). At temperature 1
with it: 101 and 149, without 91 and 136. Two cards with it: 106 and 155. A pass of the drafter takes 3.2 ms; the BF16 file
guesses little better, takes 4.1 ms and is no faster overall (103 and 156). The rule was chosen on 20 prompts, half of them
not in this table. The separate conversation above: 178, 206 and 93 with it, 160, 207 and 96 without; 195, 238 and 98
with the experts split as well.

A single token takes about 16.4 ms, a window of 4 about 25.6 ms, one of 8 about 34.4 ms; with the experts split 21.6 and
30.2 ms. Plain reads reach about 340 GB/s on this card, which bounds the large products.

`vega-moe compare` also measures how far windows and single steps are apart, next to a yardstick: two single-step runs that
differ only in how the prompt's beginning was read. Over 1052 tokens the best token differed 9 times with windows and 2
times in the yardstick, always at near-ties (at most 0.08 logits). With the experts split: 3 times, at most 0.02.

Several requests at once (`serve --dflash`, three cards at 170 W, clients sending nine mixed prompts with answers of up to 200
tokens; the total includes reading the prompts):

| | total tokens/s | each while writing | first text after |
|---|---|---|---|
| default, 1 client | 93 | 103 | 0.26 s |
| default, 3 clients | 94 | 103 | 3.8 s |
| `--parallel 6`, 1 client | 87 | 96 | 0.27 s |
| `--parallel 6`, 2 clients | 125 | 86 | 0.38 s |
| `--parallel 6`, 3 clients | 160 | 71 | 0.42 s |
| `--parallel 6`, 4 clients | 172 | 61 | 0.51 s |
| `--parallel 6`, 6 clients | 173 | 38 | 0.67 s |

CPU use with `--parallel 4`, in % of one core:

| | default | `--low-cpu` | its speed |
|---|---|---|---|
| 1 writer | 185 to 204 | 116 to 124 | up to 7% lower |
| 4 writers | 199 to 201 | 130 to 141 | about 3% lower, close to the variation between runs |
| reading 16000 tokens | 202 to 204 | 110 to 113 | the same |

A long prompt slows the others down while it is read, so it is read in steps of at most `--shared-chunk` tokens (128) while
any of them is writing. With `--parallel 4`, three writers and a prompt of 16647 tokens, which takes 7.0 s alone; the writers'
speed and pauses are those during the reading, 74 tokens/s each without it:

| step | each writer, tokens/s | usual pause | prompt |
|---|---|---|---|
| 512 | 8 | 270 ms | 9.9 s |
| 256 | 15 | 155 ms | 10.9 s |
| 128 | 24 | 99 ms | 13.9 s |
| 64 | 34 | 69 ms | 19.1 s |
| 32 | 41 | 59 ms | 32.5 s |

The longest pauses at 128 were 160 to 300 ms. The steps change the rounding, so a prompt read beside writers can get a
differently worded answer than alone. It does not predict text worse: after prompts of 8192 tokens, 6656 tokens cost 0.7013
nats each with steps of 128 and 0.7020 with the usual ones.

Several such prompts beside three writers (`--parallel 6`) leave these at 24 to 25 tokens/s each, as they are read one at a
time: three have their first text after 14, 29 and 43 s. Taking turns they would all have it after 30 s, with the writers at
12. Four without writers: 8, 16, 24 and 32 s. Against three clients that kept sending prompts of about 3000 tokens, a long
one had its first text after 38 s, and after 70 s without the limit on waiting.

Shared beginnings (`--parallel 4`, system prompts of about 10000 tokens, a different question each): the first request has its
first text after 4.3 s, the next ones after 0.1 s instead of 4.3. Four at once have theirs after 4.8 s instead of 17 to 19,
and all four answers of up to 60 tokens are done after 5.9 s instead of 19.7.

Reading, tokens/s (`vega-moe bench`), three cards:

| prompt tokens | 256 | 512 | 1024 | 2048 | 4096 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|
| | 1288 | 1564 | 1939 | 2186 | 2302 | 2492 | 2487 |

Single runs; the first prompt after a start is slower (1024 tokens: 1444). Prompts are read with matrix products in packed
16-bit floats, which the cards do twice as fast as 32-bit ones, and in chunks that grow with the prompt up to `--chunk`.
Writing stays in 32 bits. The rounding is far smaller than that of the model's 4-bit weights, but it changes which of two
nearly tied experts is picked: with the beginning of a prompt read the two ways, the best token differed 47 times in 1052,
at most 0.8 logits apart (2 times with 32-bit reading). It does not predict text measurably worse: after prompts of 1024
tokens, 8832 tokens of documents and code cost 1.7721 nats each, against 1.7707 with 32-bit reading (difference 0.0014 +-
0.0017; `vega-moe score FILE` measures this). `vega-moe verify` checks that no sum of the model can overflow.
Loading takes about 14 s with them split, 8 s without.

## Limits

- Only the geometry of Qwen4-35B-A3B; other models are refused at load. At least two 16 GB cards.
- One request at a time unless `--parallel` says otherwise; more wait in a queue.
- Text only: the vision file (mmproj) is not used.

The math follows `ref/mi-scream` (kernels) and llama.cpp's qwen4exp graph; the code is new.
