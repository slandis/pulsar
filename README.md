# pulsar

An inference engine and OpenAI-compatible server in Rust and HIP for AMD gfx900 cards (Radeon Instinct MI25, Radeon Pro
WX 9100). It runs Qwen4-35B-A3B and Qwen3.8-Flash-Next, splits them over the installed cards, and keeps the engram table
(10.7 and 26.8 GiB) in system RAM. Flash-Next's experts live in system RAM too and take turns on the cards.

## Build and run

Needs Rust, `hipcc` and the HIP runtime. rocBLAS is not used.

    cargo build --release
    pulsar serve    -m MODEL_DIR --gpus all            # http://127.0.0.1:8080/v1
    pulsar run      -m MODEL_DIR --gpus all "Hello"
    pulsar bench    -m MODEL_DIR --gpus all
    pulsar drafts   -m MODEL_DIR --gpus all            # writing speed on real prompts, with and without drafts
    pulsar verify   -m MODEL_DIR                       # matrix kernels against a scalar reference, and their speed
    pulsar compare  -m MODEL_DIR --gpus all REF.json   # greedy token ids against another engine's
    pulsar draft-log -m MODEL_DIR --dflash FILE        # every drafter's guesses at every position, to choose rules from
    pulsar tokenize -m MODEL_DIR < texts.json

Qwen3.8-Flash-Next has its draft layer in a file of its own: add `--mtp mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`.
Qwen4-35B-A3B carries one in its GGUF, but Qwen updated those weights on 2026-12-07, after unsloth's UD files were made:
add `--mtp mtp-Qwen4-35B-A3B-1207-Q8_0.gguf` (873 MiB, from `Goldd1/Qwen4-35B-A3B-MTP-GGUF` on Hugging Face, Qwen's
`mtp.*` tensors of commit `e45bb9529f2e` in Q8_0) for drafts that hold more often. The file holds the draft layer alone.

`--gpus all` ignores `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES`; without `--gpus` they apply. Other options:
`--ctx`, `--chunk`, `--snapshots`, `--drafts 0` (no drafting), `--lookup 0` (no copying), `--engram-mmap` (leave the table in its file, in the page cache), `--threads N` (CPU threads that prepare the input, 8 by default; loading uses every core), `--low-cpu` (sleep while waiting for the cards); for `serve` also
`--host`, `--port`, `--api-key`, `--parallel N` (requests worked on at once, 1 by default), `--shared-chunk`; `--pairs` with
four cards and Qwen4-35B-A3B (below). `PULSAR_PROFILE=1` with `bench` prints the time of every kernel, waiting for each
launch; `PULSAR_EVENTS=1` times them with events instead, without waiting, which also works where kernels wait for other
cards (`--pairs`). `--rows` (2 or 4 cards, Qwen4) is an experiment: no faster, and one run of it hung.

The server has `/v1/chat/completions` (streaming, reasoning, tool calls), `/v1/completions`, `/v1/models` and `/health`.

## How it works

- Each card holds a contiguous run of layers, chosen so that the fullest card holds as little as possible. While a prompt
  is read the cards overlap on successive chunks; a single token passes through them in turn.
- Qwen3.8-Flash-Next: all 512 experts of every layer (56 GiB in the UD-IQ4_XS file) are kept in pinned system RAM, and every
  layer has room for some of them on its card, about 60% with 3 cards and 40% with 2. A kernel compares the router's picks with what is there,
  gives the missing ones the places of those picked least of late, and another copies them from system RAM (`kernels/cache.h`).
  The CPU takes no part, so passes are still handed out ahead. While a prompt is read, a second stream does the copying and the
  card meanwhile works on the experts it has, which with 3 cards are those of more than 9 in 10 picks. Only 8 blocks copy then: more of them
  hold the other work up until nothing is gained. A prompt step that picks more experts than there are places does its work in
  rounds, for which the places must hold a third of the experts. They get the memory that is left after
  everything else: a longer `--ctx`, `--parallel` and `--snapshots` take from them. The kernels are compiled once for each
  model's sizes, and the model chooses at load (`Geo` in `src/model.rs`). Its experts are not split between the cards.
- The kernel moving or unmapping memory that the cards can reach makes the driver stop all their queues, for up to seconds. So
  the engine keeps NUMA balancing off itself with a memory policy of its own, and has ROCm take that memory from the driver
  (`HSA_USERPTR_FOR_PAGED_MEM=0`). A policy set with `numactl` and a value set for the variable are left as they are.
- With 3 or more cards, a window of Qwen4-35B-A3B runs its experts on all of them at once (`kernels/share.h`). Each card also holds its share
  of the other cards' experts, 4.3 to 4.6 GiB with 3 cards. The layer's card posts the tokens in host memory and raises a
  flag, the others wait for it in a kernel and post their sums back: about 25 us a round trip for one token, where HIP's
  copies and events take 45 between two cards. Single tokens are not split: a third of the experts takes over half the
  time. `--split-from 0` turns this off and saves the memory; it is off by itself where the experts do not fit (2 cards).
  If a card does not answer, the request fails after about 20 s and the next one starts clean.
- `--pairs` (four cards, Qwen4-35B-A3B): cards 0 and 1 hold the first 22 layers and cards 2 and 3 the rest and the head,
  each card all of its pair's weights, as two cards would. Within a pair the two cards run the same layers, and each
  makes half of every large product (the recurrent layers' and attention's inputs and outputs, and a single token's
  head) and half of the experts: a single token's by rows, a window's by expert. Each card stores its half straight into
  the other's uncached memory and raises a flag a block there; a small kernel waits for the other's flags and copies its
  half in (`kernels/pair.h`). Every value is made as one card makes it, so the answers are bit for bit those of two
  cards. Prompts are read on four stages, each card half of its pair's layers, as four cards read them; before the next
  pass that needs both, each card sends the other the states its half left (the recurrent and engram layers' and the
  attention caches' rows of those tokens), a few ms after a long prompt.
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
  more tokens match. `--drafts 0` turns this off too. Files the prompt shows with line numbers (`cat -n`, a Read tool's
  `  41→`, `grep -n`, unified diffs) are also searched as they read without them (`src/numbers.rs`), as an answer that
  rewrites one writes its lines without them; of two matches as long, that one wins.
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

3x WX 9100 at 150 W, Qwen4-35B-A3B-UD-Q4_K_XL. Writing, tokens/s, up to 256 tokens a prompt (`pulsar drafts`):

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

`pulsar compare` also measures how far windows and single steps are apart, next to a yardstick: two single-step runs that
differ only in how the prompt's beginning was read. Over 1052 tokens the best token differed 9 times with windows and 2
times in the yardstick, always at near-ties (at most 0.08 logits). With the experts split: 3 times, at most 0.02.
In some texts, such as tables of similar numbers, they part further: rounding decides a tie between two experts, and all that
follows differs. `compare` then looks at every expert step, and fails unless such a tie came first, the same experts gave
the same outputs, and other experts were picked only at a tie.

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

A long prompt slows the others down while it is read, so it is read in steps of at most `--shared-chunk` tokens (128; 256 with Flash-Next, see there) while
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

Reading, tokens/s (`pulsar bench`), three cards:

| prompt tokens | 256 | 512 | 1024 | 2048 | 4096 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|
| | 1288 | 1564 | 1939 | 2186 | 2302 | 2492 | 2487 |

Single runs; the first prompt after a start is slower (1024 tokens: 1444). Prompts are read with matrix products in packed
16-bit floats, which the cards do twice as fast as 32-bit ones, and in chunks that grow with the prompt up to `--chunk`.
Writing stays in 32 bits. The rounding is far smaller than that of the model's 4-bit weights, but it changes which of two
nearly tied experts is picked: with the beginning of a prompt read the two ways, the best token differed 47 times in 1052,
at most 0.8 logits apart (2 times with 32-bit reading). It does not predict text measurably worse: after prompts of 1024
tokens, 8832 tokens of documents and code cost 1.7721 nats each, against 1.7707 with 32-bit reading (difference 0.0014 +-
0.0017; `pulsar score FILE` measures this). `pulsar verify` checks that no sum of the model can overflow.
Loading takes about 14 s with them split, 8 s without.

Four cards (a fourth WX 9100 since 2026-12-25, all four at 150 W; three of them in the same session for comparison, single
runs). Reading, tokens/s (`pulsar bench`):

| prompt tokens | 256 | 512 | 1024 | 2048 | 4096 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|
| three cards | 1345 | 1669 | 1946 | 2239 | 2348 | 2504 | 2524 |
| four cards | 1546 | 1950 | 2307 | 2765 | 2979 | 3321 | 3356 |

Writing gains nothing, as a token passes through the cards in turn: without drafts 68.7 on three cards and 68.2 on four;
with copying, DFlash 2 and the experts split 118 and 119 for new text, 173 and 168 for repeating text (`pulsar drafts`). A
single token takes 14.6 ms on both, a window of 8 29.1 and 28.5 ms. Each card holds 3.6 to 3.9 GiB of the others' experts.

The draft layer of 2026-12-07 (`--mtp`, above), four cards, same session, writing in tokens/s (`pulsar drafts`):

| | new text | repeating text |
|---|---|---|
| the GGUF's own draft layer, with copying | 103.4 | 157.7 |
| the new one, with copying | 112.1 | 171.7 |
| the new one with DFlash 2 as well | 116.5 | 167.9 |

Code goes from 121 to 151, extending a class from 180 to 198. Its third drafts held 51 times in 60 on the code prompt, against
16 in 46; a draft takes 1.20 ms instead of 1.13 (Q8_0 against the GGUF's Q5_K). Alone it is about as fast as the old one with
DFlash 2 (119 and 168 in the run above), and DFlash 2 adds little to it: its rule (`--dflash-from`) was chosen with the old one.
With it, `--draft-min 0.5` writes new text about 2% faster (114.9 against 112.2 tokens/s, repeating text the same); with the
GGUF's own draft layer it is 1 to 3% slower, so the default stays 0.15. No `--dflash-from` from 0.5 to 0.95 makes DFlash 2
worth its memory beside it (at best 117 for new text, and repeating text falls to 163), and more than 3 drafts are slower: a
window of 5 tokens takes 25.7 ms against 20.0 for 4.

Copying from files shown with line numbers, the same two prompts as "rename in a file" and "extend a class" with their files
as `cat -n` and a Read tool show them (`drafts` prints them apart, as "numbered"; four cards, the new draft layer):

| | rename, `cat -n` | extend, `→` | both |
|---|---|---|---|
| searching only the text as shown | 171.7 | 173.2 | 172.3 |
| also without its line numbers | 245.0 | 231.6 | 239.1 |

The rename now copies as it does from the file without numbers (252.3), every run of 7 copied tokens standing 27 times in
27. The other prompts write as before, and every answer is the one written without drafts.

Two pairs (`--pairs`, 2026-12-26), against the four cards above, the new draft layer; writing in tokens/s (`pulsar bench
--drafts 0` after prompts of 128, 1024 and 4096 tokens, and `pulsar drafts`):

| | 128 | 1024 | 4096 | new text | repeating text | numbered |
|---|---|---|---|---|---|---|
| four cards | 69.3 | 67.8 | 63.9 | 111.5 | 170.7 | 235.6 |
| two pairs | 83.7 | 81.6 | 72.9 | 112.6 | 168.7 | 219.8 |

A single token takes 12.2 ms against 14.6, a window of 4 tokens 20.5 against 20.2 and one of 8 31.0 against 28.4: the
small kernels both cards of a pair run whole weigh more in a window. Half a product is not half the time either, as half
of a 2048-row product is only 16 blocks for 64 compute units. Reading is as fast as on four cards: 1156, 2342, 3040 and
3415 tokens/s for prompts of 128, 1024, 4096 and 16384 tokens, against 1152, 2349, 3041 and 3390 (`--split-from 0`);
writing after 16384 tokens 74.8 against 63.1. The answers are bit for bit those of four cards with `--split-from 0`.

### Qwen3.8-Flash-Next

UD-IQ4_XS, 3x WX 9100 at 170 W, draft layer Q4_K_M, context 65536: room for 308 to 328 of each layer's 512 experts. Writing,
tokens/s, up to 256 tokens a prompt (`pulsar drafts`):

| prompt | no drafts | draft layer and copying | with DFlash 2 (Q8_0) as well |
|---|---|---|---|
| story | 33 | 44 | 42 |
| explanation | 34 | 48 | 44 |
| code | 33 | 56 | 56 |
| arithmetic | 33 | 57 | 63 |
| JSON | 33 | 63 | 66 |
| Chinese prose | 32 | 35 | 34 |
| **new text, all** | 33 | 49 | 48 |
| rename in a file | 32 | 74 | 74 |
| extend a class | 34 | 73 | 79 |
| summary of a document | 34 | 52 | 49 |
| quotes from a document | 31 | 54 | 52 |
| **repeating text, all** | 33 | 63 | 62 |

DFlash 2 is no faster overall here, and the draft layer's Q8_0 file no better than Q4_K_M. Single runs.

So leave `--dflash` out with this model, unless most of the output is JSON. On the server, eight other prompts one at a time, four
runs each: 50.7 tokens/s with the draft layer alone, 49.1 with DFlash 2 as well (JSON 11% faster; a story, an explanation and SQL
9 to 12% slower). Reading is slower too, 9.8 s instead of 8.8 for a prompt of 8160 tokens: the drafter's memory leaves the first
card room for 302 of each layer's experts, not 328.

Reading takes about 610, 750, 830 and 900 tokens/s for prompts of 512, 1024, 2048 and 5120 tokens of real text. With `--parallel 4` (18432 tokens of context each) one request
alone writes 47 tokens/s, two together 77 and four 115. Loading takes about a minute.

Greedy answers against llama.cpp on the CPU: the same to the last token after prompts of 1496 and 5550 tokens; three short
prompts part at a choice where llama.cpp's own probabilities are close, or where it was not allowed to end its answer.

Two cards have room for 200 to 210 of each layer's 512 experts, and the default context is 16384. In tokens/s:

| | reading 1024 | 8192 | 16000 | writing, no drafts | with the draft layer |
|---|---|---|---|---|---|
| three cards | 799 | 1090 | 1124 | 30 | 51 |
| two cards | 541 | 618 | 616 | 24 | 38 |

Reading is without the draft layer (`pulsar bench`), which takes places from the experts: with it, two cards read a prompt of
8160 tokens of documents and code at 402, three at 923. Context 32768 costs two cards 1 to 2%.

Four cards (all at 150 W, three of them in the same session for comparison, so not the 170 W figures above; context 65536,
single runs): room for 425 to 466 of each layer's experts with the draft layer and 463 to 466 without, against 308 to 347 on
three. In tokens/s:

| | reading 512 | 1024 | 2048 | 8192 | 16000 | 32768 | writing, no drafts | draft layer and copying, new | repeating |
|---|---|---|---|---|---|---|---|---|---|
| three cards | 631 | 813 | 907 | 1057 | 1087 | 1091 | 32.4 | 48.0 | 62.5 |
| four cards | 777 | 969 | 1113 | 1329 | 1402 | 1428 | 35.5 | 55.9 | 74.9 |

Reading is without the draft layer (`pulsar bench`), writing up to 256 tokens a prompt (`pulsar drafts --mtp`, Q4_K_M). A
window of 8 tokens takes 75.7 ms on four cards against 102.6 on three, a single token 27.6 against 28.5: with more of each
layer's experts on the cards, fewer are copied in. The first load after a start of the machine took 143 s, the files not yet
in the page cache.

Long prompts on two cards, with `--ctx 65536` on the server, in tokens/s (single runs; writing is an answer of 45 tokens and a
follow-up of 256):

| prompt tokens | 8160 | 16368 | 32741 | 59990 |
|---|---|---|---|---|
| reading, with the draft layer | 390 | 392 | 393 | 371 |
| reading, no drafts | 405 | 408 | 419 | 397 |
| writing, with the draft layer | 31 to 35 | 30 to 33 | 34 to 36 | 33 to 34 |
| writing, no drafts | 24 | 23 | 23 to 27 | 23 to 25 |

So 59990 tokens take 160 s to read with the draft layer; a follow-up starts after half a second. This context leaves room for
189 of each layer's experts with the draft layer and 196 to 198 without. After the 59990 tokens the greedy answer is
llama.cpp's, all 45 tokens, read in chunks or a token at a time.

With `--parallel 2` two cards have room for at most 43008 tokens each with the draft layer, which leaves 182 of each layer's
experts there, and 190 to 191 without drafts. Two prompts of 32745 tokens at once, `--ctx 43008`, single runs:

| | with the draft layer | no drafts |
|---|---|---|
| first answer starts after | 85 s | 80 s |
| second answer starts after | 174 s | 169 s |
| reading, both, tokens/s | 376 | 387 |
| two follow-ups at once, writing, tokens/s in all | 60 | 50 |

Long prompts are read one after the other. A request that writes while one is read falls from about 33 to 2.5 tokens/s, with
pauses of usually 0.9 and at most 1.6 s, and the prompt takes 122 s instead of 85 (`--shared-chunk` 256). With the draft layer the
answers were the same as alone.

Several requests at once (`serve --parallel`), eight mixed prompts with answers of up to 256 tokens, tokens/s in all:

| requests at once | 1 | 2 | 4 |
|---|---|---|---|
| three cards, `--parallel 4`, no drafts | 32 | 54 | 69 |
| the same with the draft layer | 50 | 73 | 88 |
| the same with DFlash 2 as well | 48 | 68 | 78 |
| two cards, `--parallel 2`, no drafts | 27 | 40 | |
| the same with the draft layer | 37 | 47 | |
| two cards, `--parallel 4`, with the draft layer | 36 | 44 | 41 |

So with `--parallel`, use the draft layer (`--mtp`) without `--dflash`, and with two cards at most `--parallel 2`. The answers
were the same in all of these.

A prompt of 8160 tokens read while one other request is writing, by `--shared-chunk`, with the draft layer. The pauses are those
between the writer's passes; without the prompt it writes 45 tokens/s with three cards and 36 with two:

| cards | step | prompt | writer, tokens/s | usual pause | longest |
|---|---|---|---|---|---|
| three | 64 | 22.9 s | 13 | 0.17 s | 0.5 s |
| | 128 | 17.4 s | 9.4 | 0.27 s | 0.7 s |
| | 256 | 14.6 s | 5.5 | 0.45 s | 1.2 s |
| | 512 | 13.0 s | 3.1 | 0.65 s | 1.7 s |
| two | 64 | 46.0 s | 6.6 | 0.34 s | 0.9 s |
| | 128 | 36.1 s | 4.5 | 0.52 s | 1.3 s |
| | 256 | 28.4 s | 2.8 | 0.87 s | 1.8 s |
| | 512 | 22.7 s | 1.8 | 1.42 s | 2.5 s |

Larger steps copy the experts less often, so the writer too loses less time in all; its text comes in larger pieces. The default
is 256 here; where nobody reads along, 512 is the fastest.

## Limits

- Only the sizes of Qwen4-35B-A3B and Qwen3.8-Flash-Next; other models are refused at load. At least two 16 GB cards for
  either; the second is much faster with three, and needs about 90 GiB of free system RAM.
- One request at a time unless `--parallel` says otherwise; more wait in a queue.
- Text only: the vision file (mmproj) is not used.

The math follows `ref/mi-scream` (kernels) and llama.cpp's qwen4exp graph; the code is new.
