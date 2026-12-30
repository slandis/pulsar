# Architecture

How pulsar works, and why it is shaped this way. The README has the options and every measurement; HANDOFF.md has the open
work. Here "reading" means taking in a prompt (prefill) and "writing" means making tokens one after another (decode).

## The model

Both models share llama.cpp's `qwen4exp` graph. Qwen4-35B-A3B has 40 layers and a draft layer (MTP):

- 30 gated DeltaNet layers (a linear recurrence with a fixed-size state, plus a short convolution) and 10 attention layers,
  every fourth one. The attention layers have an indexer that picks which past positions to attend to.
- Four hyper-connection streams, so the residual is 4 x 2048 = 8192 wide. Each layer mixes the streams in and out
  through low-rank gates.
- A mixture of experts in every layer: 256 experts, 8 picked a token, plus a shared expert. Each expert is 2048 -> 512 ->
  2048 (gate, up, down).
- The engram layer (layer 1): an n-gram embedding table of 10.7 GiB. Its rows are picked by a hash of the last 3 tokens.

About 3 B of the 35 B parameters are used for each token. In the UD-Q4_K_XL file that is some 4.8 GB of weights a
token reads. Qwen3.8-Flash-Next has the same layout at larger sizes (2560 wide, 512 experts, 10 picked). Its experts
(56 GiB) do not fit in VRAM. `Geo` in `src/model.rs` holds both models' sizes. The kernels are compiled once for each, and
the model is chosen at load.

## Where things run

| | host (`src/`) | cards (`kernels/`) |
|---|---|---|
| per token | tokenizer, engram rows and embeddings (`engram.rs`), sampling (`sample.rs`), drafting rules, copying search (`engine.rs`, `numbers.rs`) | everything else |
| per request | HTTP server and chat format (`server.rs`, `chat.rs`), queueing, snapshots | K/V caches, recurrent states |
| at load | GGUF reading (`gguf.rs`), repacking (`pack.rs`), dividing the layers (`model.rs`) | |

`src/hip.rs` is a thin wrapper over the HIP runtime: streams, events, pinned memory, module loading, and `launch!`. No
rocBLAS or other libraries are used. Every kernel is in `kernels/`.

### Kernels

| file | what |
|---|---|
| `common.h` | layouts, quant-format readers (`super256`), the matrix-vector building blocks (`row_sum`) |
| `engine.hip` | the forward pass: matrix products, hyper-connections, gated DeltaNet (`gdn_core`, `gdn_scan`), attention and its indexer, experts (`moe_*`), engram, output, draft layer. Includes the rest. |
| `half.h` | products in packed 16-bit floats for prompts |
| `share.h` | a window's experts spread over all cards |
| `pair.h` | `--pairs`: the large products and the experts made half on each card of a pair, and the swaps of halves |
| `rows.h` | `--rows` (experimental): every expert's rows over all cards for single tokens |
| `cache.h` | Flash-Next's expert cache: the cards decide and do the copies from system RAM themselves |
| `dflash.h` | the DFlash 2 drafter |
| `grids.h` | the IQ3_XXS / IQ2_S lookup grids |

### Layouts

These carry most of the speed.

- **Weights** (`src/pack.rs`, `kernels/common.h`): rows go in groups of 64, and lane *l* of a 64-lane gfx900 wave owns row
  *l* of a group. Word *k* of all 64 rows is stored side by side, so each vector load reads 256 contiguous bytes, and a
  matrix-vector product needs no reduction across lanes. Every quantized value and scale of the GGUF is kept exactly, only
  moved.
- **Activations**: a matrix of T tokens by C values is stored as `[T/TB][C][TB]`. TB is 1 while writing, 4 or 8 for a
  draft window, and 16 while reading a prompt. The TB values of a column are adjacent, so one scalar load brings them all
  in for every lane.
- **Prompts** use packed 16-bit floats (`half.h`), which gfx900 does at twice the rate of 32-bit floats. A power-of-two
  scale every 64 columns keeps the products clear of the range where halves lose digits. Writing stays in 32 bits.

## Across the cards

The layers are a pipeline. Each card holds a contiguous run of them, chosen so the fullest card holds as little as
possible. The first card also does the engram and embeddings, and the last one the output, draft layer and DFlash.

- **Handing over.** A pass's residual goes from card to card through pinned system RAM (`Inbox`) and is copied by a kernel
  (`copy_words`), with events ordering each copy. Going through host memory keeps HIP from using up the 4096 kernel
  signals a process gets (README, "How it works"). The host queues a whole pass at once, so the cards run ahead of it:
  the host hands out a token in about 2 ms and then waits about 12.
- **Memory the cards can reach must not move.** The engine sets its own NUMA policy and `HSA_USERPTR_FOR_PAGED_MEM=0`.
  Without them the kernel moving pages stops every queue for up to seconds.
- **Card to card**, measured with `handoff/tools/p2p.hip`: every card has peer access to all 16 GiB of every other. Copies
  run at about 8 GB/s each way. A flag passed between kernels on two cards takes 3.7 us a round trip.

### Reading: why it scales with cards

A prompt is cut into chunks that grow up to `--chunk`, and the cards overlap: card 1 works on chunk *i* while card 0 is
on chunk *i + 1*. Each chunk does 16 tokens a block in 16-bit floats, so the products are bound by arithmetic, not by
memory, and every card stays busy. Adding cards adds throughput. At 32k tokens three cards read 2524 tokens/s and four
read 3356.

### Writing: what limits it

A single token has to go through every layer in order, so only one card works at a time. A token takes 14.5–16.4 ms and
reads about 4.8 GB of weights, about 330 GB/s, near what a WX 9100 delivers (`pulsar verify` measures about 350 on the
large products). This leads to four limits:

1. **More cards do not help.** Without drafts, three cards write 68.7 tokens/s and four write 68.2. Cards add memory, not
   speed, to a single token.
2. **Each card's memory bandwidth.** The large single-token products are already near the card's peak, so they cannot get
   much faster.
3. **Latency floors** set the rest:
   - A kernel costs at least 4.4 us back to back, and a token runs hundreds of them.
   - A small product takes as long as its slowest wave. A wave takes about 10 us for each 256-column block it reads,
     however many blocks the kernel has. Found with in-kernel clock stamps; `s_memrealtime` runs at 27 MHz.
   - So the experts (8 + 1 small matrices a layer) are bound by latency, not bandwidth. One token's gate and up take
     41–51 us a layer and its down about 30 us. All the experts together are about 3.7 of the 18.1 ms a token takes when
     every launch is timed with events (`PULSAR_EVENTS=1`).
4. **Exchanges between cards cost time.** The window expert split's round trip is about 25 us, most of it pulsar's own
   (launches, events, the waiting kernel) rather than the bus.

### How writing gets past one token a step

The answer is to make each pass carry more than one token, not to make one token faster.

- **Drafts, checked in one window.** The draft layer (MTP) guesses up to 3 tokens. Copying guesses from earlier text in the
  conversation, including files shown with line numbers (`numbers.rs`). DFlash 2 guesses up to 7. The model then checks
  the guesses in one window, and a guess stands only if it is the token the model would pick itself. So drafts change the
  speed and not the answers.
  - A window of 4 costs about 1.5 single steps, and one of 8 about 2.
  - Rejected guesses cost no copies: the recurrent state stays at the last confirmed token, and the next pass first
    applies the tokens that stood (`gdn_core`, `Tail` in `engine.rs`).
- **Expert reuse in a window.** Each expert's weights are read once for up to 4 of the tokens that picked it. 8 tokens
  pick about 35 different experts, not 64.
- **Window experts on all cards** (`share.h`, 3+ cards). Each card also holds a share of the other cards' experts. The
  layer's card posts the window's tokens in host memory, the other cards wait for them inside a kernel and post their sums
  back. This pays for windows. For single tokens it does not, because the round trip costs more than a third of the
  experts' time.
- **Several requests** (`--parallel`): passes of different requests follow each other through the pipeline, so the cards
  work on different requests at the same time. Total throughput goes up; each request's own speed does not.

With the experts split, copying, the draft layer and DFlash 2, writing reaches 114–119 tokens/s on new text and 168–177 on
repeating text, against 68 without drafts.

### The layer split

Another gfx900 engine (`~/ruby-gfx900`) writes Qwen4 at 113 tokens/s without drafts on two MI25s. It does this by cutting
every matrix, experts included, by rows over both cards, and exchanging the halves through flags inside long-running
kernels. Each card then reads half the weights of every token. Three attempts here, in order (HANDOFF.md has the details):

- **Stage 0** (`handoff/tools/gather.hip`): four cards gather a 2 KB vector inside one kernel in 7 us a round. From that,
  about 6.3 ms a token looked reachable, against 14.5.
- **Stage 1** (`--rows`, `kernels/rows.h`, experimental): every expert's rows over all four cards. The output is bit for
  bit the one-card answer, but no faster (69.9 against 70.5 tokens/s). A quarter of the rows still costs a wave about 10
  us per column block. Posting the token, waiting for the others' rows and gathering the results add back about what was
  saved. For one token, a split pays only where it shortens each wave's chain of column blocks, or where a product has
  blocks to spare. (`kernels/wide.h`, `moe_guq`, shortens the chain on one card, with each wave reading one
  column block instead of two, and `moe_down2` reads a token's down rows on all 64 compute units instead of 32: 1.6%
  together on three cards.)
- **Two pairs** (`--pairs`, `kernels/pair.h`): the pipeline of two cards, each stage held by a pair of cards. The two cards
  of a pair run the same passes, interleaved layer by layer by the host so neither waits long. Each makes half the row
  groups of the large products (and of a single token's head) and stores them straight into the other card's uncached
  mailbox, raising a flag per block there; `pair_take` waits for the other's flags and copies its half in. Two mailbox
  halves alternate by exchange count, so neither card can overwrite what the other still has to read. The experts: a
  single token's by rows (half of gate | up, swapped as `h`, then half of down's rows of `y`); a window's by expert, dealt
  out by number (card 1 first, as card 0 has the shared expert), with the rows of every pick swapped so both cards sum
  all of them in the same order. Prompts run on four stages, each card half of its pair's layers; before the next pass
  that needs both, each card sends the other the states of its half (`sync_pairs`), so prompts read as fast as on four
  cards. Everything is bit for bit what two (and four) cards answer. Writing without drafts goes from 69 to 84
  tokens/s; with drafts it is even with four cards, because windows have more of the small kernels both cards run whole,
  and half of a product with few row groups (16 blocks of ssm_out's half) is not half the time.
- **Not tried:** splitting the hyper-connections' products, which needs the 8192-wide residual split too; splitting the
  recurrent and attention cores by heads; fusing gate/up and down into one kernel.

## Flash-Next: experts from system RAM

All 512 experts of every layer stay in pinned system RAM, and each layer has slots on its card for some of them: about
60% with three cards. On the card, a kernel compares the router's picks with the slots, gives missing experts the slots
used least of late, and another kernel copies them over the bus (`cache.h`). The CPU takes no part, so passes are still
queued ahead. While a prompt is read, a second stream does the copying, and the card meanwhile works on the experts it
already has, which with three cards cover more than 9 picks in 10. The slots must hold at least a third of a layer's
experts, and they get whatever memory is left after everything else.

## Correctness

- `pulsar verify` checks every matrix and expert kernel against plain scalar sums, and that no sum can overflow in 16 bits.
- `pulsar compare` checks greedy tokens against llama.cpp's references (`handoff/ref`, `handoff/measure-out/long`) and every
  path against the others: single tokens, windows, chunked prompts, snapshots, split experts. It tells near-ties between
  experts apart from bugs. Do not loosen its limits.
- `cargo test --release` runs the unit tests. It does not rebuild `target/release/pulsar`.
