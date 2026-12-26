mod chat;
mod check;
mod dflash;
mod engine;
mod engram;
mod gguf;
mod hip;
mod model;
mod numbers;
mod pack;
mod sample;
mod server;
mod tokenizer;

use anyhow::{Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

/// MoE inference engine and OpenAI-compatible server for AMD gfx900 cards (Radeon Instinct MI25, Radeon Pro WX 9100).
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args)]
struct ModelArgs {
    /// The model: a GGUF, its first shard, or the directory that holds it
    #[arg(short, long)]
    model: PathBuf,
    /// Cards to use: "all" for every installed card, or a list such as 0,2. Default: what HIP_VISIBLE_DEVICES and
    /// ROCR_VISIBLE_DEVICES leave visible
    #[arg(long)]
    gpus: Option<String>,
    /// Context in tokens. Default: what fits, at most 131072; with Qwen3.8-Flash-Next at most 65536, as a longer one takes
    /// the place of experts on the cards
    #[arg(short, long)]
    ctx: Option<usize>,
    /// Prompt tokens read at a time (a multiple of 16)
    #[arg(long, default_value_t = 512)]
    chunk: usize,
    /// Leave the engram table in its file (page cache) instead of copying it into RAM
    #[arg(long)]
    engram_mmap: bool,
    /// CPU threads that prepare the input while reading and writing. Loading uses every core
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u16).range(1..=1024))]
    threads: u16,
    /// Sleep while waiting for the cards instead of spinning: less CPU time, and a lone request is written a little slower
    #[arg(long)]
    low_cpu: bool,
    /// Conversation states kept on the cards so that follow-up prompts are not read again
    #[arg(long, default_value_t = 8)]
    snapshots: usize,
    /// Tokens guessed ahead with the model's draft layer, 0 to 3. Answers stay the same, except where rounding decides a near tie; 0 leaves the layer out
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(0..=3))]
    drafts: u8,
    /// Guess on only while the chance that every guess is right is at least this
    #[arg(long, default_value_t = 0.15)]
    draft_min: f32,
    /// and only when the guesses should give at least this many tokens a run
    #[arg(long, default_value_t = 1.7)]
    draft_gain: f32,
    /// Tokens copied at once from an earlier place in the conversation that reads the same, 0 to 7. Used
    /// when the draft layer agrees with the first of them
    #[arg(long, default_value_t = 7, value_parser = clap::value_parser!(u8).range(0..=7))]
    lookup: u8,
    /// A DFlash 2 drafter made for the model (a GGUF): guesses up to 7 tokens in one go
    #[arg(long)]
    dflash: Option<PathBuf>,
    /// The model's draft layer (MTP) where it comes in a file of its own, as with Qwen3.8-Flash-Next
    #[arg(long)]
    mtp: Option<PathBuf>,
    /// Run it where the model's draft layer gives its own first draft at least this chance
    #[arg(long, default_value_t = 0.8)]
    dflash_from: f32,
    /// With 3 or more cards: work on the experts of a window on all cards at once when it has at least this many tokens.
    /// 0: never, which saves memory. Default: 2, or 0 with --parallel above 1, where it only helps while one request is alone
    #[arg(long)]
    split_from: Option<usize>,
    /// With 2 or 4 cards: run every single token's experts on all cards at once, each card a quarter of every expert's rows.
    /// Needs room for that quarter of all experts on every card
    #[arg(long)]
    rows: bool,
    /// With 4 cards, Qwen4-35B-A3B: cards 0 and 1 hold the first half of the layers, 2 and 3 the second, as two cards would,
    /// and the two cards of a pair make half the rows each of a single token's large products
    #[arg(long)]
    pairs: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve the OpenAI-compatible API
    Serve {
        #[command(flatten)]
        m: ModelArgs,
        /// Requests worked on at once; more wait in a queue. Each has its own context, so a higher number makes the
        /// default --ctx smaller
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=16))]
        parallel: u8,
        /// Prompt tokens read at a time while other requests are writing (a multiple of 16). Smaller: they are held up
        /// less, and the prompt takes longer. Default: 128; with Qwen3.8-Flash-Next 256, as larger steps share more copies of
        /// experts
        #[arg(long)]
        shared_chunk: Option<usize>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short, long, default_value_t = 8080)]
        port: u16,
        /// Ask clients for this key (also read from PULSAR_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
    },
    /// Answer one prompt on the terminal
    Run {
        #[command(flatten)]
        m: ModelArgs,
        prompt: String,
        /// Continue the text as it is, without the chat template
        #[arg(long)]
        raw: bool,
        #[arg(short, long, default_value_t = 1024)]
        n: usize,
        /// 0: the likeliest token every time. Default: the model's own setting
        #[arg(short, long)]
        temperature: Option<f32>,
        /// off, low, high or xhigh
        #[arg(long)]
        effort: Option<String>,
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Measure writing speed on real prompts, with and without drafts
    Drafts {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(short, long, default_value_t = 256)]
        n: usize,
        #[arg(short, long, default_value_t = 0.0)]
        temperature: f32,
        /// Rules to try, --draft-min:--draft-gain:--lookup each, with :--dflash-from after it if wanted. Default: the one in force
        #[arg(long, value_delimiter = ',')]
        rules: Vec<String>,
    },
    /// Print what the drafters propose at every position of greedy answers (none used), one JSON object an answer
    DraftLog {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(short, long, default_value_t = 256)]
        n: usize,
        /// More questions: a JSON list of [name, question]
        #[arg(long)]
        prompts: Option<PathBuf>,
    },
    /// Print token ids: one JSON list for each text of a JSON list on standard input
    Tokenize {
        #[arg(short, long)]
        model: PathBuf,
        /// The input is a list of chat requests ({"messages": ..., "tools": ..., "reasoning_effort": ...}); print the
        /// prompts the model would get
        #[arg(long)]
        chat: bool,
    },
    /// Check the matrix kernels against a scalar reference and measure them
    Verify {
        #[command(flatten)]
        m: ModelArgs,
    },
    /// Compare greedy output with a reference file of token ids
    Compare {
        #[command(flatten)]
        m: ModelArgs,
        reference: PathBuf,
        /// Prompt lengths at which the prompt path is held against the one-token path
        #[arg(long, value_delimiter = ',', default_value = "18,66,130,513,2050,2053,2600,4200")]
        lengths: Vec<usize>,
        /// Only those checks, not the reference's streams
        #[arg(long)]
        paths_only: bool,
        /// Only the check of the --dflash drafter's kernels
        #[arg(long)]
        dflash_only: bool,
    },
    /// How well the model predicts a text file after reading what comes before (mean -ln p a token; lower is better)
    Score {
        #[command(flatten)]
        m: ModelArgs,
        file: PathBuf,
        /// Tokens read as a prompt before each scored stretch
        #[arg(long, default_value_t = 1024)]
        before: usize,
        /// Tokens scored after it
        #[arg(short, long, default_value_t = 128)]
        n: usize,
    },
    /// Measure reading and writing speed
    Bench {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long, value_delimiter = ',', default_value = "128,1024,4096")]
        prompts: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        gen_tokens: usize,
    },
}

/// gfx900 cards the kernel driver knows, visible to HIP or not.
fn installed() -> usize {
    let Ok(d) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else { return 0 };
    d.filter_map(|e| std::fs::read_to_string(e.ok()?.path().join("properties")).ok())
        .filter(|p| p.lines().any(|l| l == "gfx_target_version 90000"))
        .count()
}

const VISIBLE: [&str; 3] = ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"];

fn open_gpus(m: &ModelArgs) -> Result<Vec<hip::Gpu>> {
    let have = installed();
    if let Some(want) = &m.gpus {
        // HIP reads these when it starts, so the choice is made in the environment of a fresh process
        if std::env::var("PULSAR_GPUS").as_ref() != Ok(want) {
            use std::os::unix::process::CommandExt;
            let mut c = std::process::Command::new(std::env::current_exe()?);
            c.args(std::env::args_os().skip(1)).env("PULSAR_GPUS", want);
            VISIBLE.iter().for_each(|v| {
                c.env_remove(v);
            });
            if want != "all" {
                ensure!(want.split(',').all(|s| s.trim().parse::<u32>().is_ok()), "--gpus takes \"all\" or a list such as 0,2");
                c.env("HIP_VISIBLE_DEVICES", want);
            }
            return Err(c.exec().into());
        }
    }
    let n = hip::device_count()?;
    ensure!(n > 0, "HIP sees no card ({have} gfx900 installed). Is the user in the render group? Are the *_VISIBLE_DEVICES variables right?");
    if m.gpus.is_none() && n < have {
        let set: Vec<String> = VISIBLE.iter().filter_map(|v| Some(format!("{v}={}", std::env::var(v).ok()?))).collect();
        eprintln!("note: {have} gfx900 cards are installed, {n} visible ({}). --gpus all uses every card", set.join(", "));
    }
    (0..n).map(hip::Gpu::open).collect()
}

fn load(m: &ModelArgs, parallel: usize) -> Result<(gguf::Gguf, engine::Engine)> {
    let g = gguf::Gguf::open(&m.model)?;
    model::choose(&g)?;
    let gpus = open_gpus(m)?;
    let opt = engine::Options { max_ctx: m.ctx, chunk: m.chunk, engram_in_ram: !m.engram_mmap, threads: m.threads as usize, low_cpu: m.low_cpu, snapshots: m.snapshots, parallel, drafts: m.drafts as usize, draft_min: m.draft_min, draft_gain: m.draft_gain, lookup: m.lookup as usize, block_from: m.dflash_from, split_from: m.split_from.unwrap_or(if parallel > 1 { 0 } else { 2 }), rows: m.rows, pairs: m.pairs };
    ensure!(m.dflash.is_none() || m.drafts > 0, "--dflash works together with the model's draft layer: --drafts must not be 0");
    let df = m.dflash.as_deref().map(gguf::Gguf::open).transpose()?;
    let mg = if m.drafts > 0 { m.mtp.as_deref().map(gguf::Gguf::open).transpose()? } else { None };
    let t0 = std::time::Instant::now();
    let e = engine::Engine::load(&g, mg.as_ref(), df.as_ref(), gpus, &opt)?;
    eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
    Ok((g, e))
}

/// The sampling the model's authors recommend, from the GGUF.
fn defaults(g: &gguf::Gguf) -> sample::Params {
    let f = |k: &str, d: f64| g.float(&format!("general.sampling.{k}")).unwrap_or(d) as f32;
    sample::Params { temperature: f("temp", 1.0), top_k: f("top_k", 20.0) as usize, top_p: f("top_p", 0.95), min_p: 0.0, seed: None }
}

/// Keeps the kernel's NUMA balancing off this process. To learn who uses a page it unmaps it now and then; with memory the cards
/// can reach, the driver must stop all their queues for that, which has cost up to seconds at a time. The kernel leaves out
/// processes with a memory policy of their own, even if, as here, it says what happens anyway: take memory from the nearest node.
/// Threads and `exec` inherit it, so this comes first.
fn no_numa_balancing() {
    let mut mode: libc::c_int = 0;
    let none = std::ptr::null_mut::<libc::c_ulong>();
    unsafe {
        // a policy chosen by the user, say with numactl, stays
        if libc::syscall(libc::SYS_get_mempolicy, &mut mode, none, 0usize, 0usize, 0usize) == 0 && mode == libc::MPOL_DEFAULT {
            libc::syscall(libc::SYS_set_mempolicy, libc::MPOL_LOCAL, none, 0usize); // where it fails, all is as without
        }
    }
}

/// Has ROCm take the system memory the cards use from the driver, which keeps it in place. By default it is ordinary memory of the
/// process: when the kernel moves any of it, as it does to make room for large pages, the driver must stop all queues as well.
fn memory_in_place() {
    const SWITCH: &str = "HSA_USERPTR_FOR_PAGED_MEM";
    if std::env::var_os(SWITCH).is_none() {
        unsafe { std::env::set_var(SWITCH, "0") }; // no other thread runs yet, and ROCm reads it when it starts
    }
}

fn main() -> Result<()> {
    no_numa_balancing();
    memory_in_place();
    match Cli::parse().cmd {
        Cmd::Serve { m, parallel, shared_chunk, host, port, api_key } => {
            ensure!(shared_chunk.is_none_or(|c| c >= 16 && c % 16 == 0), "--shared-chunk must be a multiple of 16");
            let (g, e) = load(&m, parallel as usize)?;
            let shared_chunk = shared_chunk.unwrap_or(if model::geo().flash { 256 } else { 128 });
            if parallel > 1 {
                eprintln!("prompts are read {shared_chunk} tokens at a time while other requests are writing");
            }
            let (tok, template) = (tokenizer::Tokenizer::new(&g)?, chat::Template::new(g.str("tokenizer.chat_template")?)?);
            let key = api_key.or_else(|| std::env::var("PULSAR_API_KEY").ok());
            let name = g.str("general.name").unwrap_or("model").to_string();
            let defaults = defaults(&g);
            drop(g); // unmaps the weights' files
            server::serve(e, tok, template, server::Setup { addr: format!("{host}:{port}"), name, key, defaults, shared_chunk })
        }
        Cmd::Run { m, prompt, raw, n, temperature, effort, seed } => {
            let (g, mut e) = load(&m, 1)?;
            let tok = tokenizer::Tokenizer::new(&g)?;
            let text = if raw {
                prompt
            } else {
                let t = chat::Template::new(g.str("tokenizer.chat_template")?)?;
                t.render(&tok, &[serde_json::json!({"role": "user", "content": prompt})], None, effort.as_deref())?
            };
            let mut p = defaults(&g);
            (p.temperature, p.seed) = (temperature.unwrap_or(p.temperature), seed);
            let ids = tok.encode(&text);
            let st = server::generate(&mut e, &tok, &ids, n, p, &[], |s| {
                use std::io::Write;
                print!("{s}");
                std::io::stdout().flush().is_ok()
            })?;
            println!();
            eprintln!(
                "read {} tokens in {:.2} s, wrote {} at {:.1} tok/s ({})",
                ids.len(), st.read_s, st.generated, st.generated.saturating_sub(1) as f64 / st.write_s, st.finish
            );
            Ok(())
        }
        Cmd::Drafts { m, n, temperature, rules } => {
            let mut r = vec![];
            for s in &rules {
                match s.split(':').collect::<Vec<_>>()[..] {
                    [a, b, c] => r.push((a.parse()?, b.parse()?, c.parse()?, m.dflash_from)),
                    [a, b, c, d] => r.push((a.parse()?, b.parse()?, c.parse()?, d.parse()?)),
                    _ => bail!("a rule is --draft-min:--draft-gain:--lookup, such as 0.15:1.7:7"),
                }
            }
            if r.is_empty() {
                r.push((m.draft_min, m.draft_gain, m.lookup as usize, m.dflash_from));
            }
            let (g, mut e) = load(&m, 1)?;
            let t = chat::Template::new(g.str("tokenizer.chat_template")?)?;
            let p = sample::Params { temperature, ..defaults(&g) };
            check::drafts(&mut e, &tokenizer::Tokenizer::new(&g)?, &t, &p, n, &r)
        }
        Cmd::DraftLog { m, n, prompts } => {
            let extra = match prompts {
                Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
                None => vec![],
            };
            let (g, mut e) = load(&m, 1)?;
            check::draft_log(&mut e, &tokenizer::Tokenizer::new(&g)?, &chat::Template::new(g.str("tokenizer.chat_template")?)?, n, &extra)
        }
        Cmd::Tokenize { model, chat } => {
            let g = gguf::Gguf::open(&model)?;
            let tok = tokenizer::Tokenizer::new(&g)?;
            let input: Vec<serde_json::Value> = serde_json::from_reader(std::io::stdin())?;
            let template = chat::Template::new(g.str("tokenizer.chat_template")?)?;
            for v in &input {
                if chat {
                    let messages = v["messages"].as_array().map_or(&[][..], |m| m);
                    let text = template.render(&tok, messages, v.get("tools"), v["reasoning_effort"].as_str())?;
                    println!("{}", serde_json::Value::String(text));
                } else {
                    println!("{:?}", tok.encode(v.as_str().unwrap_or_default()));
                }
            }
            Ok(())
        }
        Cmd::Verify { m } => {
            let g = gguf::Gguf::open(&m.model)?;
            model::choose(&g)?;
            let gpu = &open_gpus(&m)?[0];
            check::kernels(&g, gpu)?;
            check::speed(gpu)
        }
        Cmd::Compare { m, reference, lengths, paths_only, dflash_only } => {
            let (g, mut e) = load(&m, 1)?;
            if let Some(d) = &m.dflash {
                let (d, text) = (gguf::Gguf::open(d)?, tokenizer::Tokenizer::new(&g)?.encode(&check::DOC.repeat(9)));
                for start in [1, 300, 2600, 9000] {
                    check::dflash(&mut e, &d, &text, start)?;
                }
            }
            if dflash_only {
                return Ok(());
            }
            if !paths_only {
                check::compare(&mut e, &reference)?;
            }
            let words: Vec<i32> = (0..997).map(|i: i32| 1000 + i * 7919 % 50000).collect();
            println!("unrelated words:");
            check::paths(&mut e, &words, &lengths)?;
            println!("text:");
            let text = check::longest_prompt(&reference)?;
            check::paths(&mut e, &text, &lengths)?;
            for start in [1, 40, 2040, 2600] {
                check::windows(&mut e, &text, start, 120)?;
            }
            let doc = tokenizer::Tokenizer::new(&g)?.encode(check::DOC);
            check::windows(&mut e, &doc, 100, doc.len() - 100)
        }
        Cmd::Score { m, file, before, n } => {
            let (g, mut e) = load(&m, 1)?;
            let text = tokenizer::Tokenizer::new(&g)?.encode(&std::fs::read_to_string(&file)?);
            check::score(&mut e, &text, before, n)
        }
        Cmd::Bench { m, prompts, gen_tokens } => check::bench(&mut load(&m, 1)?.1, &prompts, gen_tokens),
    }
}
