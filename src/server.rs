//! The OpenAI-compatible HTTP server. One thread owns the engine and works on several requests in turns.
use crate::chat::{Parser, Piece, Template};
use crate::engine::{Engine, WINDOW, Want, same};
use crate::sample::{Params, Sampler};
use crate::tokenizer::{Detok, Tokenizer};
use anyhow::{Result, ensure};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, UNIX_EPOCH};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio_stream::{StreamExt, wrappers::UnboundedReceiverStream};

/// What the engine thread sends back for a request.
enum Msg {
    Text(String),
    Done { finish: &'static str, prompt: usize, cached: usize, generated: usize },
    Error(String),
}

struct Job {
    prompt: Vec<i32>,
    /// where the part ends that other conversations are likely to start with too: the tools and the system prompt
    shared: usize,
    max_tokens: usize,
    params: Params,
    stop: Vec<String>,
    tx: UnboundedSender<Msg>,
}

pub struct App {
    jobs: mpsc::Sender<Job>,
    tok: Arc<Tokenizer>,
    template: Template,
    name: String,
    defaults: Params,
    max_ctx: usize,
    key: Option<String>,
    waiting: Arc<AtomicUsize>,
    ids: AtomicU64,
}

/// Reads the prompt and writes the answer; used by the server and by `pulsar run`.
pub struct Stats {
    pub finish: &'static str,
    pub cached: usize,
    pub generated: usize,
    pub read_s: f64,
    pub write_s: f64,
    /// the answer's tokens, its end mark included
    pub tokens: Vec<i32>,
    /// drafts that were tried, and those that stood, by their place in the window: the draft layer's, copied ones, the DFlash drafter's
    pub tried: [[usize; WINDOW - 1]; 3],
    pub stood: [[usize; WINDOW - 1]; 3],
    pub runs: usize,
}
/// `emit` gets the text as it appears; false stops. `stop`: texts that end the answer and are not part of it.
pub fn generate(e: &mut Engine, tok: &Tokenizer, prompt: &[i32], max: usize, params: Params, stop: &[String], mut emit: impl FnMut(String) -> bool) -> Result<Stats> {
    let mut a = Answer::begin(e, prompt.to_vec(), 0, max, params, stop.to_vec())?;
    while a.take(e, tok, &mut emit)? {
        a.run(e, usize::MAX)?;
    }
    Ok(a.st)
}

/// A shared beginning is worth a snapshot when it spares the next conversation at least this many tokens.
const WORTH: usize = 256;
/// A prompt that has waited this long to be read no longer lets shorter ones go first.
const PATIENCE: Duration = Duration::from_secs(30);

/// A request being worked on. Its conversation must be the selected one in every call.
struct Answer {
    prompt: Vec<i32>,
    /// how much of it the engine has been given
    read: usize,
    chunk: usize,
    /// where to keep the state for other conversations on the way, in order
    marks: Vec<usize>,
    max: usize,
    stop: Vec<String>,
    sampler: Sampler,
    want: Want,
    detok: Detok,
    /// text that could still grow into a stop text
    held: String,
    /// what the engine runs, once the prompt is read: a token and the drafts after it, which came from `source`
    window: Vec<i32>,
    source: usize,
    /// the prompt without its line numbers, for copying (`numbers::aside`), made when the first drafts are
    aside: Option<Vec<i32>>,
    since: Instant,
    st: Stats,
}

impl Answer {
    fn begin(e: &mut Engine, prompt: Vec<i32>, shared: usize, max: usize, params: Params, stop: Vec<String>) -> Result<Self> {
        ensure!(!prompt.is_empty(), "the prompt is empty");
        ensure!(prompt.len() < e.max_ctx, "the prompt has {} tokens; the context holds {}", prompt.len(), e.max_ctx);
        let since = Instant::now();
        // also where a conversation the cards hold went another way: a third may start the same
        let common = e.common(&prompt);
        let cached = e.resume(&prompt)?;
        let mut marks = vec![];
        for m in [shared.min(common), shared.max(common)] {
            if e.snapshots() > 0 && m >= marks.last().unwrap_or(&cached) + WORTH && m < prompt.len() - 1 {
                marks.push(m);
            }
        }
        let rest = prompt.len() - 1 - cached;
        e.expect(rest);
        let sampler = Sampler::new(params);
        Ok(Answer {
            read: cached,
            chunk: e.chunk_for(rest),
            marks,
            max: max.min(e.max_ctx - prompt.len()),
            stop,
            want: if sampler.greedy() { Want::Best } else { Want::Logits },
            sampler,
            detok: Detok::default(),
            held: String::new(),
            window: vec![],
            aside: None,
            source: 0,
            since,
            st: Stats { finish: "length", cached, generated: 0, read_s: 0.0, write_s: 0.0, tokens: vec![], tried: Default::default(), stood: Default::default(), runs: 0 },
            prompt,
        })
    }
    /// Waits for the pass under way, if any, and takes its result. False when the answer is complete; else `run` comes next.
    fn take(&mut self, e: &mut Engine, tok: &Tokenizer, emit: &mut dyn FnMut(String) -> bool) -> Result<bool> {
        e.land()?;
        let last = self.prompt.len() - 1;
        if self.read < last && !emit(String::new()) {
            self.st.finish = "stop";
            return Ok(false);
        }
        while self.read < last {
            if self.marks.first() == Some(&self.read) {
                self.marks.remove(0);
                e.save(true)?;
            }
            let to = self.upto();
            if to - self.read >= 4 {
                return Ok(true);
            }
            e.read_part(&self.prompt[self.read..to])?;
            self.read = to;
        }
        if self.window.is_empty() {
            // the next turn's prompt has this one's as its start, but may word the answer differently: keep the state here
            if last > self.st.cached {
                e.save(false)?;
            }
            self.window = vec![self.prompt[last]];
            return Ok(true);
        }
        if self.st.generated == 0 {
            self.st.read_s = self.since.elapsed().as_secs_f64();
            self.since = Instant::now();
        }
        let st = &mut self.st;
        // `at`: the token of the window whose successor is picked next
        let (mut at, mut next) = (0, None);
        while st.generated < self.max {
            let t = if self.want == Want::Best { e.best(at) } else { self.sampler.pick(e.logits(at)) };
            st.generated += 1;
            st.tokens.push(t);
            // A draft stands when it is the very token picked here, so answers are what they would be without drafts.
            let stands = self.window.get(at + 1) == Some(&t);
            if self.window.len() > at + 1 {
                st.tried[self.source][at] += 1;
                st.stood[self.source][at] += stands as usize;
            }
            let mut end = None;
            if tok.eos.contains(&t) {
                end = Some("stop");
            } else {
                self.held.push_str(&self.detok.push(tok.bytes(t)));
                if let Some(i) = self.stop.iter().filter_map(|x| self.held.find(x.as_str())).min() {
                    self.held.truncate(i);
                    end = Some("stop");
                } else {
                    // what could still grow into a stop text waits
                    let keep = self.stop.iter().map(|x| (1..x.len()).rev().find(|n| x.is_char_boundary(*n) && self.held.ends_with(&x[..*n])).unwrap_or(0)).max().unwrap_or(0);
                    let out: String = self.held.drain(..self.held.len() - keep).collect();
                    if !emit(out) {
                        end = Some("stop");
                    }
                }
            }
            if stands && end.is_none() && st.generated < self.max {
                at += 1;
                continue;
            }
            if self.window.len() > 1 {
                e.keep(at + 1)?;
            }
            if let Some(f) = end {
                st.finish = f;
                if tok.eos.contains(&t) {
                    e.step(t, Want::Nothing)?; // the conversation goes on from after the end mark
                }
            } else if st.generated < self.max {
                next = Some(t);
            }
            break;
        }
        if let Some(t) = next {
            let room = (self.max - st.generated - 1).min(e.max_ctx - e.len() - 1);
            let aside = self.aside.get_or_insert_with(|| crate::numbers::aside(tok, &self.prompt));
            let g = e.guess(t, room, aside)?;
            st.runs += 1;
            self.source = g.by as usize;
            self.window = vec![t];
            self.window.extend(g.tokens);
            return Ok(true);
        }
        self.held.push_str(&self.detok.finish());
        emit(std::mem::take(&mut self.held));
        self.st.write_s = self.since.elapsed().as_secs_f64();
        e.save(false)?;
        Ok(false)
    }
    /// Where reading stops next.
    fn upto(&self) -> usize {
        self.marks.first().copied().unwrap_or(self.prompt.len() - 1)
    }
    /// Whether a request for `toks` had better wait: this one is reading a beginning they share, and will keep the state where
    /// they part. `saved`: how much of `toks` need not be read as it is.
    fn reads_for(&mut self, toks: &[i32], saved: usize) -> bool {
        let last = self.prompt.len() - 1;
        let part = same(&self.prompt, toks).min(last).min(toks.len() - 1);
        if self.writing() || part < saved + WORTH || part < self.read {
            return false;
        }
        let near = |m: &usize| *m <= part && part - m < WORTH;
        if part < last && !self.marks.iter().any(near) {
            let i = self.marks.partition_point(|m| *m < part);
            self.marks.insert(i, part);
        }
        true
    }
    /// Prompts are read one at a time, the one with the smallest rank first: the least left to read, but after `PATIENCE` the
    /// first come. None: it has been read.
    fn rank(&self) -> Option<(bool, usize, Instant)> {
        let waited = self.since.elapsed() > PATIENCE;
        (!self.writing()).then(|| (!waited, if waited { 0 } else { self.prompt.len() - self.read }, self.since))
    }
    fn writing(&self) -> bool {
        !self.window.is_empty()
    }
    /// Starts the next pass, over at most `step` tokens of the prompt: waits for it when there is no other request to turn to.
    fn run(&mut self, e: &mut Engine, step: usize) -> Result<()> {
        if !self.writing() {
            let part = &self.prompt[self.read..self.upto().min(self.read + self.chunk.min(step))];
            self.read += part.len();
            return if e.alone { e.read_part(part) } else { e.launch(part, Want::Nothing) };
        }
        match &self.window[..] {
            w if !e.alone => e.launch(w, self.want),
            [t] => e.step(*t, self.want),
            w => e.window(w, self.want),
        }
    }
}

/// The requests' passes follow each other through the cards, so that these work on different conversations at the same time.
/// Of the prompts still to be read only one has turns, so that others' writing is not held up by several.
/// A turn: take the result of the oldest pass, give the last card its part of the next one, start a new pass.
fn work(mut e: Engine, tok: Arc<Tokenizer>, shared_chunk: usize, jobs: mpsc::Receiver<Job>, waiting: Arc<AtomicUsize>, ending: Arc<AtomicBool>) {
    struct Active {
        slot: usize,
        answer: Answer,
        tx: UnboundedSender<Msg>,
    }
    let go = |tx: &UnboundedSender<Msg>| !tx.is_closed() && !ending.load(Ordering::Relaxed);
    let failed = |e: &mut Engine, tx: &UnboundedSender<Msg>, x: anyhow::Error| {
        eprintln!("request failed: {x:#}");
        let _ = tx.send(Msg::Error(format!("{x:#}")));
        waiting.fetch_sub(1, Ordering::Relaxed);
        // the conversation's caches may be half written: the next one there starts clean
        if let Err(x) = e.reset() {
            eprintln!("the cards do not answer any more, stopping: {x:#}");
            std::process::exit(1);
        }
    };
    let mut active: VecDeque<Active> = VecDeque::new();
    let mut free: Vec<usize> = (0..e.parallel()).collect();
    let mut queue: VecDeque<Job> = VecDeque::new();
    loop {
        if active.is_empty() && queue.is_empty() {
            let Ok(j) = jobs.recv() else { return }; // the server is gone
            queue.push_back(j);
        }
        queue.extend(jobs.try_iter());
        let mut i = 0;
        while i < queue.len() && !free.is_empty() {
            let toks = &queue[i].prompt;
            if go(&queue[i].tx)
                && e.snapshots() > 0
                && !active.is_empty()
                && let saved = e.saved(toks)
                && active.iter_mut().any(|a| a.answer.reads_for(toks, saved))
            {
                i += 1;
                continue;
            }
            let j = queue.remove(i).unwrap();
            if !go(&j.tx) {
                waiting.fetch_sub(1, Ordering::Relaxed);
                continue;
            }
            let slot = e.slot_for(&j.prompt, &free).unwrap();
            e.select(slot);
            match Answer::begin(&mut e, j.prompt, j.shared, j.max_tokens, j.params, j.stop) {
                Ok(answer) => {
                    free.retain(|s| *s != slot);
                    active.push_back(Active { slot, answer, tx: j.tx });
                }
                Err(x) => failed(&mut e, &j.tx, x),
            }
        }
        let Some(mut a) = active.pop_front() else { continue };
        let first = active.iter().chain([&a]).filter_map(|o| Some((o.answer.rank()?, o.slot))).min().map(|o| o.1);
        let waits = |o: &Active| !o.answer.writing() && Some(o.slot) != first;
        e.select(a.slot);
        if waits(&a) && go(&a.tx) {
            // a shorter prompt may have come between two of its steps
            match e.land() {
                Ok(()) => active.push_back(a),
                Err(x) => {
                    failed(&mut e, &a.tx, x);
                    free.push(a.slot);
                }
            }
            continue;
        }
        e.alone = active.iter().all(waits);
        let r = a.answer.take(&mut e, &tok, &mut |s| go(&a.tx) && (s.is_empty() || a.tx.send(Msg::Text(s)).is_ok()));
        // the last card need not wait until the new pass is started
        if let Some(at) = active.iter().position(|o| !waits(o)) {
            let n = &active[at];
            e.select(n.slot);
            let ahead = e.approach();
            if let Err(x) = ahead {
                let n = active.remove(at).unwrap();
                failed(&mut e, &n.tx, x);
                free.push(n.slot);
            }
            e.select(a.slot);
        }
        // others' next tokens wait behind this pass: a prompt is read in smaller steps while there are any
        let step = if active.iter().any(|o| o.answer.writing()) { shared_chunk } else { usize::MAX };
        match r.and_then(|more| if more { a.answer.run(&mut e, step).map(|_| true) } else { Ok(false) }) {
            Ok(true) => {
                active.push_back(a);
                continue;
            }
            Ok(false) => {
                let (s, prompt) = (&a.answer.st, a.answer.prompt.len());
                let (read, write) = (prompt - s.cached, s.generated.saturating_sub(1));
                eprintln!(
                    "prompt {prompt} ({} cached), read {read} in {:.2} s ({:.0} tok/s), wrote {} in {:.2} s ({:.1} tok/s), {}, drafts {}/{}, {} other request(s)",
                    s.cached, s.read_s, read as f64 / s.read_s.max(1e-9), s.generated, s.write_s, write as f64 / s.write_s.max(1e-9), s.finish,
                    s.stood.iter().flatten().sum::<usize>(), s.tried.iter().flatten().sum::<usize>(), active.len()
                );
                let _ = a.tx.send(Msg::Done { finish: s.finish, prompt, cached: s.cached, generated: s.generated });
                waiting.fetch_sub(1, Ordering::Relaxed);
            }
            Err(x) => failed(&mut e, &a.tx, x),
        }
        free.push(a.slot);
    }
}

struct Fail(StatusCode, String);
impl IntoResponse for Fail {
    fn into_response(self) -> Response {
        let kind = if self.0.is_client_error() { "invalid_request_error" } else { "server_error" };
        (self.0, Json(json!({"error": {"message": self.1, "type": kind, "code": self.0.as_u16()}}))).into_response()
    }
}
fn bad(e: impl std::fmt::Display) -> Fail {
    Fail(StatusCode::BAD_REQUEST, e.to_string())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct Body {
    messages: Option<Vec<Value>>,
    prompt: Option<Value>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<Value>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    seed: Option<i64>,
    stop: Option<OneOrMany>,
    n: Option<usize>,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    reasoning_effort: Option<String>,
    chat_template_kwargs: Option<Value>,
}

impl App {
    fn params(&self, b: &Body) -> Result<Params, Fail> {
        let d = &self.defaults;
        let p = Params {
            temperature: b.temperature.unwrap_or(d.temperature),
            top_k: b.top_k.map_or(d.top_k, |k| k.max(0) as usize),
            top_p: b.top_p.unwrap_or(d.top_p),
            min_p: b.min_p.unwrap_or(d.min_p),
            seed: b.seed.map(|s| s as u64),
        };
        if !(p.temperature >= 0.0 && p.temperature.is_finite()) || !(0.0..=1.0).contains(&p.top_p) || !(0.0..=1.0).contains(&p.min_p) {
            return Err(bad("temperature must be 0 or more, top_p and min_p from 0 to 1"));
        }
        if b.n.is_some_and(|n| n != 1) {
            return Err(bad("n must be 1"));
        }
        Ok(p)
    }
    fn submit(&self, b: &Body, prompt: Vec<i32>, shared: usize) -> Result<UnboundedReceiver<Msg>, Fail> {
        let params = self.params(b)?;
        if prompt.is_empty() {
            return Err(bad("the prompt is empty"));
        }
        if prompt.len() >= self.max_ctx {
            return Err(bad(format!("the prompt has {} tokens; the context holds {}", prompt.len(), self.max_ctx)));
        }
        let stop = match &b.stop {
            None => vec![],
            Some(OneOrMany::One(s)) => vec![s.clone()],
            Some(OneOrMany::Many(v)) => v.clone(),
        };
        let stop = stop.into_iter().filter(|s| !s.is_empty()).collect();
        let (tx, rx) = unbounded_channel();
        let max_tokens = b.max_completion_tokens.or(b.max_tokens).unwrap_or(usize::MAX);
        self.waiting.fetch_add(1, Ordering::Relaxed);
        self.jobs
            .send(Job { prompt, shared, max_tokens, params, stop, tx })
            .map_err(|_| Fail(StatusCode::INTERNAL_SERVER_ERROR, "the engine has stopped".into()))?;
        Ok(rx)
    }
    fn id(&self, kind: &str) -> String {
        format!("{kind}-{:x}-{}", now(), self.ids.fetch_add(1, Ordering::Relaxed))
    }
}

fn now() -> u64 {
    UNIX_EPOCH.elapsed().map_or(0, |d| d.as_secs())
}

fn usage(prompt: usize, cached: usize, generated: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": generated, "total_tokens": prompt + generated, "prompt_tokens_details": {"cached_tokens": cached}})
}

fn sse(rx: UnboundedReceiver<Value>) -> Response {
    let s = UnboundedReceiverStream::new(rx).map(|v| Ok::<_, Infallible>(Event::default().data(if v.is_null() { "[DONE]".into() } else { v.to_string() })));
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

async fn chat(State(app): State<Arc<App>>, Json(b): Json<Body>) -> Result<Response, Fail> {
    let messages = b.messages.as_ref().filter(|m| !m.is_empty()).ok_or_else(|| bad("messages is missing or empty"))?;
    if messages.iter().any(has_media) {
        return Err(bad("this server takes text only: images, video and audio are not supported"));
    }
    let tools = if b.tool_choice.as_ref().is_some_and(|c| c == "none") { None } else { b.tools.as_ref() };
    let kw = |k: &str| b.chat_template_kwargs.as_ref().and_then(|o| o.get(k));
    let mut effort = b.reasoning_effort.clone().or_else(|| kw("reasoning_effort")?.as_str().map(Into::into));
    if kw("enable_thinking") == Some(&json!(false)) {
        effort = Some("off".into());
    }
    let text = app.template.render(&app.tok, messages, tools, effort.as_deref()).map_err(bad)?;
    let mut parser = Parser::new(text.trim_end().ends_with("<think>"), tools.cloned());
    let (prompt, user) = (app.tok.encode(&text), app.tok.encode("<|im_start|>user"));
    let shared = prompt.windows(user.len()).position(|w| w == user).unwrap_or(0);
    let mut rx = app.submit(&b, prompt, shared)?;
    let (id, created, model) = (app.id("chatcmpl"), now(), app.name.clone());
    let call = |i: usize, name: String, arguments: String| json!({"index": i, "id": format!("call_{id}_{i}"), "type": "function", "function": {"name": name, "arguments": arguments}});

    if !b.stream {
        let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), vec![]);
        let mut take = |ps: Vec<Piece>| {
            for p in ps {
                match p {
                    Piece::Content(s) => content.push_str(&s),
                    Piece::Reasoning(s) => reasoning.push_str(&s),
                    Piece::Call { name, arguments } => calls.push(call(calls.len(), name, arguments)),
                }
            }
        };
        while let Some(m) = rx.recv().await {
            match m {
                Msg::Text(s) => take(parser.push(&s)),
                Msg::Error(e) => return Err(Fail(StatusCode::INTERNAL_SERVER_ERROR, e)),
                Msg::Done { finish, prompt, cached, generated } => {
                    take(parser.finish());
                    let mut msg = json!({"role": "assistant", "content": content});
                    if !reasoning.is_empty() {
                        msg["reasoning_content"] = json!(reasoning.trim_end());
                    }
                    let finish = if calls.is_empty() { finish } else { "tool_calls" };
                    if !calls.is_empty() {
                        msg["tool_calls"] = json!(calls);
                    }
                    return Ok(Json(json!({
                        "id": id, "object": "chat.completion", "created": created, "model": model,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                        "usage": usage(prompt, cached, generated),
                    }))
                    .into_response());
                }
            }
        }
        return Err(Fail(StatusCode::INTERNAL_SERVER_ERROR, "the engine dropped the request".into()));
    }

    let with_usage = b.stream_options.as_ref().is_some_and(|o| o["include_usage"] == true);
    let (tx, out) = unbounded_channel();
    tokio::spawn(async move {
        let chunk = |delta: Value, finish: Value| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
        let mut n = 0;
        // The role goes out with the first text, not at once: clients take the first chunk to mean the prompt has been read
        let mut begun = false;
        let mut begin = || std::mem::replace(&mut begun, true) || tx.send(chunk(json!({"role": "assistant", "content": ""}), Value::Null)).is_ok();
        let mut send = |ps: Vec<Piece>| {
            (ps.is_empty() || begin()) && ps.into_iter().all(|p| {
                let d = match p {
                    Piece::Content(s) => json!({"content": s}),
                    Piece::Reasoning(s) => json!({"reasoning_content": s}),
                    Piece::Call { name, arguments } => {
                        n += 1;
                        json!({"tool_calls": [{"index": n - 1, "id": format!("call_{id}_{}", n - 1), "type": "function", "function": {"name": name, "arguments": arguments}}]})
                    }
                };
                tx.send(chunk(d, Value::Null)).is_ok()
            })
        };
        loop {
            // a client that leaves closes `tx`; dropping `rx` then stops the engine
            let m = tokio::select! { m = rx.recv() => m, _ = tx.closed() => return };
            match m {
                Some(Msg::Text(s)) => {
                    if !send(parser.push(&s)) {
                        return;
                    }
                }
                Some(Msg::Done { finish, prompt, cached, generated }) => {
                    send(parser.finish());
                    begin();   // an answer without any text
                    let _ = tx.send(chunk(json!({}), json!(if n > 0 { "tool_calls" } else { finish })));
                    if with_usage {
                        let _ = tx.send(json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage(prompt, cached, generated)}));
                    }
                    let _ = tx.send(Value::Null);
                    return;
                }
                Some(Msg::Error(e)) => {
                    let _ = tx.send(json!({"error": {"message": e, "type": "server_error"}}));
                    return;
                }
                None => return,
            }
        }
    });
    Ok(sse(out))
}

fn has_media(m: &Value) -> bool {
    m["content"].as_array().is_some_and(|a| a.iter().any(|p| p.is_object() && p["type"] != "text"))
}

/// Raw text completion. The prompt is text (special tokens in it count) or a list of token ids.
async fn complete(State(app): State<Arc<App>>, Json(b): Json<Body>) -> Result<Response, Fail> {
    let prompt = match &b.prompt {
        Some(Value::String(s)) => app.tok.encode(s),
        Some(v) => serde_json::from_value::<Vec<i32>>(v.clone()).map_err(|_| bad("prompt must be one text or one list of token ids"))?,
        None => return Err(bad("prompt is missing")),
    };
    let mut rx = app.submit(&b, prompt, 0)?;
    let (id, created, model) = (app.id("cmpl"), now(), app.name.clone());
    let body = move |text: &str, finish: Value| json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}]});
    if !b.stream {
        let mut text = String::new();
        while let Some(m) = rx.recv().await {
            match m {
                Msg::Text(s) => text.push_str(&s),
                Msg::Error(e) => return Err(Fail(StatusCode::INTERNAL_SERVER_ERROR, e)),
                Msg::Done { finish, prompt, cached, generated } => {
                    let mut r = body(&text, json!(finish));
                    r["usage"] = usage(prompt, cached, generated);
                    return Ok(Json(r).into_response());
                }
            }
        }
        return Err(Fail(StatusCode::INTERNAL_SERVER_ERROR, "the engine dropped the request".into()));
    }
    let (tx, out) = unbounded_channel();
    tokio::spawn(async move {
        loop {
            let m = tokio::select! { m = rx.recv() => m, _ = tx.closed() => return };
            let (v, end) = match m {
                Some(Msg::Text(s)) => (body(&s, Value::Null), false),
                Some(Msg::Done { finish, prompt, cached, generated }) => {
                    let mut r = body("", json!(finish));
                    r["usage"] = usage(prompt, cached, generated);
                    (r, true)
                }
                Some(Msg::Error(e)) => (json!({"error": {"message": e, "type": "server_error"}}), true),
                None => return,
            };
            let _ = tx.send(v);
            if end {
                let _ = tx.send(Value::Null);
                return;
            }
        }
    });
    Ok(sse(out))
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": app.name, "object": "model", "owned_by": "pulsar", "context_length": app.max_ctx}]}))
}
async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"status": "ok", "model": app.name, "requests": app.waiting.load(Ordering::Relaxed)}))
}

async fn auth(State(app): State<Arc<App>>, r: Request, next: Next) -> Response {
    if let Some(k) = &app.key {
        let given = r.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
        // compared in full whatever differs, so the time taken says nothing about the key
        let same = given.is_some_and(|g| g.len() == k.len() && g.bytes().zip(k.bytes()).fold(0, |a, (x, y)| a | (x ^ y)) == 0);
        if !same {
            return Fail(StatusCode::UNAUTHORIZED, "wrong or missing API key".into()).into_response();
        }
    }
    next.run(r).await
}

pub struct Setup {
    pub addr: String,
    pub name: String,
    pub key: Option<String>,
    pub defaults: Params,
    /// prompt tokens read at a time while other requests are writing
    pub shared_chunk: usize,
}

pub fn serve(e: Engine, tok: Tokenizer, template: Template, s: Setup) -> Result<()> {
    let (jobs, rx) = mpsc::channel();
    let (tok, waiting) = (Arc::new(tok), Arc::new(AtomicUsize::new(0)));
    let app = Arc::new(App {
        jobs, tok: tok.clone(), template, name: s.name, defaults: s.defaults, max_ctx: e.max_ctx, key: s.key, waiting: waiting.clone(), ids: AtomicU64::new(0),
    });
    let ending = Arc::new(AtomicBool::new(false));
    let flag = ending.clone();
    let engine = std::thread::Builder::new().name("engine".into()).spawn(move || work(e, tok, s.shared_chunk, rx, waiting, flag))?;
    let api = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(complete))
        .route("/v1/models", get(models))
        .layer(axum::middleware::from_fn_with_state(app.clone(), auth))
        .route("/health", get(health))
        .layer(DefaultBodyLimit::max(64 << 20))
        .with_state(app);
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?.block_on(async move {
        let l = tokio::net::TcpListener::bind(&s.addr).await?;
        eprintln!("serving on http://{}/v1", l.local_addr()?);
        axum::serve(l, api)
            .with_graceful_shutdown(async move {
                let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("a signal handler");
                tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
                eprintln!("stopping");
                ending.store(true, Ordering::Relaxed); // the answer in progress ends here
            })
            .await?;
        Ok::<_, anyhow::Error>(())
    })?;
    // the server is gone and the queue with it; the cards must be idle before the process ends
    engine.join().expect("the engine thread panicked");
    Ok(())
}
