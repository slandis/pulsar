//! The model's chat format: the GGUF's Jinja template on the way in, reasoning and tool calls on the way out.
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, anyhow};
use minijinja::value::{Kwargs, Value as JValue};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::{Map, Value, json};

pub struct Template {
    env: Environment<'static>,
    /// The efforts the template knows: whether `medium` is one, and whether `off` is, rather than enable_thinking=false.
    medium: bool,
    off: bool,
}

/// JSON the way Python's json.dumps writes it (", " and ": "), which is what the model was trained on.
fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                py_json(x, out);
            }
            out.push('}');
        }
        x => out.push_str(&x.to_string()),
    }
}

impl Template {
    pub fn new(source: &str) -> Result<Self> {
        // transformers' {% generation %} marks the assistant's text for training; the rendered text is the same without
        let tags = fancy_regex::Regex::new(r"\{%-?\s*(?:end)?generation\s*-?%\}")?;
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |m: String| -> Result<JValue, Error> { Err(Error::new(ErrorKind::InvalidOperation, m)) });
        env.add_filter("tojson", |v: JValue, _: Kwargs| -> Result<JValue, Error> {
            let v = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::BadSerialization, e.to_string()))?;
            let mut s = String::new();
            py_json(&v, &mut s);
            Ok(JValue::from_safe_string(s))
        });
        env.add_template_owned("chat", tags.replace_all(source, "").into_owned()).context("the model's chat template does not compile")?;
        Ok(Self { env, medium: source.contains("'medium'"), off: source.contains("'off'") })
    }

    /// The prompt for `messages`. Their text cannot produce control tokens (`Tokenizer::defuse`).
    pub fn render(&self, tok: &Tokenizer, messages: &[Value], tools: Option<&Value>, effort: Option<&str>) -> Result<String> {
        let messages: Vec<Value> = messages.iter().map(|m| defuse(tok, &normalize(m))).collect();
        let mut ctx = Map::new();
        ctx.insert("messages".into(), Value::Array(messages));
        ctx.insert("add_generation_prompt".into(), json!(true));
        if let Some(t) = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
            ctx.insert("tools".into(), defuse(tok, t));
        }
        if let Some(e) = effort {
            let e = match e {
                "none" | "off" | "minimal" => "off",
                "low" => "low",
                "medium" if self.medium => "medium",
                "medium" | "high" => "high",
                "xhigh" | "max" => "xhigh",
                _ => return Err(anyhow!("reasoning_effort {e:?} is unknown: none, minimal, low, medium, high or xhigh")),
            };
            if e == "off" && !self.off {
                ctx.insert("enable_thinking".into(), json!(false));
            } else {
                ctx.insert("reasoning_effort".into(), json!(e));
            }
        }
        self.env.get_template("chat")?.render(JValue::from_serialize(&ctx)).map_err(|e| anyhow!("{}", e.detail().map_or(e.to_string(), str::to_string)))
    }
}

fn defuse(tok: &Tokenizer, v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(tok.defuse(s)),
        Value::Array(a) => Value::Array(a.iter().map(|x| defuse(tok, x)).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (tok.defuse(k), defuse(tok, x))).collect()),
        x => x.clone(),
    }
}

/// OpenAI sends a tool call's arguments as JSON text; the template wants the object.
fn normalize(m: &Value) -> Value {
    let mut m = m.clone();
    if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for c in calls {
            if let Some(a) = c.pointer_mut("/function/arguments")
                && let Some(v) = a.as_str().and_then(|s| serde_json::from_str::<Value>(s).ok())
                && v.is_object()
            {
                *a = v;
            }
        }
    }
    m
}

#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Reasoning(String),
    Content(String),
    Call { name: String, arguments: String },
}

/// Splits a reply, as it streams in, into reasoning (up to </think>), content and tool calls.
pub struct Parser {
    buf: String,
    thinking: bool,
    /// Give back tool calls; else their text stays content.
    tools: Option<Value>,
    trim: bool,
}

const END_THINK: &str = "</think>";
const CALL: &str = "<tool_call>";
const END_CALL: &str = "</tool_call>";

/// How many bytes at the end of `s` could be the start of `tag`.
fn partial(s: &str, tag: &str) -> usize {
    (1..tag.len()).rev().find(|n| s.ends_with(&tag[..*n])).unwrap_or(0)
}

impl Parser {
    /// `thinking`: the prompt left a <think> open.
    pub fn new(thinking: bool, tools: Option<Value>) -> Self {
        Self { buf: String::new(), thinking, tools, trim: true }
    }
    pub fn push(&mut self, s: &str) -> Vec<Piece> {
        self.buf.push_str(s);
        self.drain(false)
    }
    pub fn finish(&mut self) -> Vec<Piece> {
        self.drain(true)
    }
    fn text(&mut self, n: usize, out: &mut Vec<Piece>) {
        let mut s: String = self.buf.drain(..n).collect();
        if self.trim {
            s = s.trim_start().to_string();
        }
        if !s.is_empty() {
            self.trim = false;
            out.push(if self.thinking { Piece::Reasoning(s) } else { Piece::Content(s) });
        }
    }
    fn drain(&mut self, end: bool) -> Vec<Piece> {
        let mut out = vec![];
        loop {
            if self.thinking {
                if let Some(i) = self.buf.find(END_THINK) {
                    self.text(i, &mut out);
                    self.buf.drain(..END_THINK.len());
                    (self.thinking, self.trim) = (false, true);
                    continue;
                }
                let keep = if end { 0 } else { partial(&self.buf, END_THINK) };
                self.text(self.buf.len() - keep, &mut out);
                return out;
            }
            if self.tools.is_none() {
                self.text(self.buf.len(), &mut out);
                return out;
            }
            let Some(i) = self.buf.find(CALL) else {
                let keep = if end { 0 } else { partial(&self.buf, CALL) };
                self.text(self.buf.len() - keep, &mut out);
                return out;
            };
            self.text(i, &mut out);
            let Some(e) = self.buf.find(END_CALL) else {
                if end {
                    self.text(self.buf.len(), &mut out); // cut off mid-call: hand it over as text
                }
                return out;
            };
            let block: String = self.buf.drain(..e + END_CALL.len()).collect();
            match parse_call(&block[CALL.len()..e], self.tools.as_ref().unwrap()) {
                Some(c) => out.push(c),
                None => out.push(Piece::Content(block)),
            }
            self.trim = true;
        }
    }
}

/// <function=NAME> <parameter=KEY> value </parameter> ... </function>
fn parse_call(s: &str, tools: &Value) -> Option<Piece> {
    let s = s.trim().strip_prefix("<function=")?;
    let (name, mut rest) = s.split_once('>')?;
    let name = name.trim();
    let props = tools.as_array()?.iter().map(|t| t.get("function").unwrap_or(t)).find(|f| f["name"] == name).and_then(|f| f.pointer("/parameters/properties"));
    let mut args = Map::new();
    while let Some(i) = rest.find("<parameter=") {
        let (key, r) = rest[i + 11..].split_once('>')?;
        let (val, r) = r.split_once("</parameter>")?;
        let val = val.strip_prefix('\n').unwrap_or(val);
        let val = val.strip_suffix('\n').unwrap_or(val);
        let key = key.trim();
        // a parameter declared as text stays text; anything else is read as JSON when it is JSON
        let is_text = props.and_then(|p| p.get(key)).and_then(|p| p.get("type")).is_none_or(|t| t == "string");
        let v = if is_text { Value::String(val.into()) } else { serde_json::from_str(val).unwrap_or_else(|_| Value::String(val.into())) };
        args.insert(key.into(), v);
        rest = r;
    }
    Some(Piece::Call { name: name.into(), arguments: Value::Object(args).to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(p: &mut Parser, text: &str, step: usize) -> Vec<Piece> {
        let c: Vec<char> = text.chars().collect();
        let mut out: Vec<Piece> = vec![];
        let all: Vec<Piece> = c.chunks(step).flat_map(|s| p.push(&s.iter().collect::<String>())).collect();
        for x in all.into_iter().chain(p.finish()) {
            match (out.last_mut(), x) {
                (Some(Piece::Content(a)), Piece::Content(b)) | (Some(Piece::Reasoning(a)), Piece::Reasoning(b)) => a.push_str(&b),
                (_, x) => out.push(x),
            }
        }
        out
    }
    #[test]
    fn splits_a_reply_however_it_is_cut() {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"properties": {"n": {"type": "integer"}, "s": {"type": "string"}}}}}]);
        let text = "hm < so</think>\n\nOk.<tool_call>\n<function=f>\n<parameter=n>\n3\n</parameter>\n<parameter=s>\n4\nx\n</parameter>\n</function>\n</tool_call>";
        for step in [1, 2, 3, 7, 500] {
            let got = run(&mut Parser::new(true, Some(tools.clone())), text, step);
            let want = vec![
                Piece::Reasoning("hm < so".into()),
                Piece::Content("Ok.".into()),
                Piece::Call { name: "f".into(), arguments: r#"{"n":3,"s":"4\nx"}"#.into() },
            ];
            assert_eq!(got, want, "step {step}");
        }
    }
    #[test]
    fn an_unfinished_call_is_text() {
        let got = run(&mut Parser::new(false, Some(json!([]))), "a <tool_call>\n<func", 3);
        assert_eq!(got, vec![Piece::Content("a <tool_call>\n<func".into())]);
    }
    #[test]
    fn json_is_spaced_as_python_does() {
        let mut s = String::new();
        py_json(&json!({"a": [1, "x: y"], "b": {}}), &mut s);
        assert_eq!(s, r#"{"a": [1, "x: y"], "b": {}}"#);
    }
}
