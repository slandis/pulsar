//! Byte-level BPE from the GGUF's vocabulary (pre-tokenizer "qwen4", also called "qwen35").
use crate::gguf::{Gguf, Value};
use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{Result, ensure};
use fancy_regex::Regex;
use std::collections::HashMap;

const PRE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Put into untrusted text inside anything that spells a control token, so that it stays text (`Tokenizer::defuse`);
/// `encode` drops it again. A private-use character that no real text holds.
const GUARD: char = '\u{F8F0}';

pub struct Tokenizer {
    /// each token's bytes
    bytes: Vec<Vec<u8>>,
    /// control tokens that mark turns (<|im_end|> and the like) and never show in text. <think> and <tool_call> are
    /// control tokens too, but the reply's parser needs to see them
    hidden: Vec<bool>,
    byte_ids: [u32; 256],
    /// (left, right) -> (rank, merged)
    merges: HashMap<(u32, u32), (u32, u32)>,
    special: AhoCorasick,
    special_ids: Vec<u32>,
    pre: Regex,
    pub eos: Vec<i32>,
}

/// GPT-2's printable stand-ins for bytes.
fn byte_chars() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut next = 256;
    for b in 0..256u32 {
        let plain = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        t[b as usize] = char::from_u32(if plain {
            b
        } else {
            next += 1;
            next - 1
        })
        .unwrap();
    }
    t
}

impl Tokenizer {
    pub fn new(g: &Gguf) -> Result<Self> {
        let (model, pre) = (g.str("tokenizer.ggml.model")?, g.str("tokenizer.ggml.pre")?);
        ensure!(model == "gpt2" && matches!(pre, "qwen4" | "qwen35"), "the tokenizer is {model}/{pre}; this engine knows gpt2/qwen4 and qwen35");
        let text = |v: &Value| if let Value::Str(s) = v { s.clone() } else { String::new() };
        let toks: Vec<String> = g.arr("tokenizer.ggml.tokens")?.iter().map(text).collect();
        let types = g.ints("tokenizer.ggml.token_type")?;
        ensure!(types.len() == toks.len(), "the vocabulary and its token types differ in length");
        let ids: HashMap<&str, u32> = toks.iter().enumerate().map(|(i, t)| (t.as_str(), i as u32)).collect();
        let chars = byte_chars();
        let back: HashMap<char, u8> = chars.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        // 3: control, 4: user-defined; both are matched whole and stored as plain text
        let whole = |i: usize| matches!(types[i], 3 | 4);
        let bytes = toks
            .iter()
            .enumerate()
            .map(|(i, t)| if whole(i) { t.as_bytes().to_vec() } else { t.chars().filter_map(|c| back.get(&c).copied()).collect() })
            .collect();
        let mut byte_ids = [0; 256];
        for b in 0..256 {
            let id = ids.get(chars[b].to_string().as_str());
            ensure!(id.is_some(), "the vocabulary has no token for byte {b}");
            byte_ids[b] = *id.unwrap();
        }
        let mut merges = HashMap::new();
        for (rank, m) in g.arr("tokenizer.ggml.merges")?.iter().enumerate() {
            let m = text(m);
            if let Some((a, b)) = m.split_once(' ')
                && let (Some(x), Some(y), Some(z)) = (ids.get(a), ids.get(b), ids.get(format!("{a}{b}").as_str()))
            {
                merges.entry((*x, *y)).or_insert((rank as u32, *z));
            }
        }
        let special_ids: Vec<u32> = (0..toks.len()).filter(|i| whole(*i) && !toks[*i].is_empty()).map(|i| i as u32).collect();
        let special_text: Vec<String> = special_ids.iter().map(|i| toks[*i as usize].clone()).collect();
        let special = AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(&special_text)?;
        let mut eos = vec![g.int("tokenizer.ggml.eos_token_id")? as i32];
        if let Some(i) = ids.get("<|endoftext|>") {
            eos.push(*i as i32);
        }
        let hidden = toks.iter().zip(&types).map(|(s, t)| *t == 3 && s.starts_with("<|")).collect();
        Ok(Self { bytes, hidden, byte_ids, merges, special, special_ids, pre: Regex::new(PRE)?, eos })
    }

    /// Text from outside (a message, a document) made safe to place in a prompt: what spells a special token in it will
    /// be encoded as ordinary text.
    pub fn defuse(&self, text: &str) -> String {
        let text = text.replace(GUARD, "");
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        for m in self.special.find_iter(&text) {
            let first = text[m.start()..].chars().next().unwrap().len_utf8();
            out.push_str(&text[at..m.start() + first]);
            out.push(GUARD);
            at = m.start() + first;
        }
        out.push_str(&text[at..]);
        out
    }

    /// Special tokens in `text` become their ids.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = vec![];
        let mut at = 0;
        for m in self.special.find_iter(text) {
            self.encode_plain(&text[at..m.start()], &mut out);
            out.push(self.special_ids[m.pattern().as_usize()] as i32);
            at = m.end();
        }
        self.encode_plain(&text[at..], &mut out);
        out
    }
    fn encode_plain(&self, text: &str, out: &mut Vec<i32>) {
        let clean;
        let text = if text.contains(GUARD) {
            clean = text.replace(GUARD, "");
            &clean
        } else {
            text
        };
        // the pattern matches every character, so an error (backtracking limit) is the only way to miss text
        let mut at = 0;
        for m in self.pre.find_iter(text) {
            let Ok(m) = m else { break };
            self.bpe(m.as_str().as_bytes(), out);
            at = m.end();
        }
        self.bpe(&text.as_bytes()[at..], out);
    }
    fn bpe(&self, piece: &[u8], out: &mut Vec<i32>) {
        let mut s: Vec<u32> = piece.iter().map(|b| self.byte_ids[*b as usize]).collect();
        while s.len() > 1 {
            let best = (0..s.len() - 1).filter_map(|i| self.merges.get(&(s[i], s[i + 1]))).min_by_key(|m| m.0);
            let Some(&(rank, to)) = best else { break };
            let (mut r, mut w) = (0, 0);
            while r < s.len() {
                if r + 1 < s.len() && self.merges.get(&(s[r], s[r + 1])).is_some_and(|m| m.0 == rank) {
                    s[w] = to;
                    r += 2;
                } else {
                    s[w] = s[r];
                    r += 1;
                }
                w += 1;
            }
            s.truncate(w);
        }
        out.extend(s.iter().map(|i| *i as i32));
    }
    /// A token's text as bytes; nothing for hidden ones.
    pub fn bytes(&self, id: i32) -> &[u8] {
        match self.bytes.get(id as usize) {
            Some(_) if self.hidden[id as usize] => &[],
            Some(b) => b,
            None => &[],
        }
    }
}

/// Turns a stream of tokens into text, holding back incomplete UTF-8.
#[derive(Default)]
pub struct Detok {
    held: Vec<u8>,
}
impl Detok {
    pub fn push(&mut self, b: &[u8]) -> String {
        self.held.extend_from_slice(b);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.held) {
                Ok(s) => {
                    out.push_str(s);
                    self.held.clear();
                    return out;
                }
                Err(e) => {
                    let n = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.held[..n]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.held.drain(..n + bad);
                        }
                        None => {
                            self.held.drain(..n);
                            return out;
                        }
                    }
                }
            }
        }
    }
    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.held)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detok_holds_split_characters() {
        let mut d = Detok::default();
        let b = "a€b".as_bytes();
        assert_eq!(d.push(&b[..2]), "a");
        assert_eq!(d.push(&b[2..]), "€b");
        assert_eq!(d.push(&[0xff, b'x']), "\u{FFFD}x");
        assert_eq!(d.push(&[0xe2]), "");
        assert_eq!(d.finish(), "\u{FFFD}");
    }
    #[test]
    fn byte_table_is_a_bijection() {
        let c = byte_chars();
        assert_eq!(c.iter().collect::<std::collections::HashSet<_>>().len(), 256);
        assert_eq!((c[b' ' as usize], c[b'\n' as usize], c[b'A' as usize]), ('Ġ', 'Ċ', 'A'));
    }
}
