//! The prompt's text without the line numbers and diff marks it shows files with, for copying (`Engine::look_up`): an
//! answer that rewrites a file shown by `cat -n`, a Read tool (`  41→`), `grep -n` or a unified diff writes its lines
//! without them, and so a copy from the text as shown breaks at every line.

/// The prompt's tokens as they read without line numbers (`strip`), or none when it shows no numbered lines.
pub fn aside(tok: &crate::tokenizer::Tokenizer, prompt: &[i32]) -> Vec<i32> {
    let bytes: Vec<u8> = prompt.iter().flat_map(|t| tok.bytes(*t).iter().copied()).collect();
    strip(&String::from_utf8_lossy(&bytes)).map_or(vec![], |s| tok.encode(&s))
}

/// How a line's prefix numbers it.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// `cat -n` and Read tools: spaces, the number, a tab or an arrow
    Listing,
    /// `grep -n`: the number between two colons (a match) or two dashes (context), a file name before it if any
    Grep,
}

/// The prefix's kind, length in bytes and number.
fn prefix(line: &str) -> Option<(Kind, usize, u64)> {
    let b = line.as_bytes();
    let lead = b.iter().take_while(|c| **c == b' ').count();
    let digits = b[lead..].iter().take_while(|c| c.is_ascii_digit()).count();
    if (1..=9).contains(&digits) {
        let n: u64 = line[lead..lead + digits].parse().ok()?;
        let rest = &line[lead + digits..];
        if rest.starts_with('\t') {
            return Some((Kind::Listing, lead + digits + 1, n));
        }
        if rest.starts_with('→') {
            return Some((Kind::Listing, lead + digits + '→'.len_utf8(), n));
        }
    }
    // grep: [NAME SEP] DIGITS SEP, the name without white space, SEP ':' or '-'
    if lead > 0 {
        return None;
    }
    let end = line.find(|c: char| c.is_whitespace()).unwrap_or(line.len());
    let head = &line[..end];
    for (i, c) in head.char_indices().filter(|(i, c)| *i > 0 && (*c == ':' || *c == '-')) {
        // the number right after this separator, then the same separator again
        let after = &line[i + 1..];
        let d = after.bytes().take_while(|c| c.is_ascii_digit()).count();
        if (1..=9).contains(&d) && after[d..].starts_with(c) {
            return Some((Kind::Grep, i + 1 + d + 1, after[..d].parse().ok()?));
        }
    }
    let d = b.iter().take_while(|c| c.is_ascii_digit()).count();
    if (1..=9).contains(&d) && matches!(b.get(d), Some(b':') | Some(b'-')) {
        return Some((Kind::Grep, d + 1, line[..d].parse().ok()?));
    }
    None
}

/// The fewest numbered lines in a row that count as a listing; fewer could be anything, such as times of day.
const RUN: usize = 3;

/// `text` with numbered listings, grep output and unified diffs as their files' own lines; None when it has none.
pub fn strip(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut cut = vec![0usize; lines.len()]; // bytes taken off the front of each line
    let mut drop = vec![false; lines.len()];
    // numbered lines: runs of one kind whose numbers grow
    let mut i = 0;
    while i < lines.len() {
        let Some((kind, _, mut last)) = prefix(lines[i]) else { i += 1; continue };
        let mut j = i + 1;
        while let Some((k, _, n)) = lines.get(j).and_then(|l| prefix(l)) {
            if k != kind || n <= last || (kind == Kind::Listing && n != last + 1) {
                break;
            }
            (last, j) = (n, j + 1);
        }
        if j - i >= RUN {
            for k in i..j {
                cut[k] = prefix(lines[k]).unwrap().1;
            }
        }
        i = j;
    }
    // unified diffs: in a hunk, the old lines go and the others lose their mark
    let mut in_hunk = false;
    for (k, l) in lines.iter().enumerate() {
        if l.starts_with("@@ ") && l[3..].contains(" @@") {
            (in_hunk, drop[k]) = (true, true);
            continue;
        }
        if !in_hunk {
            continue;
        }
        match l.as_bytes().first() {
            Some(b' ') | Some(b'+') => cut[k] = 1,
            Some(b'-') | Some(b'\\') => drop[k] = true,
            _ => in_hunk = false,
        }
        if l.starts_with("+++ ") || l.starts_with("--- ") {
            (in_hunk, cut[k], drop[k]) = (false, 0, false);
        }
    }
    if cut.iter().all(|c| *c == 0) && !drop.iter().any(|d| *d) {
        return None;
    }
    Some(lines.iter().enumerate().filter(|(k, _)| !drop[*k]).map(|(k, l)| &l[cut[k]..]).collect())
}

#[cfg(test)]
mod tests {
    use super::strip;

    #[test]
    fn listings() {
        let cat = "Here:\n     1\tfn main() {\n     2\t    println!(\"hi\");\n     3\t}\nthanks";
        assert_eq!(strip(cat).unwrap(), "Here:\nfn main() {\n    println!(\"hi\");\n}\nthanks");
        let read = "    41→  def f(x):\n    42→      return x\n    43→\n    44→  y = 1\n";
        assert_eq!(strip(read).unwrap(), "  def f(x):\n      return x\n\n  y = 1\n");
        // two lines are not a listing, nor numbers that do not count up by one
        assert!(strip("1\ta\n2\tb\n").is_none());
        assert!(strip("1\ta\n3\tb\n4\tc\n").is_none());
    }

    #[test]
    fn grep() {
        let g = "src/a.rs:10:let x = 1;\nsrc/a.rs-11-let y = 2;\nsrc/a.rs:14:let z = 3;\n";
        assert_eq!(strip(g).unwrap(), "let x = 1;\nlet y = 2;\nlet z = 3;\n");
        assert_eq!(strip("3:a\n7:b\n9:c\n").unwrap(), "a\nb\nc\n");
        // times of day and dates are not grep output
        assert!(strip("at 9:15 and 10:30\n").is_none());
        assert!(strip("2026-12-25 was a day\n").is_none());
    }

    #[test]
    fn diffs() {
        let d = "--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n def f():\n-    return 1\n+    return 2\n \n\\ No newline at end of file\nafter\n";
        assert_eq!(strip(d).unwrap(), "--- a/x.py\n+++ b/x.py\ndef f():\n    return 2\n\nafter\n");
    }

    #[test]
    fn plain() {
        assert!(strip("Nothing to see here.\nNot even 3 lines.\n").is_none());
    }
}
