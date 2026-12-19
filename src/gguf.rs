//! GGUF reader: metadata and tensors of a model in one or more shards, memory-mapped.
use anyhow::{Context, Result, anyhow, bail, ensure};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Ty {
    F32 = 0,
    F16 = 1,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ3XXS = 18,
    IQ4NL = 20,
    IQ2S = 22,
    IQ4XS = 23,
    BF16 = 30,
    Q2_0 = 42,
}
impl Ty {
    fn from_gguf(t: u32) -> Option<Self> {
        Some(match t {
            0 => Ty::F32,
            1 => Ty::F16,
            6 => Ty::Q5_0,
            7 => Ty::Q5_1,
            8 => Ty::Q8_0,
            12 => Ty::Q4K,
            13 => Ty::Q5K,
            14 => Ty::Q6K,
            18 => Ty::IQ3XXS,
            20 => Ty::IQ4NL,
            22 => Ty::IQ2S,
            23 => Ty::IQ4XS,
            30 => Ty::BF16,
            42 => Ty::Q2_0,
            _ => return None,
        })
    }
    /// (values, bytes) of one block
    pub fn block(self) -> (usize, usize) {
        match self {
            Ty::F32 => (1, 4),
            Ty::F16 | Ty::BF16 => (1, 2),
            Ty::Q8_0 => (32, 34),
            Ty::Q4K => (256, 144),
            Ty::Q5K => (256, 176),
            Ty::Q6K => (256, 210),
            Ty::IQ4NL => (32, 18),
            Ty::Q5_0 => (32, 22),
            Ty::Q5_1 => (32, 24),
            Ty::Q2_0 => (64, 18),
            Ty::IQ3XXS => (256, 98),
            Ty::IQ2S => (256, 82),
            Ty::IQ4XS => (256, 136),
        }
    }
    pub fn row_bytes(self, n: usize) -> usize {
        let (v, b) = self.block();
        n / v * b
    }
}

#[derive(Debug, Clone)]
struct Info {
    dims: Vec<usize>,
    ty: u32,
    shard: usize,
    off: usize,
}

/// A view of one tensor: `rows` rows of `cols` values (the outer dimensions folded into the rows).
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub ty: Ty,
    pub cols: usize,
    pub rows: usize,
    pub data: &'a [u8],
}
impl<'a> Tensor<'a> {
    pub fn row(&self, r: usize) -> &'a [u8] {
        let b = self.ty.row_bytes(self.cols);
        &self.data[r * b..(r + 1) * b]
    }
}

pub struct Gguf {
    shards: Vec<(PathBuf, Mmap)>,
    kv: HashMap<String, Value>,
    tensors: HashMap<String, Info>,
}

struct Cur<'a> {
    b: &'a [u8],
    o: usize,
}
impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let e = self.o.checked_add(n).filter(|e| *e <= self.b.len()).context("the GGUF header runs past the file")?;
        let s = &self.b[self.o..e];
        self.o = e;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn val(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::Int(self.take(1)?[0] as i64),
            1 => Value::Int(self.take(1)?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(self.take(2)?.try_into()?) as i64),
            3 => Value::Int(i16::from_le_bytes(self.take(2)?.try_into()?) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_le_bytes(self.take(4)?.try_into()?) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.val(et)?);
                }
                Value::Arr(v)
            }
            10 | 11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_le_bytes(self.take(8)?.try_into()?)),
            _ => bail!("GGUF value type {t} is unknown"),
        })
    }
}

impl Gguf {
    /// Opens a model: a GGUF file, the first of several shards, or a directory that holds one model.
    pub fn open(path: &Path) -> Result<Self> {
        let first = if path.is_dir() { Self::find_in(path)? } else { path.to_path_buf() };
        let mut g = Gguf { shards: vec![], kv: HashMap::new(), tensors: HashMap::new() };
        g.add(&first)?;
        let n = g.int("split.count").unwrap_or(1) as usize;
        if n > 1 {
            let name = first.file_name().unwrap().to_string_lossy().into_owned();
            let tag = format!("-00001-of-{n:05}.gguf");
            let stem = name.strip_suffix(&tag).with_context(|| format!("{name}: give the first of its {n} shards (*{tag})"))?;
            for i in 2..=n {
                g.add(&first.with_file_name(format!("{stem}-{i:05}-of-{n:05}.gguf")))?;
            }
        }
        Ok(g)
    }
    fn find_in(dir: &Path) -> Result<PathBuf> {
        let mut c: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("{}", dir.display()))?
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| {
                let n = p.file_name().unwrap().to_string_lossy();
                n.ends_with(".gguf") && !n.starts_with("mmproj") && (!n.contains("-of-") || n.contains("-00001-of-"))
            })
            .collect();
        c.sort();
        match c.len() {
            1 => Ok(c.remove(0)),
            0 => {
                // downloads often keep each quantization in a folder of its own
                let sub: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.is_dir()).collect();
                let found: Vec<PathBuf> = sub.iter().filter_map(|d| Self::find_in(d).ok()).collect();
                match &found[..] {
                    [one] => Ok(one.clone()),
                    [] => bail!("no model GGUF in {}", dir.display()),
                    _ => bail!("{} holds several models; name one: {found:?}", dir.display()),
                }
            }
            _ => bail!("{} holds several models; name one: {c:?}", dir.display()),
        }
    }
    fn add(&mut self, path: &Path) -> Result<()> {
        let f = File::open(path).with_context(|| format!("{}", path.display()))?;
        let m = unsafe { Mmap::map(&f)? };
        let shard = self.shards.len();
        let mut c = Cur { b: &m, o: 0 };
        ensure!(c.take(4)? == b"GGUF", "{} is not a GGUF file", path.display());
        let v = c.u32()?;
        ensure!(v == 3 || v == 2, "{}: GGUF version {v}", path.display());
        let (nt, nk) = (c.u64()?, c.u64()?);
        for _ in 0..nk {
            let k = c.str()?;
            let t = c.u32()?;
            let v = c.val(t)?;
            self.kv.entry(k).or_insert(v);
        }
        let mut infos = vec![];
        for _ in 0..nt {
            let name = c.str()?;
            let nd = c.u32()? as usize;
            let dims = (0..nd).map(|_| Ok(c.u64()? as usize)).collect::<Result<Vec<_>>>()?;
            let ty = c.u32()?;
            infos.push((name, dims, ty, c.u64()? as usize));
        }
        let al = self.int("general.alignment").unwrap_or(32) as usize;
        let base = c.o.div_ceil(al) * al;
        for (name, dims, ty, off) in infos {
            self.tensors.insert(name, Info { dims, ty, shard, off: base + off });
        }
        self.shards.push((path.to_path_buf(), m));
        Ok(())
    }
    pub fn bool(&self, k: &str) -> Option<bool> {
        match self.kv.get(k) {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        }
    }
    pub fn int(&self, k: &str) -> Result<i64> {
        match self.kv.get(k) {
            Some(Value::Int(i)) => Ok(*i),
            Some(v) => bail!("{k} is {v:?}, not an integer"),
            None => bail!("the GGUF has no {k}"),
        }
    }
    pub fn float(&self, k: &str) -> Result<f64> {
        match self.kv.get(k) {
            Some(Value::Float(f)) => Ok(*f),
            _ => Ok(self.int(k)? as f64),
        }
    }
    pub fn str(&self, k: &str) -> Result<&str> {
        match self.kv.get(k) {
            Some(Value::Str(s)) => Ok(s),
            _ => bail!("the GGUF has no text {k}"),
        }
    }
    pub fn arr(&self, k: &str) -> Result<&[Value]> {
        match self.kv.get(k) {
            Some(Value::Arr(a)) => Ok(a),
            _ => bail!("the GGUF has no array {k}"),
        }
    }
    pub fn ints(&self, k: &str) -> Result<Vec<i64>> {
        self.arr(k)?
            .iter()
            .map(|v| match v {
                Value::Int(i) => Ok(*i),
                Value::Bool(b) => Ok(*b as i64),
                _ => Err(anyhow!("{k} is not an array of integers")),
            })
            .collect()
    }
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>> {
        let i = self.tensors.get(name).with_context(|| format!("the GGUF has no tensor {name}"))?;
        let ty = Ty::from_gguf(i.ty).with_context(|| format!("{name}: GGUF tensor type {} is not supported", i.ty))?;
        let (cols, rows) = (i.dims[0], i.dims[1..].iter().product());
        ensure!(cols % ty.block().0 == 0, "{name}: rows of {cols} values are not whole {ty:?} blocks");
        let n = ty.row_bytes(cols) * rows;
        let data = self.shards[i.shard].1.get(i.off..i.off + n).with_context(|| format!("{name} runs past its file (a partial download?)"))?;
        Ok(Tensor { ty, cols, rows, data })
    }
    /// `tensor`, checked to be `cols` by `rows`.
    pub fn shaped(&self, name: &str, cols: usize, rows: usize) -> Result<Tensor<'_>> {
        let t = self.tensor(name)?;
        ensure!((t.cols, t.rows) == (cols, rows), "{name} is {} x {}, expected {cols} x {rows}", t.cols, t.rows);
        Ok(t)
    }
    /// Where a tensor's bytes are: (file, offset, length).
    pub fn locate(&self, name: &str) -> Result<(&Path, usize, usize)> {
        let t = self.tensor(name)?;
        let i = &self.tensors[name];
        Ok((&self.shards[i.shard].0, i.off, t.data.len()))
    }
}
