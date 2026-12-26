//! A small wrapper over the parts of the HIP runtime the engine uses.
use anyhow::{Result, bail};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::null_mut;

type Ptr = *mut c_void;

unsafe extern "C" {
    fn hipGetDeviceCount(n: *mut c_int) -> c_int;
    fn hipDeviceGetName(name: *mut c_char, len: c_int, dev: c_int) -> c_int;
    fn hipDeviceGetPCIBusId(id: *mut c_char, len: c_int, dev: c_int) -> c_int;
    fn hipSetDevice(dev: c_int) -> c_int;
    fn hipSetDeviceFlags(flags: c_uint) -> c_int;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn hipMalloc(p: *mut Ptr, n: usize) -> c_int;
    fn hipExtMallocWithFlags(p: *mut Ptr, n: usize, flags: c_uint) -> c_int;
    fn hipDeviceCanAccessPeer(can: *mut c_int, dev: c_int, peer: c_int) -> c_int;
    fn hipDeviceEnablePeerAccess(peer: c_int, flags: c_uint) -> c_int;
    fn hipFree(p: Ptr) -> c_int;
    fn hipHostMalloc(p: *mut Ptr, n: usize, flags: c_uint) -> c_int;
    fn hipHostFree(p: Ptr) -> c_int;
    fn hipMemcpyAsync(dst: Ptr, src: *const c_void, n: usize, kind: c_int, st: Ptr) -> c_int;
    fn hipMemsetAsync(dst: Ptr, v: c_int, n: usize, st: Ptr) -> c_int;
    fn hipStreamCreateWithFlags(st: *mut Ptr, flags: c_uint) -> c_int;
    fn hipStreamDestroy(st: Ptr) -> c_int;
    fn hipStreamSynchronize(st: Ptr) -> c_int;
    fn hipStreamWaitEvent(st: Ptr, ev: Ptr, flags: c_uint) -> c_int;
    fn hipEventCreateWithFlags(ev: *mut Ptr, flags: c_uint) -> c_int;
    fn hipEventRecord(ev: Ptr, st: Ptr) -> c_int;
    fn hipEventSynchronize(ev: Ptr) -> c_int;
    fn hipEventDestroy(ev: Ptr) -> c_int;
    fn hipEventElapsedTime(ms: *mut f32, a: Ptr, b: Ptr) -> c_int;
    fn hipModuleLoadData(m: *mut Ptr, image: *const c_void) -> c_int;
    fn hipModuleGetFunction(f: *mut Ptr, m: Ptr, name: *const c_char) -> c_int;
    fn hipModuleLaunchKernel(
        f: Ptr, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
        shared: c_uint, st: Ptr, params: *mut Ptr, extra: *mut Ptr,
    ) -> c_int;
    fn hipGetErrorString(e: c_int) -> *const c_char;
}

fn ck(e: c_int, what: &str) -> Result<()> {
    if e == 0 {
        return Ok(());
    }
    let s = unsafe { CStr::from_ptr(hipGetErrorString(e)) }.to_string_lossy();
    bail!("HIP: {what}: {s} (error {e})")
}

/// The kernels, compiled for the sizes of each model.
static CODE: [&[u8]; 2] = [include_bytes!(concat!(env!("OUT_DIR"), "/engine.co")), include_bytes!(concat!(env!("OUT_DIR"), "/engine_flash.co"))];

pub fn device_count() -> Result<usize> {
    let mut n = 0;
    // "no device" is an error code in HIP, not a count of 0
    let e = unsafe { hipGetDeviceCount(&mut n) };
    Ok(if e == 100 { 0 } else { ck(e, "hipGetDeviceCount").map(|_| n as usize)? })
}

/// Device memory. A plain address with a length: freed when dropped.
pub struct Buf {
    pub ptr: u64,
    pub bytes: usize,
}
unsafe impl Send for Buf {}
impl Buf {
    /// The address `n` f32 values in.
    pub fn f(&self, n: usize) -> u64 {
        debug_assert!(n * 4 <= self.bytes);
        self.ptr + 4 * n as u64
    }
}
impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { hipFree(self.ptr as Ptr) };
    }
}

/// Page-locked host memory holding `T`s.
pub struct Pinned<T> {
    p: *mut T,
    n: usize,
}
unsafe impl<T: Send> Send for Pinned<T> {}
impl<T: Copy> Pinned<T> {
    /// What a kernel writes here, kernels on other cards see while it runs.
    pub fn new(n: usize) -> Result<Self> {
        let p = Self::raw(n)?;
        unsafe { std::ptr::write_bytes(p.p as *mut u8, 0, n * size_of::<T>()) };
        Ok(p)
    }
    /// `new` with whatever the memory holds: for plain numbers that are about to be written.
    pub fn raw(n: usize) -> Result<Self> {
        let mut p = null_mut();
        // 0x40000003: coherent, mapped, for all cards
        ck(unsafe { hipHostMalloc(&mut p, (n * size_of::<T>()).max(64), 0x4000_0003) }, "hipHostMalloc")?;
        Ok(Self { p: p as *mut T, n })
    }
}
impl<T> std::ops::Deref for Pinned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.p, self.n) }
    }
}
impl<T> std::ops::DerefMut for Pinned<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.p, self.n) }
    }
}
impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        unsafe { hipHostFree(self.p as Ptr) };
    }
}

pub struct Event(Ptr);
unsafe impl Send for Event {}
impl Event {
    /// Waits on the host until what was recorded has run (at once when nothing was).
    pub fn wait(&self) -> Result<()> {
        ck(unsafe { hipEventSynchronize(self.0) }, "hipEventSynchronize")
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { hipEventDestroy(self.0) };
    }
}

/// A kernel argument: at most 8 bytes, stored little-endian.
pub trait Arg {
    fn raw(self) -> u64;
}
impl Arg for u64 {
    fn raw(self) -> u64 {
        self
    }
}
impl Arg for &Buf {
    fn raw(self) -> u64 {
        self.ptr
    }
}
impl Arg for i32 {
    fn raw(self) -> u64 {
        self as u32 as u64
    }
}
impl Arg for usize {
    fn raw(self) -> u64 {
        i32::try_from(self).expect("kernel argument out of i32 range") as u64
    }
}

/// One card: its stream and the kernels loaded on it.
pub struct Gpu {
    pub dev: usize,
    pub name: String,
    pub bus: String,
    stream: Ptr,
    /// A second stream, for copies beside the first one's work; see `open_side`.
    side: Ptr,
    module: Ptr,
    funcs: RefCell<HashMap<String, usize>>,
    /// with PULSAR_EVENTS: the launches since the last `sync`, between their events; and events to use again
    timed: RefCell<Vec<(String, Ptr, Ptr)>>,
    spare: RefCell<Vec<Ptr>>,
    /// set with `tag`: added to the kernel's name in PULSAR_EVENTS' times
    label: RefCell<&'static str>,
}
unsafe impl Send for Gpu {}

impl Gpu {
    pub fn open(dev: usize) -> Result<Self> {
        let text = |f: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int, what: &str| -> Result<String> {
            let mut b = [0 as c_char; 128];
            ck(unsafe { f(b.as_mut_ptr(), 127, dev as c_int) }, what)?;
            Ok(unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned())
        };
        let name = text(hipDeviceGetName, "hipDeviceGetName")?;
        let bus = text(hipDeviceGetPCIBusId, "hipDeviceGetPCIBusId")?;
        let (mut stream, mut module) = (null_mut(), null_mut());
        unsafe {
            ck(hipSetDevice(dev as c_int), "hipSetDevice")?;
            let e = hipModuleLoadData(&mut module, CODE[crate::model::geo().flash as usize].as_ptr() as *const c_void);
            ck(e, &format!("loading the gfx900 kernels on device {dev} ({name}); is it a gfx900 card?"))?;
            ck(hipStreamCreateWithFlags(&mut stream, 1), "hipStreamCreate")?; // 1: non-blocking
        }
        Ok(Self { dev, name, bus, stream, side: null_mut(), module, funcs: Default::default(), timed: Default::default(), spare: Default::default(), label: RefCell::new("") })
    }
    /// Makes this card current for the calling thread: before allocations and launches.
    pub fn bind(&self) -> Result<()> {
        ck(unsafe { hipSetDevice(self.dev as c_int) }, "hipSetDevice")
    }
    /// (free, total) bytes.
    pub fn mem(&self) -> Result<(usize, usize)> {
        self.bind()?;
        let (mut f, mut t) = (0, 0);
        ck(unsafe { hipMemGetInfo(&mut f, &mut t) }, "hipMemGetInfo")?;
        Ok((f, t))
    }
    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        self.bind()?;
        let mut p = null_mut();
        let e = unsafe { hipMalloc(&mut p, bytes.max(64)) };
        ck(e, &format!("allocating {:.1} MiB on device {}", bytes as f64 / 1048576.0, self.dev))?;
        Ok(Buf { ptr: p as u64, bytes })
    }
    /// Memory that no cache of this card holds, for flags and values other cards write into it (`peers`).
    pub fn alloc_uncached(&self, bytes: usize) -> Result<Buf> {
        self.bind()?;
        let mut p = null_mut();
        let e = unsafe { hipExtMallocWithFlags(&mut p, bytes.max(64), 3) }; // 3: hipDeviceMallocUncached
        ck(e, &format!("allocating {:.1} MiB of uncached memory on device {}", bytes as f64 / 1048576.0, self.dev))?;
        Ok(Buf { ptr: p as u64, bytes })
    }
    /// Lets this card's kernels reach the memory of every card in `all`; false if one cannot.
    pub fn peers(&self, all: &[&Gpu]) -> Result<bool> {
        self.bind()?;
        for o in all.iter().filter(|o| o.dev != self.dev) {
            let mut can = 0;
            ck(unsafe { hipDeviceCanAccessPeer(&mut can, self.dev as c_int, o.dev as c_int) }, "hipDeviceCanAccessPeer")?;
            if can == 0 {
                return Ok(false);
            }
            let e = unsafe { hipDeviceEnablePeerAccess(o.dev as c_int, 0) };
            if e != 0 && e != 704 {
                // 704: hipErrorPeerAccessAlreadyEnabled
                ck(e, "hipDeviceEnablePeerAccess")?;
            }
        }
        Ok(true)
    }
    pub fn zeros(&self, bytes: usize) -> Result<Buf> {
        let b = self.alloc(bytes)?;
        self.zero(&b)?;
        Ok(b)
    }
    pub fn zero(&self, b: &Buf) -> Result<()> {
        ck(unsafe { hipMemsetAsync(b.ptr as Ptr, 0, b.bytes, self.stream) }, "hipMemset")
    }
    pub fn upload<T: Copy>(&self, v: &[T]) -> Result<Buf> {
        let b = self.alloc(size_of_val(v))?;
        self.put(b.ptr, v)?;
        self.sync()?;
        Ok(b)
    }
    /// Ends the loading: goes on with a new stream, as HIP never reuses the signals of one that has loaded weights. `sleep`:
    /// from here on waits sleep instead of spinning.
    ///
    /// The kernel driver has 4096 events a process that can wake a sleeping thread. HIP never gives back those it takes for
    /// its own copies to and from a card while waits sleep, nor those of a stream made before they did, and once
    /// none is left its threads spin. So the order here matters, and the engine's passes copy with `send`, `recv` and `copy`.
    pub fn loaded(&mut self, sleep: bool) -> Result<()> {
        self.sync()?;
        self.bind()?;
        let mut s = null_mut();
        if sleep {
            ck(unsafe { hipSetDeviceFlags(4) }, "hipSetDeviceFlags")?; // 4: blocking waits
        }
        ck(unsafe { hipStreamCreateWithFlags(&mut s, 1) }, "hipStreamCreate")?;
        ck(unsafe { hipStreamDestroy(std::mem::replace(&mut self.stream, s)) }, "hipStreamDestroy")
    }
    /// Gives the card its second stream. After `loaded`.
    pub fn open_side(&mut self) -> Result<()> {
        self.bind()?;
        ck(unsafe { hipStreamCreateWithFlags(&mut self.side, 1) }, "hipStreamCreate")
    }
    /// The second stream's later work waits for the first one's work so far. `e` is free again once both have passed.
    pub fn side_after(&self, e: &Event) -> Result<()> {
        self.record(e)?;
        ck(unsafe { hipStreamWaitEvent(self.side, e.0, 0) }, "hipStreamWaitEvent")
    }
    /// Records the second stream's work so far, for `after`.
    pub fn record_side(&self, e: &Event) -> Result<()> {
        ck(unsafe { hipEventRecord(e.0, self.side) }, "hipEventRecord")
    }
    /// `put` from `Pinned` memory, by a kernel: for what every pass does, see `loaded`.
    pub fn send<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.copy(dst, src.as_ptr() as u64, size_of_val(src))
    }
    /// `get` to `Pinned` memory, by a kernel.
    pub fn recv<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        self.copy(dst.as_mut_ptr() as u64, src, size_of_val(dst))
    }
    /// Host to device after the stream's work so far. `src` must stay untouched until the copy has run.
    pub fn put<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        ck(unsafe { hipMemcpyAsync(dst as Ptr, src.as_ptr() as *const c_void, size_of_val(src), 1, self.stream) }, "hipMemcpyAsync (put)")
    }
    /// Device to host after the stream's work so far; valid after `sync`.
    pub fn get<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        ck(unsafe { hipMemcpyAsync(dst.as_mut_ptr() as Ptr, src as *const c_void, size_of_val(dst), 2, self.stream) }, "hipMemcpyAsync (get)")
    }
    /// Whole words within this card, or between it and `Pinned` memory, on its stream, by a kernel.
    pub fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        let n = bytes / 4;
        if n == 0 {
            return Ok(());
        }
        self.launch_raw("copy_words", (n.div_ceil(256), 1), 256, &mut [src, dst, n.raw()])
    }
    /// An event for this card's stream to record: HIP ties an event to the card that is current when it is made.
    pub fn event(&self) -> Result<Event> {
        self.bind()?;
        let mut e = null_mut();
        ck(unsafe { hipEventCreateWithFlags(&mut e, 2) }, "hipEventCreate")?; // 2: no timing
        Ok(Event(e))
    }
    pub fn record(&self, e: &Event) -> Result<()> {
        ck(unsafe { hipEventRecord(e.0, self.stream) }, "hipEventRecord")
    }
    /// The stream's later work waits for what `e` last recorded, on this card or another.
    pub fn after(&self, e: &Event) -> Result<()> {
        ck(unsafe { hipStreamWaitEvent(self.stream, e.0, 0) }, "hipStreamWaitEvent")
    }
    pub fn sync(&self) -> Result<()> {
        ck(unsafe { hipStreamSynchronize(self.stream) }, "hipStreamSynchronize")?;
        if let Some(t) = &*EVENTS {
            let mut t = t.lock().unwrap();
            let mut spare = self.spare.borrow_mut();
            for (name, a, b) in self.timed.borrow_mut().drain(..) {
                let mut ms = 0f32;
                ck(unsafe { hipEventElapsedTime(&mut ms, a, b) }, "hipEventElapsedTime")?;
                let x = t.entry(format!("{name}\t{}", self.dev)).or_default();
                *x = (x.0 + ms as f64 * 1e-3, x.1 + 1);
                spare.extend([a, b]);
            }
        }
        Ok(())
    }
    /// Names what the following launches are for, in PULSAR_EVENTS' times; "" for nothing.
    pub fn tag(&self, t: &'static str) {
        *self.label.borrow_mut() = t;
    }
    /// A timing event for PULSAR_EVENTS.
    fn timer(&self) -> Result<Ptr> {
        if let Some(e) = self.spare.borrow_mut().pop() {
            return Ok(e);
        }
        let mut e = null_mut();
        ck(unsafe { hipEventCreateWithFlags(&mut e, 0) }, "hipEventCreate")?;
        Ok(e)
    }
    fn func(&self, name: &str) -> Result<Ptr> {
        if let Some(f) = self.funcs.borrow().get(name) {
            return Ok(*f as Ptr);
        }
        let mut f = null_mut();
        let c = CString::new(name)?;
        ck(unsafe { hipModuleGetFunction(&mut f, self.module, c.as_ptr()) }, &format!("no kernel {name}"))?;
        self.funcs.borrow_mut().insert(name.to_string(), f as usize);
        Ok(f)
    }
    /// Launches `name` over `grid` blocks of `block` threads. Use the `launch!` macro.
    pub fn launch_raw(&self, name: &str, grid: (usize, usize), block: usize, args: &mut [u64]) -> Result<()> {
        self.launch_on(self.stream, name, grid, block, args)
    }
    /// The same on the second stream.
    pub fn launch_side(&self, name: &str, grid: (usize, usize), block: usize, args: &mut [u64]) -> Result<()> {
        self.launch_on(self.side, name, grid, block, args)
    }
    fn launch_on(&self, stream: Ptr, name: &str, grid: (usize, usize), block: usize, args: &mut [u64]) -> Result<()> {
        let f = self.func(name)?;
        let mut ptrs = [null_mut::<c_void>(); 16];
        for (p, a) in ptrs.iter_mut().zip(args.iter_mut()) {
            *p = a as *mut u64 as Ptr;
        }
        let t0 = PROFILE.as_ref().map(|_| Instant::now());
        let ev = if EVENTS.is_some() && stream == self.stream {
            let (a, b) = (self.timer()?, self.timer()?);
            ck(unsafe { hipEventRecord(a, stream) }, "hipEventRecord")?;
            Some((a, b))
        } else {
            None
        };
        let e = unsafe {
            hipModuleLaunchKernel(
                f, grid.0 as c_uint, grid.1 as c_uint, 1, block as c_uint, 1, 1, 0, stream,
                ptrs.as_mut_ptr(), null_mut(),
            )
        };
        if e != 0 {
            ck(e, &format!("launching {name}"))?;
        }
        if let Some((a, b)) = ev {
            ck(unsafe { hipEventRecord(b, stream) }, "hipEventRecord")?;
            self.timed.borrow_mut().push((format!("{name}{}", self.label.borrow()), a, b));
        }
        if let (Some(p), Some(t0)) = (&*PROFILE, t0) {
            ck(unsafe { hipStreamSynchronize(stream) }, "hipStreamSynchronize")?;
            let mut p = p.lock().unwrap();
            let x = p.entry(name.to_string()).or_default();
            *x = (x.0 + t0.elapsed().as_secs_f64(), x.1 + 1);
        }
        Ok(())
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            if !self.side.is_null() {
                hipStreamSynchronize(self.side);
                hipStreamDestroy(self.side);
            }
            hipStreamSynchronize(self.stream);
            hipStreamDestroy(self.stream);
            for e in self.spare.get_mut().drain(..).chain(self.timed.get_mut().drain(..).flat_map(|(_, a, b)| [a, b])) {
                hipEventDestroy(e);
            }
        }
    }
}

/// With PULSAR_EVENTS set every launch on a card's main stream is timed between two events, by kernel name and card, read
/// at each `sync`: nothing waits, so kernels that wait for other cards inside (kernels/rows.h) can be timed; the events cost
/// some time of their own.
static EVENTS: LazyLock<Option<Mutex<Times>>> = LazyLock::new(|| std::env::var_os("PULSAR_EVENTS").map(|_| Mutex::default()));
/// With PULSAR_PROFILE set every launch is waited for and its time kept by kernel name. Slows everything down.
static PROFILE: LazyLock<Option<Mutex<Times>>> = LazyLock::new(|| std::env::var_os("PULSAR_PROFILE").map(|_| Mutex::default()));
type Times = HashMap<String, (f64, usize)>;

/// Prints and clears the profile so far, less what launching and waiting cost by themselves (the "nothing" kernel); `per` divides the times (say, the number of tokens).
pub fn report(gpu: &Gpu, what: &str, per: usize) {
    if let Some(t) = &*EVENTS {
        // by kernel: all cards' time, then each card's
        let mut by: HashMap<String, (f64, usize, [f64; 8])> = HashMap::new();
        let mut cards = [0f64; 8];
        for (k, (s, n)) in std::mem::take(&mut *t.lock().unwrap()) {
            let (name, dev) = k.split_once('\t').unwrap();
            let dev: usize = dev.parse().unwrap_or(0).min(7);
            let x = by.entry(name.to_string()).or_default();
            x.0 += s;
            x.1 += n;
            x.2[dev] += s;
            cards[dev] += s;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        let us = |s: f64| s / per as f64 * 1e6;
        let all: f64 = cards.iter().sum();
        let on: Vec<String> = cards.iter().enumerate().filter(|c| *c.1 > 0.0).map(|(d, s)| format!("card {d} {:.0}", us(*s))).collect();
        println!("{what}: {:.1} us in kernels, timed with events ({})", us(all), on.join(", "));
        for (k, (s, n, per_card)) in v {
            let c: Vec<String> = per_card.iter().enumerate().filter(|c| *c.1 > 0.0).map(|(d, s)| format!("{d}:{:.0}", us(*s))).collect();
            println!("    {k:<18} {:>9.1} us {:>5.1} %  {:>7} launches of {:>7.1} us   {}", us(s), s / all * 100.0, n, s / n as f64 * 1e6, c.join(" "));
        }
        return;
    }
    let Some(p) = &*PROFILE else { return };
    for _ in 0..200 {
        let _ = gpu.bind().and_then(|_| gpu.launch_raw("nothing", (1, 1), 64, &mut []));
    }
    let idle = p.lock().unwrap().remove("nothing").map_or(0.0, |x| x.0 / x.1 as f64);
    p.lock().unwrap().values_mut().for_each(|x| x.0 = (x.0 - idle * x.1 as f64).max(0.0));
    let mut v: Vec<_> = std::mem::take(&mut *p.lock().unwrap()).into_iter().collect();
    v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let all: f64 = v.iter().map(|x| x.1.0).sum();
    println!("{what}: {:.1} us in kernels ({:.1} us a launch taken off)", all / per as f64 * 1e6, idle * 1e6);
    for (k, (s, n)) in v {
        println!("    {k:<18} {:>9.1} us {:>5.1} %  {:>7} launches of {:>7.1} us", s / per as f64 * 1e6, s / all * 100.0, n, s / n as f64 * 1e6);
    }
}

/// `launch!(gpu, "kernel", (blocks_x, blocks_y), threads_per_block; arg, arg, ...)`
#[macro_export]
macro_rules! launch {
    ($g:expr, $name:expr, $grid:expr, $block:expr; $($a:expr),* $(,)?) => {
        $g.launch_raw($name, $grid, $block, &mut [$($crate::hip::Arg::raw($a)),*])
    };
}
