//! Picks the next token from the logits.
#[derive(Clone, Debug)]
pub struct Params {
    /// 0: always the likeliest token
    pub temperature: f32,
    /// 0: no limit
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: Option<u64>,
}

pub struct Sampler {
    pub p: Params,
    state: u64,
    cand: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(p: Params) -> Self {
        let state = p.seed.unwrap_or_else(|| std::time::UNIX_EPOCH.elapsed().map_or(1, |d| d.as_nanos() as u64));
        Self { p, state, cand: vec![] }
    }
    pub fn greedy(&self) -> bool {
        self.p.temperature <= 0.0 || self.p.top_k == 1
    }
    /// splitmix64, to [0, 1)
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    /// top-k, then temperature, min-p and top-p on what is left.
    pub fn pick(&mut self, logits: &[f32]) -> i32 {
        let k = if self.p.top_k == 0 { logits.len() } else { self.p.top_k.min(logits.len()) };
        self.cand.clear();
        let by_logit = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if k <= 256 {
            // one pass, keeping candidates above a rising floor
            let mut floor = f32::NEG_INFINITY;
            for (i, v) in logits.iter().enumerate() {
                if *v > floor {
                    self.cand.push((*v, i as u32));
                    if self.cand.len() >= 4 * k {
                        self.cand.select_nth_unstable_by(k - 1, by_logit);
                        self.cand.truncate(k);
                        floor = self.cand[k - 1].0;
                    }
                }
            }
        } else {
            self.cand.extend(logits.iter().enumerate().map(|(i, v)| (*v, i as u32)));
        }
        self.cand.sort_unstable_by(by_logit);
        self.cand.truncate(k);
        if self.greedy() {
            return self.cand[0].1 as i32;
        }
        let top = self.cand[0].0;
        let t = self.p.temperature;
        self.cand.iter_mut().for_each(|c| c.0 = ((c.0 - top) / t).exp());
        let min_p = self.p.min_p;
        self.cand.retain(|c| c.0 >= min_p);
        let all: f64 = self.cand.iter().map(|c| c.0 as f64).sum();
        let (mut sum, mut n) = (0.0, 0);
        while n < self.cand.len() && (n == 0 || sum < self.p.top_p as f64 * all) {
            sum += self.cand[n].0 as f64;
            n += 1;
        }
        let mut u = self.uniform() * sum;
        for c in &self.cand[..n] {
            u -= c.0 as f64;
            if u < 0.0 {
                return c.1 as i32;
            }
        }
        self.cand[n - 1].1 as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn params(temperature: f32, top_k: usize, top_p: f32) -> Params {
        Params { temperature, top_k, top_p, min_p: 0.0, seed: Some(7) }
    }
    #[test]
    fn limits_hold() {
        let logits: Vec<f32> = (0..5000).map(|i| ((i * 2741) % 5000) as f32 / 500.0).collect();
        let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32;
        assert_eq!(Sampler::new(params(0.0, 20, 1.0)).pick(&logits), best);
        assert_eq!(Sampler::new(params(1.0, 20, 0.0)).pick(&logits), best);
        let mut s = Sampler::new(params(5.0, 3, 1.0));
        let seen: std::collections::HashSet<i32> = (0..300).map(|_| s.pick(&logits)).collect();
        assert_eq!(seen.len(), 3);
        assert!(seen.iter().all(|i| logits[*i as usize] >= 9.99));
    }
    #[test]
    fn frequencies_follow_the_softmax() {
        let mut s = Sampler::new(params(1.0, 0, 1.0));
        let n = (0..20000).filter(|_| s.pick(&[1.0, 0.0]) == 0).count() as f64 / 20000.0;
        assert!((n - 0.7311).abs() < 0.015, "{n}");
    }
}
