//! Single-request, seven-token Tree-DFlash2 policy from Seppia v0.8.2
//! (models/common/spec/policy.cpp and models/qwen4/spec.cpp). See NOTICE.md.
//! Compare the two ancestor-closed prefixes before packing the next DFS tree.
use serde_json::{Value, json};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Estimate {
    pub exp_tokens_5: f32,
    pub exp_tokens_8: f32,
}

const SIZES: [i32; 2] = [5, 8];
const META_ALPHA: f32 = 0.35;
const HYSTERESIS: f64 = 1.05;
const PROBE_DELTA: f64 = 0.15;
const STALE_ROUNDS: u64 = 64;

pub struct TreeBudget {
    ema: Option<Estimate>,
    prior: [f64; 2],
    cost: [f64; 2],
    last_seen: [u64; 2],
    samples: [u64; 2],
    rounds: u64,
    scale_ms: f64,
}

impl TreeBudget {
    pub fn new(offloaded: bool) -> Self {
        let (expert_slope, row_slope) = if offloaded {
            (0.12, 0.020)
        } else {
            (0.035, 0.008)
        };
        let miss = 248_f64 / 256.;
        let prior = SIZES.map(|n| {
            let unique = (1. - miss.powi(n)) / (1. - miss);
            1. + expert_slope * (unique - 1.) + row_slope * f64::from(n - 1)
        });
        Self {
            ema: None,
            prior,
            cost: prior,
            last_seen: [0; 2],
            samples: [0; 2],
            rounds: 0,
            scale_ms: 0.,
        }
    }

    pub fn begin(&mut self) {
        self.ema = None;
    }

    fn recent(&self, i: usize) -> bool {
        self.samples[i] > 0 && self.rounds - self.last_seen[i] <= STALE_ROUNDS
    }

    fn price(&self, i: usize) -> f64 {
        if self.recent(i) {
            self.cost[i]
        } else if self.samples[1 - i] > 0 {
            self.cost[1 - i] * self.prior[i] / self.prior[1 - i]
        } else {
            self.prior[i]
        }
    }

    fn measure(&mut self, i: usize, ms: f64) {
        self.rounds += 1;
        if self.scale_ms == 0. {
            self.scale_ms = ms / self.prior[i];
        }
        if !self.recent(i) {
            self.cost[i] = self.price(i);
            self.samples[i] = 1;
        }
        let base = self.cost[i].max(1e-6);
        self.scale_ms = (self.scale_ms + 0.25 * (ms / base - self.scale_ms)).max(1e-6);
        let weight = 0.25_f64.max(1. / (self.samples[i] + 1) as f64);
        self.cost[i] = (1. - weight) * base + weight * ms / self.scale_ms;
        self.samples[i] += 1;
        self.last_seen[i] = self.rounds;
    }

    pub fn next_rows(&mut self, meta: Estimate, rows: i32, ms: f64, sampled: bool) -> i32 {
        if !(1.0..=5.0).contains(&meta.exp_tokens_5)
            || !(meta.exp_tokens_5..=8.0).contains(&meta.exp_tokens_8)
            || !SIZES.contains(&rows)
        {
            self.begin();
            return 8;
        }
        // First round includes one-off graph and prompt work.
        if self.ema.is_some() && ms.is_finite() && ms > 0. {
            self.measure(usize::from(rows == 8), ms);
        }
        let e = self.ema.get_or_insert(meta);
        e.exp_tokens_5 += META_ALPHA * (meta.exp_tokens_5 - e.exp_tokens_5);
        e.exp_tokens_8 += META_ALPHA * (meta.exp_tokens_8 - e.exp_tokens_8);
        let e5 = f64::from(e.exp_tokens_5);
        let e8 = f64::from(e.exp_tokens_8);
        // Keep wall-clock noise out of greedy decisions.
        let [c5, c8] = if sampled {
            let probe = usize::from(e8 - e5 >= PROBE_DELTA);
            if !self.recent(probe) {
                return SIZES[probe];
            }
            [self.price(0), self.price(1)]
        } else {
            self.prior
        };
        if e5 * c8 > e8 * c5 * HYSTERESIS { 5 } else { 8 }
    }

    pub fn stats(&self) -> Value {
        json!({
            "rows": SIZES,
            "expected_tokens": self.ema.map(|e| [e.exp_tokens_5, e.exp_tokens_8]),
            "prior": self.prior,
            "class_ms": (self.scale_ms > 0.).then(|| [self.price(0) * self.scale_ms, self.price(1) * self.scale_ms]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const FLAT: Estimate = Estimate {
        exp_tokens_5: 2.,
        exp_tokens_8: 2.01,
    };
    const DEEP: Estimate = Estimate {
        exp_tokens_5: 4.,
        exp_tokens_8: 6.,
    };

    #[test]
    fn greedy_uses_shape_and_ignores_timing() {
        let mut t = TreeBudget::new(false);
        assert_eq!(t.next_rows(FLAT, 8, 10., false), 5);
        assert_eq!(t.next_rows(FLAT, 5, 200., false), 5);
        assert_eq!(t.next_rows(DEEP, 5, 0.01, false), 8);
        let edge = Estimate {
            exp_tokens_5: 3.,
            exp_tokens_8: 3.25,
        };
        t.begin();
        assert_eq!(t.next_rows(edge, 8, 10., false), 8);
        assert_eq!(TreeBudget::new(true).next_rows(edge, 8, 10., false), 5);
    }

    #[test]
    fn samples_probe_both_sizes_and_expire() {
        let mut t = TreeBudget::new(false);
        assert_eq!(t.next_rows(FLAT, 8, 1000., true), 5);
        assert_eq!(t.next_rows(DEEP, 5, 4., true), 8);
        t.next_rows(DEEP, 8, 6., true);
        assert!(t.recent(0) && t.recent(1));
        for _ in 0..=STALE_ROUNDS {
            t.next_rows(DEEP, 8, 6., true);
        }
        assert!(!t.recent(0));
        t.begin();
        assert_eq!(t.next_rows(FLAT, 8, 6., true), 5);
        assert_eq!(t.next_rows(Estimate::default(), 5, 2., true), 8);
        assert!(t.stats()["expected_tokens"].is_null());
    }
}
