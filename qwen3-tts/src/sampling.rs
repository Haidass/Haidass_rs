/// Deterministic PRNG + HuggingFace-compatible top-k / top-p / repetition penalty sampler.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        s ^= s >> 31;
        if s == 0 {
            s = 0xDEAD_BEEF_CAFE_BABE;
        }
        Self { state: s }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }
}

/// Mask logits in [lo, hi) to -inf, leaving `keep` untouched.
pub fn apply_suppress(logits: &mut [f32], lo: usize, hi: usize, keep: usize) {
    let end = hi.min(logits.len());
    for i in lo..end {
        if i != keep {
            logits[i] = f32::NEG_INFINITY;
        }
    }
}

/// Apply HuggingFace repetition penalty over unique tokens in `history`.
pub fn apply_repetition_penalty(logits: &mut [f32], history: &[i32], penalty: f32) {
    if (penalty - 1.0).abs() < 1e-6 || history.is_empty() {
        return;
    }
    let mut seen = vec![false; logits.len()];
    for &tok in history {
        if tok < 0 {
            continue;
        }
        let idx = tok as usize;
        if idx >= logits.len() || seen[idx] {
            continue;
        }
        seen[idx] = true;
        let s = logits[idx];
        logits[idx] = if s < 0.0 { s * penalty } else { s / penalty };
    }
}

/// Sample next token from `logits` (mutates `logits` in-place).
pub fn sample_top_k_p(
    logits: &mut [f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rep_pen: f32,
    history: &[i32],
    rng: &mut Rng,
) -> usize {
    let v = logits.len();
    if temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if val > best_v {
                best_v = val;
                best_i = i;
            }
        }
        return best_i;
    }

    apply_repetition_penalty(logits, history, rep_pen);

    let inv_temp = 1.0 / temperature;
    for x in logits.iter_mut() {
        *x *= inv_temp;
    }

    if top_k > 0 && top_k < v {
        let mut vals: Vec<f32> = logits.to_vec();
        vals.select_nth_unstable_by(top_k - 1, |a, b| {
            b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
        });
        let thresh = vals[top_k - 1];
        for x in logits.iter_mut() {
            if *x < thresh {
                *x = f32::NEG_INFINITY;
            }
        }
    }

    if top_p > 0.0 && top_p < 1.0 {
        let max_l = logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for &x in logits.iter() {
            if x.is_finite() {
                sum_exp += (x - max_l).exp();
            }
        }
        if sum_exp > 0.0 {
            let inv_sum = 1.0 / sum_exp;
            let cutoff = max_l - 16.0;
            let mut pairs: Vec<(usize, f32)> = Vec::new();
            for (i, x) in logits.iter_mut().enumerate() {
                if *x >= cutoff {
                    pairs.push((i, (*x - max_l).exp() * inv_sum));
                } else {
                    *x = f32::NEG_INFINITY;
                }
            }
            pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut cum = 0.0f32;
            for (rank, &(id, p)) in pairs.iter().enumerate() {
                if rank > 0 && cum >= top_p {
                    logits[id] = f32::NEG_INFINITY;
                }
                cum += p;
            }
        }
    }

    let max_val = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in logits.iter_mut() {
        if x.is_finite() {
            let e = (*x - max_val).exp();
            *x = e;
            sum += e;
        } else {
            *x = 0.0;
        }
    }

    if sum <= 0.0 {
        return 0;
    }

    let r = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    for (i, &p) in logits.iter().enumerate() {
        acc += p;
        if acc >= r {
            return i;
        }
    }
    v - 1
}
