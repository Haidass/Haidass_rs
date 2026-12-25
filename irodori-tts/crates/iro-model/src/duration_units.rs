//! Tag-aware token layout for the Duration Predictor.
//! Exact port of `irodori_tts/duration_units.py`.

pub const BRACKET_OPEN: i8 = 1;
pub const BRACKET_CLOSE_FIRST: i8 = 2;
pub const BRACKET_INSIDE_AFTER: i8 = 4;
pub const BRACKET_SELF_CLOSED: i8 = 8;

#[derive(Debug, Clone)]
pub struct DurationTokenLayout {
    /// Whether token `i` adds 0 individual frames (scope tag or bracket member).
    pub silent: Vec<bool>,
    /// Bracket unit index in `0..num_units` for members of closed `[...]` spans, or `-1`.
    pub unit: Vec<i32>,
    /// Number of closed bracket units.
    pub num_units: usize,
    /// `scope_source[i]` holds the token indices of enclosing opening scope tags for token `i`
    /// (one entry per scope pair, `-1` if outside that scope).
    pub scope_source: Vec<Vec<i32>>,
}

pub fn build_duration_token_layout(
    ids: &[u32],
    bracket_codes: &[i8],
    scope_pairs: &[(u32, u32)],
) -> DurationTokenLayout {
    let n = ids.len();
    let mut silent = vec![false; n];
    let mut member = vec![false; n];
    let mut start = vec![false; n];

    if !bracket_codes.is_empty() && n > 0 {
        let max_id = bracket_codes.len() - 1;
        let codes: Vec<i8> = ids
            .iter()
            .map(|&id| bracket_codes[(id as usize).min(max_id)])
            .collect();
        let has_bracket: Vec<bool> = codes.iter().map(|&c| c != 0).collect();
        let opens: Vec<bool> = codes.iter().map(|&c| (c & BRACKET_OPEN) != 0).collect();
        let close_first: Vec<bool> = codes
            .iter()
            .map(|&c| (c & BRACKET_CLOSE_FIRST) != 0)
            .collect();
        let inside_after: Vec<bool> = codes
            .iter()
            .map(|&c| (c & BRACKET_INSIDE_AFTER) != 0)
            .collect();
        let self_closed: Vec<bool> = codes
            .iter()
            .map(|&c| (c & BRACKET_SELF_CLOSED) != 0)
            .collect();

        // last_bracket[i] = max { j <= i | has_bracket[j] }, or -1
        let mut last_bracket = vec![-1i32; n];
        let mut cur = -1i32;
        for i in 0..n {
            if has_bracket[i] {
                cur = i as i32;
            }
            last_bracket[i] = cur;
        }
        let state_after: Vec<bool> = (0..n)
            .map(|i| last_bracket[i] >= 0 && inside_after[last_bracket[i] as usize])
            .collect();
        let mut inside_before = vec![false; n];
        for i in 1..n {
            inside_before[i] = state_after[i - 1];
        }

        // first_at_or_after[i] = min { j >= i | has_bracket[j] }, or n
        let mut first_at_or_after = vec![n; n];
        let mut nxt = n;
        for i in (0..n).rev() {
            if has_bracket[i] {
                nxt = i;
            }
            first_at_or_after[i] = nxt;
        }
        let mut closed_at_open = vec![false; n];
        for i in 0..n {
            let next_b = if i + 1 < n { first_at_or_after[i + 1] } else { n };
            let next_closes = next_b < n && close_first[next_b];
            closed_at_open[i] = opens[i] && if inside_after[i] { next_closes } else { self_closed[i] };
        }

        let mut last_open = -1i32;
        for i in 0..n {
            if opens[i] {
                last_open = i as i32;
            }
            let unit_closed = last_open >= 0 && closed_at_open[last_open as usize];
            member[i] = (inside_before[i] || opens[i]) && unit_closed;
            start[i] = member[i] && opens[i];
            if member[i] {
                silent[i] = true;
            }
        }
    }

    let mut unit = vec![-1i32; n];
    let mut cur_unit = -1i32;
    let mut num_units = 0usize;
    for i in 0..n {
        if start[i] {
            cur_unit += 1;
            num_units = (cur_unit + 1) as usize;
        }
        if member[i] {
            unit[i] = cur_unit;
        }
    }

    let num_pairs = scope_pairs.len();
    let mut scope_source = vec![vec![-1i32; num_pairs]; n];
    for (k, &(open_id, close_id)) in scope_pairs.iter().enumerate() {
        let mut raw = vec![0i32; n];
        let mut min_raw = vec![0i32; n];
        let mut depth = vec![0i32; n];
        let mut acc = 0i32;
        let mut run_min = 0i32;
        let mut max_depth = 0i32;
        for i in 0..n {
            let is_open = ids[i] == open_id;
            let is_close = ids[i] == close_id;
            if is_open || is_close {
                silent[i] = true;
            }
            acc += (is_open as i32) - (is_close as i32);
            raw[i] = acc;
            if acc < run_min {
                run_min = acc;
            }
            min_raw[i] = run_min;
            let d = acc - run_min.min(0);
            depth[i] = d;
            if d > max_depth {
                max_depth = d;
            }
        }
        for level in 1..=max_depth {
            let mut last = -1i32;
            for i in 0..n {
                let is_open = ids[i] == open_id;
                let is_close = ids[i] == close_id;
                if is_open && depth[i] == level {
                    last = i as i32;
                }
                if depth[i] == level && !is_open && !is_close && last >= 0 {
                    scope_source[i][k] = last;
                }
            }
        }
    }

    DurationTokenLayout {
        silent,
        unit,
        num_units,
        scope_source,
    }
}
