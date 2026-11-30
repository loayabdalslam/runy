//! Multi-token speculative drafting (Prompt Lookup + N-gram Suffix Automaton)
//! and exact batch verification.

use std::collections::HashMap;

/// Fast zero-weight speculative drafter running in microseconds (suitable for E-core background prep).
pub struct SuffixDrafter {
    /// Maps a 3-gram or 2-gram hash to the most recent continuation index in `history`.
    trigram_index: HashMap<u64, usize>,
    bigram_index: HashMap<u64, usize>,
    pub history: Vec<u32>,
}

impl SuffixDrafter {
    pub fn new() -> Self {
        Self {
            trigram_index: HashMap::with_capacity(4096),
            bigram_index: HashMap::with_capacity(4096),
            history: Vec::with_capacity(4096),
        }
    }

    pub fn observe(&mut self, token: u32) {
        let len = self.history.len();
        if len >= 2 {
            let key2 = ((self.history[len - 2] as u64) << 32) | (self.history[len - 1] as u64);
            self.bigram_index.insert(key2, len);
        }
        if len >= 3 {
            let key3 = (self.history[len - 3] as u64).wrapping_mul(0x9E3779B97F4A7C15)
                ^ ((self.history[len - 2] as u64) << 21)
                ^ (self.history[len - 1] as u64);
            self.trigram_index.insert(key3, len);
        }
        self.history.push(token);
    }

    /// Proposes up to `k` candidate continuation tokens only when a real 2-gram or 3-gram match exists.
    pub fn propose(&self, k: usize, _fallback_token: u32) -> Vec<u32> {
        let len = self.history.len();
        let mut out = Vec::with_capacity(k);

        let match_pos = if len >= 3 {
            let key3 = (self.history[len - 3] as u64).wrapping_mul(0x9E3779B97F4A7C15)
                ^ ((self.history[len - 2] as u64) << 21)
                ^ (self.history[len - 1] as u64);
            self.trigram_index.get(&key3).copied()
        } else {
            None
        };

        if let Some(pos) = match_pos {
            for i in 0..k {
                if pos + i < self.history.len() {
                    out.push(self.history[pos + i]);
                } else {
                    break;
                }
            }
        }

        out
    }
}

/// Verifies a speculative batch `[cur_token, draft_0, ..., draft_{k-1}]` against target argmax predictions
/// `target_next[0..k+1]`.
///
/// Returns `(accepted_tokens, next_kv_pos_delta)`.
pub fn verify_greedy_batch(
    draft_candidates: &[u32], // length `k` (predicted after `cur_token`)
    target_next: &[u32],      // length `k + 1` (predictions for `cur_token` and `draft_0..draft_{k-1}`)
) -> Vec<u32> {
    let mut accepted = Vec::with_capacity(draft_candidates.len() + 1);
    let first = target_next[0];
    accepted.push(first);

    for (i, &cand) in draft_candidates.iter().enumerate() {
        if *accepted.last().unwrap() == cand {
            // Draft token `cand` matched target prediction; include target's next prediction.
            accepted.push(target_next[i + 1]);
        } else {
            break;
        }
    }
    accepted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_suffix_drafter_and_verify() {
        let mut drafter = SuffixDrafter::new();
        for &t in &[10, 20, 30, 40, 50, 60, 10, 20, 30] {
            drafter.observe(t);
        }
        let draft = drafter.propose(3, 1);
        assert_eq!(draft, vec![40, 50, 60]);

        // Suppose target agrees on 40, 50, and then predicts 99 instead of 60.
        let accepted = verify_greedy_batch(&draft, &[40, 50, 99, 77]);
        assert_eq!(accepted, vec![40, 50, 99]);
    }
}
