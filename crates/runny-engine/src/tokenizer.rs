//! HuggingFace ByteLevel BPE Tokenizer in pure Rust.

use std::collections::HashMap;

pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33..=126 {
        is_direct[b] = true;
    }
    for b in 161..=172 {
        is_direct[b] = true;
    }
    for b in 174..=255 {
        is_direct[b] = true;
    }

    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    let mut n = 0u32;
    for b in 0..256u32 {
        let ch = if is_direct[b as usize] {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

impl BpeTokenizer {
    pub fn new(vocab: Vec<String>, merges: Vec<String>) -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_unicode();
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in vocab.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || (tok.starts_with('<') && tok.ends_with('>') && tok.len() >= 3)
            {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Match longest special tokens first.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        Self {
            vocab,
            token_to_id,
            merge_ranks,
            special_tokens,
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn has_chatml(&self) -> bool {
        self.token_to_id.contains_key("<|im_start|>")
            && self.token_to_id.contains_key("<|im_end|>")
    }

    pub fn format_chat_prompt(&self, user_prompt: &str) -> String {
        if self.has_chatml() {
            format!(
                "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        } else {
            user_prompt.to_string()
        }
    }

    fn bpe_encode_piece(&self, piece: &str) -> Vec<u32> {
        if piece.is_empty() {
            return Vec::new();
        }
        // Encode raw UTF-8 bytes into GPT-2 ByteLevel unicode symbols.
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if !self.merge_ranks.is_empty() && word.len() > 1 {
            loop {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..word.len() - 1 {
                    if let Some(&r) = self.merge_ranks.get(&(word[i].clone(), word[i + 1].clone()))
                    {
                        if r < best_rank {
                            best_rank = r;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", word[idx], word[idx + 1]);
                word.splice(idx..=idx + 1, std::iter::once(merged));
                if word.len() <= 1 {
                    break;
                }
            }
        }

        let mut out = Vec::with_capacity(word.len());
        for sym in word {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // Byte-level fallback if symbol wasn't merged in vocab.
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.vocab.is_empty() {
            return text.as_bytes().iter().map(|&b| b as u32).collect();
        }
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Check if a special token matches at current prefix.
            let mut matched_special = None;
            for (sp, id) in &self.special_tokens {
                if rest.starts_with(sp) {
                    matched_special = Some((sp.len(), *id));
                    break;
                }
            }
            if let Some((slen, id)) = matched_special {
                ids.push(id);
                rest = &rest[slen..];
                continue;
            }

            // Advance up to the next special token or end.
            let next_sp = self
                .special_tokens
                .iter()
                .filter_map(|(sp, _)| rest.find(sp))
                .min()
                .unwrap_or(rest.len());
            let chunk = &rest[..next_sp];
            rest = &rest[next_sp..];

            // Pre-tokenize into GPT-2 style chunks (keeping leading space with following word).
            let mut start = 0usize;
            let bytes = chunk.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                // Split before spaces when preceded by non-space, or on newlines.
                if i > start && (bytes[i] == b' ' || bytes[i] == b'\n') && bytes[i - 1] != b' ' {
                    ids.extend(self.bpe_encode_piece(&chunk[start..i]));
                    start = i;
                }
                i += 1;
            }
            if start < chunk.len() {
                ids.extend(self.bpe_encode_piece(&chunk[start..]));
            }
        }
        ids
    }

    pub fn decode_token(&self, id: u32) -> String {
        let idx = id as usize;
        if idx >= self.vocab.len() {
            return String::new();
        }
        let tok = &self.vocab[idx];
        if (tok.starts_with("<|") && tok.ends_with("|>")) || tok == "<s>" || tok == "</s>" {
            return String::new();
        }
        if !self.merge_ranks.is_empty() {
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    bytes.extend_from_slice(ch.to_string().as_bytes());
                }
            }
            return String::from_utf8_lossy(&bytes).into_owned();
        }
        tok.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_encode_decode_roundtrip() {
        let vocab = vec![
            "h".to_string(),
            "e".to_string(),
            "l".to_string(),
            "o".to_string(),
            "he".to_string(),
            "llo".to_string(),
            "Ġ".to_string(),
            "w".to_string(),
            "r".to_string(),
            "d".to_string(),
            "Ġworld".to_string(),
            "<|im_start|>".to_string(),
        ];
        let merges = vec![
            "h e".to_string(),
            "l l".to_string(),
            "ll o".to_string(),
            "Ġ w".to_string(),
            "Ġw o".to_string(),
            "Ġwo r".to_string(),
            "Ġwor l".to_string(),
            "Ġworl d".to_string(),
        ];
        // Add intermediate merge targets to vocab
        let mut full_vocab = vocab;
        for sym in ["ll", "Ġw", "Ġwo", "Ġwor", "Ġworl"] {
            full_vocab.push(sym.to_string());
        }
        let tok = BpeTokenizer::new(full_vocab, merges);
        let ids = tok.encode("<|im_start|>hello world");
        assert_eq!(ids[0], 11);
        let decoded: String = ids.iter().map(|&id| tok.decode_token(id)).collect();
        assert_eq!(decoded, "hello world");
    }
}
