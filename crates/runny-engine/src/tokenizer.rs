//! HuggingFace ByteLevel BPE + SentencePiece (Gemma / Llama) Tokenizer in pure Rust.

use std::collections::HashMap;

pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub is_sentencepiece: bool,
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
                || tok == "<start_of_turn>"
                || tok == "<end_of_turn>"
                || tok == "<bos>"
                || tok == "<eos>"
                || tok == "<s>"
                || tok == "</s>"
            {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let is_sentencepiece = token_to_id.contains_key("<start_of_turn>")
            || vocab.iter().take(4096).any(|t| t.starts_with('\u{2581}'));

        Self {
            vocab,
            token_to_id,
            merge_ranks,
            special_tokens,
            is_sentencepiece,
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn has_chatml(&self) -> bool {
        self.token_to_id.contains_key("<|im_start|>")
            && self.token_to_id.contains_key("<|im_end|>")
    }

    pub fn has_gemma_turns(&self) -> bool {
        self.token_to_id.contains_key("<start_of_turn>")
            && self.token_to_id.contains_key("<end_of_turn>")
    }

    pub fn format_chat_prompt(&self, user_prompt: &str) -> String {
        if self.has_chatml() {
            format!(
                "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        } else if self.has_gemma_turns() {
            let bos = if self.token_to_id.contains_key("<bos>") {
                "<bos>"
            } else {
                ""
            };
            format!("{bos}<start_of_turn>user\n{user_prompt}<end_of_turn>\n<start_of_turn>model\n")
        } else {
            user_prompt.to_string()
        }
    }

    fn sp_encode_piece(&self, piece: &str) -> Vec<u32> {
        // SentencePiece replaces space ' ' with U+2581 '▁'
        let norm = piece.replace(' ', "\u{2581}");
        let mut out = Vec::new();
        let mut idx = 0usize;
        while idx < norm.len() {
            // Find longest matching token in vocab starting at `idx`.
            let mut matched = None;
            let rest = &norm[idx..];
            // Cap scan length to max reasonable token byte len (48 bytes).
            let max_end = rest
                .char_indices()
                .map(|(i, c)| i + c.len_utf8())
                .take_while(|&end| end <= 48)
                .collect::<Vec<_>>();
            for &end in max_end.iter().rev() {
                let sub = &rest[..end];
                if let Some(&id) = self.token_to_id.get(sub) {
                    matched = Some((end, id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                out.push(id);
                idx += len;
            } else {
                // Byte-level <0xXX> fallback
                let ch = rest.chars().next().unwrap();
                for &b in ch.to_string().as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    }
                }
                idx += ch.len_utf8();
            }
        }
        out
    }

    fn bpe_encode_piece(&self, piece: &str) -> Vec<u32> {
        if piece.is_empty() {
            return Vec::new();
        }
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

            let next_sp = self
                .special_tokens
                .iter()
                .filter_map(|(sp, _)| rest.find(sp))
                .min()
                .unwrap_or(rest.len());
            let chunk = &rest[..next_sp];
            rest = &rest[next_sp..];

            if self.is_sentencepiece {
                ids.extend(self.sp_encode_piece(chunk));
            } else {
                let mut start = 0usize;
                let bytes = chunk.as_bytes();
                let mut i = 0usize;
                while i < bytes.len() {
                    if i > start && (bytes[i] == b' ' || bytes[i] == b'\n') && bytes[i - 1] != b' '
                    {
                        ids.extend(self.bpe_encode_piece(&chunk[start..i]));
                        start = i;
                    }
                    i += 1;
                }
                if start < chunk.len() {
                    ids.extend(self.bpe_encode_piece(&chunk[start..]));
                }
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
        if (tok.starts_with("<|") && tok.ends_with("|>"))
            || tok == "<s>"
            || tok == "</s>"
            || tok == "<bos>"
            || tok == "<eos>"
            || tok == "<pad>"
            || tok == "<start_of_turn>"
            || tok == "<end_of_turn>"
        {
            return String::new();
        }
        if self.is_sentencepiece {
            if tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6 {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    return String::from_utf8_lossy(&[b]).into_owned();
                }
            }
            return tok.replace('\u{2581}', " ");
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

    #[test]
    fn test_sentencepiece_gemma_roundtrip() {
        let vocab = vec![
            "<pad>".to_string(),
            "<eos>".to_string(),
            "<bos>".to_string(),
            "<start_of_turn>".to_string(),
            "<end_of_turn>".to_string(),
            "Hello".to_string(),
            "\u{2581}world".to_string(),
        ];
        let tok = BpeTokenizer::new(vocab, Vec::new());
        assert!(tok.is_sentencepiece);
        let ids = tok.encode("<bos>Hello world");
        assert_eq!(ids, vec![2, 5, 6]);
        let decoded: String = ids.iter().map(|&id| tok.decode_token(id)).collect();
        assert_eq!(decoded, "Hello world");
    }
}
