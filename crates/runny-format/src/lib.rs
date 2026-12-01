//! Zero-copy `.rny` (`RNY1` / `RNY2` / `RNY3`) model container and Sparse-MoE / Dense LLM configuration.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MAGIC_V1: [u8; 4] = *b"RNY1";
pub const MAGIC_V2: [u8; 4] = *b"RNY2";
pub const MAGIC_V3: [u8; 4] = *b"RNY3";
pub const VERSION_1: u32 = 1;
pub const VERSION_2: u32 = 2;
pub const VERSION_3: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TensorPlacement {
    HotL3 = 0,
    ColdDram = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TensorDType {
    PackedTernary158 = 0,
    F32 = 1,
    I8 = 2,
    Q4Data = 3,
    Q4Scales = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ActivationKind {
    ReLU2 = 0,
    SiLU = 1,
    GeLU = 2,
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub shared_ffn_dim: usize,
    pub expert_ffn_dim: usize,
    pub n_experts: usize,
    pub top_k_experts: usize,
    pub early_exit_confidence: f32,
    pub min_exit_layer: usize,
    pub activation: ActivationKind,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

impl ModelConfig {
    pub fn sparse_7b_runny() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 2560,
            n_layers: 32,
            n_heads: 20,
            n_kv_heads: 4,
            head_dim: 128,
            shared_ffn_dim: 1024,
            expert_ffn_dim: 1536,
            n_experts: 16,
            top_k_experts: 1,
            early_exit_confidence: 0.92,
            min_exit_layer: 8,
            activation: ActivationKind::ReLU2,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_id: 2,
        }
    }

    pub fn ultra_sparse_7b() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 2048,
            n_layers: 28,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 128,
            shared_ffn_dim: 512,
            expert_ffn_dim: 1024,
            n_experts: 36,
            top_k_experts: 1,
            early_exit_confidence: 0.92,
            min_exit_layer: 6,
            activation: ActivationKind::ReLU2,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_id: 2,
        }
    }

    pub fn mini_test() -> Self {
        Self {
            vocab_size: 8_192,
            d_model: 512,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 64,
            shared_ffn_dim: 512,
            expert_ffn_dim: 512,
            n_experts: 8,
            top_k_experts: 1,
            early_exit_confidence: 0.92,
            min_exit_layer: 3,
            activation: ActivationKind::ReLU2,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_id: 2,
        }
    }

    pub fn total_parameters(&self) -> usize {
        let embed = self.vocab_size * self.d_model * if self.tie_word_embeddings { 1 } else { 2 };
        let q = self.d_model * (self.n_heads * self.head_dim);
        let k = self.d_model * (self.n_kv_heads * self.head_dim);
        let v = k;
        let o = (self.n_heads * self.head_dim) * self.d_model;
        let attn = q + k + v + o;
        let shared = 3 * self.d_model * self.shared_ffn_dim;
        let expert = 3 * self.d_model * self.expert_ffn_dim;
        let router = self.d_model * self.n_experts;
        let per_layer = attn + shared + router + self.n_experts * expert;
        embed + self.n_layers * per_layer
    }

    pub fn active_parameters_full_depth(&self) -> usize {
        let q = self.d_model * (self.n_heads * self.head_dim);
        let k = self.d_model * (self.n_kv_heads * self.head_dim);
        let v = k;
        let o = (self.n_heads * self.head_dim) * self.d_model;
        let attn = q + k + v + o;
        let shared = 3 * self.d_model * self.shared_ffn_dim;
        let expert = 3 * self.d_model * self.expert_ffn_dim;
        let per_layer = attn + shared + self.top_k_experts * expert;
        self.n_layers * per_layer
    }
}

#[derive(Clone, Debug)]
pub struct RnyFileHeader {
    pub version: u32,
    pub config: ModelConfig,
    pub n_tensors: u32,
    pub source_format: String,
    pub vocab: Vec<String>,
    pub merges: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct TensorDesc {
    pub name: String,
    pub rows: u32,
    pub cols: u32,
    pub dtype: TensorDType,
    pub placement: TensorPlacement,
    pub scale: f32,
    pub byte_offset: u64,
    pub byte_len: u64,
}

pub struct RnyWriteTensor<'a> {
    pub name: &'a str,
    pub rows: u32,
    pub cols: u32,
    pub dtype: TensorDType,
    pub placement: TensorPlacement,
    pub scale: f32,
    pub bytes: &'a [u8],
}

pub struct LoadedRnyFile {
    pub header: RnyFileHeader,
    pub descriptors: Vec<TensorDesc>,
    pub payload: Vec<u8>,
    pub by_name: HashMap<String, usize>,
}

impl LoadedRnyFile {
    pub fn tensor_bytes(&self, name: &str) -> Option<(&TensorDesc, &[u8])> {
        let idx = *self.by_name.get(name)?;
        let desc = &self.descriptors[idx];
        let start = desc.byte_offset as usize;
        let end = start + desc.byte_len as usize;
        Some((desc, &self.payload[start..end]))
    }
}

pub fn write_rny_v3<P: AsRef<Path>>(
    path: P,
    config: &ModelConfig,
    source_format: &str,
    vocab: &[String],
    merges: &[String],
    tensors: &[RnyWriteTensor<'_>],
) -> io::Result<()> {
    let mut f = File::create(path)?;
    f.write_all(&MAGIC_V3)?;
    f.write_all(&VERSION_3.to_le_bytes())?;
    let fields: [u32; 11] = [
        config.vocab_size as u32,
        config.d_model as u32,
        config.n_layers as u32,
        config.n_heads as u32,
        config.n_kv_heads as u32,
        config.head_dim as u32,
        config.shared_ffn_dim as u32,
        config.expert_ffn_dim as u32,
        config.n_experts as u32,
        config.top_k_experts as u32,
        config.min_exit_layer as u32,
    ];
    for val in fields {
        f.write_all(&val.to_le_bytes())?;
    }
    f.write_all(&config.early_exit_confidence.to_le_bytes())?;
    // V3 extra architectural fields
    f.write_all(&[config.activation as u8, if config.tie_word_embeddings { 1 } else { 0 }])?;
    f.write_all(&config.rope_theta.to_le_bytes())?;
    f.write_all(&config.rms_eps.to_le_bytes())?;
    f.write_all(&config.bos_token_id.to_le_bytes())?;
    f.write_all(&config.eos_token_id.to_le_bytes())?;

    let src_b = source_format.as_bytes();
    f.write_all(&(src_b.len() as u16).to_le_bytes())?;
    f.write_all(src_b)?;

    f.write_all(&(vocab.len() as u32).to_le_bytes())?;
    for tok in vocab {
        let tb = tok.as_bytes();
        let len = tb.len().min(u16::MAX as usize) as u16;
        f.write_all(&len.to_le_bytes())?;
        f.write_all(&tb[..len as usize])?;
    }

    f.write_all(&(merges.len() as u32).to_le_bytes())?;
    for m in merges {
        let mb = m.as_bytes();
        let len = mb.len().min(u16::MAX as usize) as u16;
        f.write_all(&len.to_le_bytes())?;
        f.write_all(&mb[..len as usize])?;
    }

    f.write_all(&(tensors.len() as u32).to_le_bytes())?;

    let mut running_offset = 0u64;
    for t in tensors {
        let nb = t.name.as_bytes();
        f.write_all(&(nb.len() as u16).to_le_bytes())?;
        f.write_all(nb)?;
        f.write_all(&t.rows.to_le_bytes())?;
        f.write_all(&t.cols.to_le_bytes())?;
        f.write_all(&[t.dtype as u8])?;
        f.write_all(&[t.placement as u8])?;
        f.write_all(&t.scale.to_le_bytes())?;
        f.write_all(&running_offset.to_le_bytes())?;
        f.write_all(&(t.bytes.len() as u64).to_le_bytes())?;
        running_offset += (t.bytes.len() as u64).div_ceil(64) * 64;
    }

    let cur_pos = f.stream_position()?;
    let align_pad = (64 - (cur_pos % 64)) % 64;
    let pad_zero = [0u8; 64];
    if align_pad > 0 {
        f.write_all(&pad_zero[..align_pad as usize])?;
    }

    for t in tensors {
        f.write_all(t.bytes)?;
        let rem = t.bytes.len() % 64;
        if rem != 0 {
            f.write_all(&pad_zero[..64 - rem])?;
        }
    }
    Ok(())
}

pub fn write_rny_v2<P: AsRef<Path>>(
    path: P,
    config: &ModelConfig,
    source_format: &str,
    vocab: &[String],
    tensors: &[RnyWriteTensor<'_>],
) -> io::Result<()> {
    write_rny_v3(path, config, source_format, vocab, &[], tensors)
}

pub fn write_rny_container<P: AsRef<Path>>(
    path: P,
    config: &ModelConfig,
    tensors: &[(&str, u32, u32, TensorPlacement, &[u8])],
) -> io::Result<()> {
    let wrapped: Vec<RnyWriteTensor<'_>> = tensors
        .iter()
        .map(|(name, rows, cols, placement, bytes)| RnyWriteTensor {
            name,
            rows: *rows,
            cols: *cols,
            dtype: TensorDType::PackedTernary158,
            placement: *placement,
            scale: 1.0,
            bytes,
        })
        .collect();
    write_rny_v3(path, config, "rny-native", &[], &[], &wrapped)
}

fn read_u16(f: &mut File) -> io::Result<u16> {
    let mut b = [0u8; 2];
    f.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(f: &mut File) -> io::Result<u32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(f: &mut File) -> io::Result<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32(f: &mut File) -> io::Result<f32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_header_internal(f: &mut File) -> io::Result<(RnyFileHeader, Vec<TensorDesc>, u64)> {
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if magic != MAGIC_V1 && magic != MAGIC_V2 && magic != MAGIC_V3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid RNY magic (expected RNY1, RNY2, or RNY3)",
        ));
    }
    let version = read_u32(f)?;
    if version != VERSION_1 && version != VERSION_2 && version != VERSION_3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Unsupported RNY version",
        ));
    }

    let vocab_size = read_u32(f)? as usize;
    let d_model = read_u32(f)? as usize;
    let n_layers = read_u32(f)? as usize;
    let n_heads = read_u32(f)? as usize;
    let n_kv_heads = read_u32(f)? as usize;
    let head_dim = read_u32(f)? as usize;
    let shared_ffn_dim = read_u32(f)? as usize;
    let expert_ffn_dim = read_u32(f)? as usize;
    let n_experts = read_u32(f)? as usize;
    let top_k_experts = read_u32(f)? as usize;
    let min_exit_layer = read_u32(f)? as usize;
    let early_exit_confidence = read_f32(f)?;

    let (activation, tie_word_embeddings, rope_theta, rms_eps, bos_token_id, eos_token_id) =
        if version >= VERSION_3 {
            let mut flags = [0u8; 2];
            f.read_exact(&mut flags)?;
            let act = match flags[0] {
                1 => ActivationKind::SiLU,
                2 => ActivationKind::GeLU,
                _ => ActivationKind::ReLU2,
            };
            let tie = flags[1] != 0;
            let theta = read_f32(f)?;
            let eps = read_f32(f)?;
            let bos = read_u32(f)?;
            let eos = read_u32(f)?;
            (act, tie, theta, eps, bos, eos)
        } else {
            (ActivationKind::ReLU2, false, 10_000.0, 1e-5, 1, 2)
        };

    let (source_format, vocab, merges) = if version >= VERSION_2 {
        let slen = read_u16(f)? as usize;
        let mut sb = vec![0u8; slen];
        f.read_exact(&mut sb)?;
        let sfmt = String::from_utf8_lossy(&sb).into_owned();

        let vlen = read_u32(f)? as usize;
        let mut v = Vec::with_capacity(vlen);
        for _ in 0..vlen {
            let tlen = read_u16(f)? as usize;
            let mut tb = vec![0u8; tlen];
            f.read_exact(&mut tb)?;
            v.push(String::from_utf8_lossy(&tb).into_owned());
        }

        let merges = if version >= VERSION_3 {
            let mlen = read_u32(f)? as usize;
            let mut mvec = Vec::with_capacity(mlen);
            for _ in 0..mlen {
                let len = read_u16(f)? as usize;
                let mut mb = vec![0u8; len];
                f.read_exact(&mut mb)?;
                mvec.push(String::from_utf8_lossy(&mb).into_owned());
            }
            mvec
        } else {
            Vec::new()
        };

        (sfmt, v, merges)
    } else {
        ("rny1-legacy".to_string(), Vec::new(), Vec::new())
    };

    let n_tensors = read_u32(f)?;
    let mut descs = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let nlen = read_u16(f)? as usize;
        let mut name_b = vec![0u8; nlen];
        f.read_exact(&mut name_b)?;
        let name = String::from_utf8_lossy(&name_b).into_owned();
        let rows = read_u32(f)?;
        let cols = read_u32(f)?;
        let dtype = if version >= VERSION_2 {
            let mut dt = [0u8; 1];
            f.read_exact(&mut dt)?;
            match dt[0] {
                0 => TensorDType::PackedTernary158,
                1 => TensorDType::F32,
                2 => TensorDType::I8,
                3 => TensorDType::Q4Data,
                _ => TensorDType::Q4Scales,
            }
        } else {
            TensorDType::PackedTernary158
        };
        let mut pl = [0u8; 1];
        f.read_exact(&mut pl)?;
        let placement = if pl[0] == 0 {
            TensorPlacement::HotL3
        } else {
            TensorPlacement::ColdDram
        };
        let scale = if version >= VERSION_2 {
            read_f32(f)?
        } else {
            1.0
        };
        let byte_offset = read_u64(f)?;
        let byte_len = read_u64(f)?;
        descs.push(TensorDesc {
            name,
            rows,
            cols,
            dtype,
            placement,
            scale,
            byte_offset,
            byte_len,
        });
    }

    let payload_start = if version >= VERSION_2 {
        let cur = f.stream_position()?;
        let align_pad = (64 - (cur % 64)) % 64;
        if align_pad > 0 {
            f.seek(SeekFrom::Current(align_pad as i64))?;
        }
        cur + align_pad
    } else {
        f.stream_position()?
    };

    let config = ModelConfig {
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        shared_ffn_dim,
        expert_ffn_dim,
        n_experts,
        top_k_experts,
        early_exit_confidence,
        min_exit_layer,
        activation,
        rope_theta,
        rms_eps,
        tie_word_embeddings,
        bos_token_id,
        eos_token_id,
    };

    Ok((
        RnyFileHeader {
            version,
            config,
            n_tensors,
            source_format,
            vocab,
            merges,
        },
        descs,
        payload_start,
    ))
}

pub fn read_rny_header<P: AsRef<Path>>(path: P) -> io::Result<(RnyFileHeader, Vec<TensorDesc>)> {
    let mut f = File::open(path)?;
    let (hdr, descs, _) = read_header_internal(&mut f)?;
    Ok((hdr, descs))
}

/// Reads tensor payloads on demand so a model loader can keep only its own weight buffers.
pub struct RnyReader {
    pub header: RnyFileHeader,
    descriptors: HashMap<String, TensorDesc>,
    file: RefCell<File>,
    payload_start: u64,
}

impl RnyReader {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let (header, descriptors, payload_start) = read_header_internal(&mut file)?;
        let payload_len = file.metadata()?.len().saturating_sub(payload_start);
        for desc in &descriptors {
            if desc
                .byte_offset
                .checked_add(desc.byte_len)
                .is_none_or(|end| end > payload_len)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "RNY tensor exceeds payload",
                ));
            }
        }
        let descriptors = descriptors
            .into_iter()
            .map(|desc| (desc.name.clone(), desc))
            .collect();
        Ok(Self {
            header,
            descriptors,
            file: RefCell::new(file),
            payload_start,
        })
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.descriptors.contains_key(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> io::Result<Option<(&TensorDesc, Vec<u8>)>> {
        let Some(desc) = self.descriptors.get(name) else {
            return Ok(None);
        };
        let size = usize::try_from(desc.byte_len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "RNY tensor is too large"))?;
        let mut file = self.file.borrow_mut();
        file.seek(SeekFrom::Start(self.payload_start + desc.byte_offset))?;
        let mut bytes = vec![0; size];
        file.read_exact(&mut bytes)?;
        Ok(Some((desc, bytes)))
    }
}

pub fn read_rny_file<P: AsRef<Path>>(path: P) -> io::Result<LoadedRnyFile> {
    let mut f = File::open(path)?;
    let (header, descriptors, payload_start) = read_header_internal(&mut f)?;
    let file_len = f.metadata()?.len();
    let payload_len = file_len.saturating_sub(payload_start) as usize;
    let mut payload = vec![0u8; payload_len];
    f.read_exact(&mut payload)?;

    let mut by_name = HashMap::with_capacity(descriptors.len());
    for (idx, d) in descriptors.iter().enumerate() {
        by_name.insert(d.name.clone(), idx);
    }

    Ok(LoadedRnyFile {
        header,
        descriptors,
        payload,
        by_name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rny_container_roundtrip() {
        let cfg = ModelConfig::ultra_sparse_7b();
        let dir = std::env::temp_dir();
        let path = dir.join("runny_test_roundtrip_v3.rny");
        let w0 = vec![0x44u8; 128];
        let w1 = vec![0x88u8; 96];
        let vocab = vec!["<bos>".to_string(), "hello".to_string(), "world".to_string()];
        let merges = vec!["h e".to_string(), "he llo".to_string()];
        write_rny_v3(
            &path,
            &cfg,
            "safetensors",
            &vocab,
            &merges,
            &[
                RnyWriteTensor {
                    name: "layer0.attn.wq",
                    rows: 16,
                    cols: 32,
                    dtype: TensorDType::PackedTernary158,
                    placement: TensorPlacement::HotL3,
                    scale: 0.25,
                    bytes: &w0,
                },
                RnyWriteTensor {
                    name: "layer5.moe.e0.gate",
                    rows: 32,
                    cols: 32,
                    dtype: TensorDType::Q4Data,
                    placement: TensorPlacement::ColdDram,
                    scale: 0.125,
                    bytes: &w1,
                },
            ],
        )
        .unwrap();

        let loaded = read_rny_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.header.version, VERSION_3);
        assert_eq!(loaded.header.vocab, vocab);
        assert_eq!(loaded.header.merges, merges);
        let (d0, b0) = loaded.tensor_bytes("layer0.attn.wq").unwrap();
        assert_eq!(d0.placement, TensorPlacement::HotL3);
        assert_eq!(b0, &w0[..]);
        let (d1, _) = loaded.tensor_bytes("layer5.moe.e0.gate").unwrap();
        assert_eq!(d1.dtype, TensorDType::Q4Data);
    }
}
