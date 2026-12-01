use runny_engine::pool::PCorePool;
use runny_lut::{
    gemm_multi_token_i6_range_ptr, gemm_multi_token_range_ptr, gemv_m1_range_ptr, ActivationLut,
    PackedTernaryMatrix,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::time::Instant;

#[repr(align(64))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Align64([u8; 64]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_sum_bytes(ptr: *const u8, bytes: usize) -> u64 {
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 128 <= bytes {
        let v0 = _mm256_load_si256(ptr.add(i) as *const __m256i);
        let v1 = _mm256_load_si256(ptr.add(i + 32) as *const __m256i);
        let v2 = _mm256_load_si256(ptr.add(i + 64) as *const __m256i);
        let v3 = _mm256_load_si256(ptr.add(i + 96) as *const __m256i);
        acc0 = _mm256_add_epi64(acc0, v0);
        acc1 = _mm256_add_epi64(acc1, v1);
        acc2 = _mm256_add_epi64(acc2, v2);
        acc3 = _mm256_add_epi64(acc3, v3);
        i += 128;
    }
    let sum = _mm256_add_epi64(
        _mm256_add_epi64(acc0, acc1),
        _mm256_add_epi64(acc2, acc3),
    );
    let mut out = [0u64; 4];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, sum);
    out.iter().sum()
}

unsafe fn sum_bytes_fast(ptr: *const u8, bytes: usize) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return avx2_sum_bytes(ptr, bytes);
        }
    }
    let words = std::slice::from_raw_parts(ptr as *const u64, bytes / 8);
    let mut s = 0u64;
    for &w in words {
        s = s.wrapping_add(w);
    }
    s
}

fn measure_read_bandwidth(pool: &PCorePool, name: &str, bytes: usize, iters: usize, single_thread: bool) {
    let blocks = vec![Align64([1u8; 64]); bytes.div_ceil(64)];
    let base_ptr = blocks.as_ptr() as usize;
    let total_bytes = blocks.len() * 64;

    let warm = unsafe { sum_bytes_fast(base_ptr as *const u8, total_bytes) };
    std::hint::black_box(warm);

    let n_threads = if single_thread { 1 } else { pool.n_threads };
    let start = Instant::now();
    if single_thread {
        let mut sink = 0u64;
        for _ in 0..iters {
            sink = sink.wrapping_add(unsafe { sum_bytes_fast(base_ptr as *const u8, total_bytes) });
        }
        std::hint::black_box(sink);
    } else {
        let chunk = (total_bytes / n_threads) & !127;
        pool.parallel_for(|tid, nt| {
            let ptr_val = base_ptr + tid * chunk;
            let len = if tid + 1 == nt {
                total_bytes - tid * chunk
            } else {
                chunk
            };
            let mut sink = 0u64;
            for _ in 0..iters {
                sink = sink.wrapping_add(unsafe { sum_bytes_fast(ptr_val as *const u8, len) });
            }
            std::hint::black_box(sink);
        });
    }
    let elapsed = start.elapsed().as_secs_f64();
    let gb_s = (total_bytes as f64 * iters as f64) / elapsed / 1e9;
    println!(
        "  [{name:<26}] {:>6.2} MB x {:>4} iters | {:>2} threads | {:>7.2} GB/s",
        total_bytes as f64 / (1024.0 * 1024.0),
        iters,
        n_threads,
        gb_s
    );
}

fn bench_lut_kernel(
    pool: &PCorePool,
    label: &str,
    rows: usize,
    cols: usize,
    m_tokens: usize,
    iters: usize,
    non_temporal: bool,
    fast_i6: bool,
) {
    let mut w_raw = vec![0i8; rows * cols];
    for (i, v) in w_raw.iter_mut().enumerate() {
        *v = ((i % 3) as i8) - 1;
    }
    let w = PackedTernaryMatrix::from_ternary(&w_raw, rows, cols);

    let bound = if fast_i6 { 31 } else { 63 };
    let span = bound * 2 + 1;
    let x_raw: Vec<i8> = (0..cols)
        .map(|i| ((i % span) as i32 - bound as i32) as i8)
        .collect();
    let luts: Vec<ActivationLut> = (0..m_tokens)
        .map(|_| ActivationLut::from_i7(&x_raw, w.padded_cols))
        .collect();

    let mut out = vec![0i32; m_tokens * rows];
    let tiles_per_thread = w.n_tiles.div_ceil(pool.n_threads);
    let out_ptr_addr = out.as_mut_ptr() as usize;

    let run_once = || {
        pool.parallel_for(|tid, _nt| {
            let nt_start = tid * tiles_per_thread;
            let nt_end = ((tid + 1) * tiles_per_thread).min(w.n_tiles);
            if nt_start >= nt_end {
                return;
            }
            unsafe {
                let ptr = out_ptr_addr as *mut i32;
                if m_tokens == 1 {
                    gemv_m1_range_ptr(&w, &luts[0], nt_start, nt_end, ptr, non_temporal);
                } else if fast_i6 {
                    gemm_multi_token_i6_range_ptr(&w, &luts, nt_start, nt_end, ptr, rows, non_temporal);
                } else {
                    gemm_multi_token_range_ptr(&w, &luts, nt_start, nt_end, ptr, rows, non_temporal);
                }
            }
        });
    };

    // Warmup
    for _ in 0..5 {
        run_once();
    }

    let start = Instant::now();
    for _ in 0..iters {
        run_once();
    }
    let elapsed = start.elapsed().as_secs_f64();
    std::hint::black_box(&out);

    let weight_mb = w.byte_len as f64 / (1024.0 * 1024.0);
    let macs_per_iter = (rows as f64) * (cols as f64) * (m_tokens as f64);
    let gmac_s = (macs_per_iter * iters as f64) / elapsed / 1e9;
    let eff_bw_gb_s = (w.byte_len as f64 * iters as f64) / elapsed / 1e9;
    let us_per_pass = (elapsed / iters as f64) * 1e6;

    println!(
        "  [{label:<30}] M={m_tokens:>2} | W={weight_mb:>5.2} MB | {us_per_pass:>7.1} us/pass | {gmac_s:>7.1} GMAC/s | {eff_bw_gb_s:>6.2} GB/s weight-read"
    );
}

fn main() {
    let pool = PCorePool::new();
    println!(
        "=== RUNNY Persistent P-Core Pool ({} P-cores, {} E-cores detected) ===",
        pool.topology.p_core_masks.len(),
        pool.topology.e_core_masks.len()
    );

    println!("\n--- Stage 0: Cache & DDR5 Sustained Read Bandwidth ---");
    measure_read_bandwidth(&pool, "L2 Cache (1 P-core)", 512 * 1024, 5000, true);
    measure_read_bandwidth(&pool, "L3 Cache (1 P-core)", 8 * 1024 * 1024, 400, true);
    measure_read_bandwidth(&pool, "L3 Cache (6 P-cores)", 12 * 1024 * 1024, 400, false);
    measure_read_bandwidth(&pool, "DDR5 DRAM (6 P-cores)", 128 * 1024 * 1024, 40, false);

    println!("\n--- Stage 1: AVX2 VPSHUFB 1.58-bit LUT Kernel (Persistent Spin Pool) ---");
    bench_lut_kernel(&pool, "L3-Hot 4096x4096 i7", 4096, 4096, 1, 1000, false, false);
    bench_lut_kernel(&pool, "L3-Hot 4096x4096 i7", 4096, 4096, 8, 500, false, false);
    bench_lut_kernel(&pool, "L3-Hot 4096x4096 i6-FAST", 4096, 4096, 8, 500, false, true);
    bench_lut_kernel(&pool, "L3-Hot 4096x4096 i6-FAST", 4096, 4096, 16, 400, false, true);

    bench_lut_kernel(&pool, "DRAM-Cold 16384x8192 i7", 16384, 8192, 1, 100, true, false);
    bench_lut_kernel(&pool, "DRAM-Cold 16384x8192 i7", 16384, 8192, 8, 60, true, false);
    bench_lut_kernel(&pool, "DRAM-Cold 16384x8192 i6-FAST", 16384, 8192, 8, 60, true, true);
    bench_lut_kernel(&pool, "DRAM-Cold 16384x8192 i6-FAST", 16384, 8192, 16, 50, true, true);
}
