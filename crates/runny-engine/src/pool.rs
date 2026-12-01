//! Persistent CPU worker pool with Windows hybrid-core affinity.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetLogicalProcessorInformationEx(
        relationship_type: u32,
        buffer: *mut u8,
        returned_length: *mut u32,
    ) -> i32;
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(thread_handle: isize, thread_affinity_mask: usize) -> usize;
    fn SetThreadPriority(thread_handle: isize, priority: i32) -> i32;
}

#[cfg(windows)]
const RELATION_PROCESSOR_CORE: u32 = 0;
#[cfg(windows)]
const THREAD_PRIORITY_HIGHEST: i32 = 2;

#[derive(Clone, Debug)]
pub struct CoreTopology {
    pub p_core_masks: Vec<usize>,
    pub e_core_masks: Vec<usize>,
}

#[cfg(windows)]
pub fn detect_topology() -> CoreTopology {
    let mut len: u32 = 0;
    unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
    }
    if len == 0 {
        return CoreTopology {
            p_core_masks: vec![1],
            e_core_masks: vec![],
        };
    }
    let mut buf = vec![0u8; len as usize];
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len)
    };
    if ok == 0 {
        return CoreTopology {
            p_core_masks: vec![1],
            e_core_masks: vec![],
        };
    }

    let mut raw_cores = Vec::new();
    let mut offset = 0usize;
    while offset + 48 <= len as usize {
        let rel = u32::from_ne_bytes(buf[offset..offset + 4].try_into().unwrap());
        let size = u32::from_ne_bytes(buf[offset + 4..offset + 8].try_into().unwrap()) as usize;
        if size == 0 || offset + size > len as usize {
            break;
        }
        if rel == RELATION_PROCESSOR_CORE {
            let eff = buf[offset + 9];
            let mask = usize::from_ne_bytes(buf[offset + 32..offset + 40].try_into().unwrap());
            // Pick one logical processor per physical core to avoid SMT resource contention.
            let single_mask = 1usize << mask.trailing_zeros();
            raw_cores.push((eff, single_mask));
        }
        offset += size;
    }

    let max_eff = raw_cores.iter().map(|(e, _)| *e).max().unwrap_or(0);
    let p_core_masks = raw_cores
        .iter()
        .filter(|(e, _)| *e == max_eff)
        .map(|(_, m)| *m)
        .collect();
    let e_core_masks = raw_cores
        .iter()
        .filter(|(e, _)| *e < max_eff)
        .map(|(_, m)| *m)
        .collect();

    CoreTopology {
        p_core_masks,
        e_core_masks,
    }
}

#[cfg(windows)]
pub fn pin_thread(mask: usize, high_priority: bool) {
    unsafe {
        let h = GetCurrentThread();
        if mask != 0 {
            SetThreadAffinityMask(h, mask);
        }
        if high_priority {
            SetThreadPriority(h, THREAD_PRIORITY_HIGHEST);
        }
    }
}

#[cfg(not(windows))]
pub fn detect_topology() -> CoreTopology {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    CoreTopology {
        // The OS schedules workers within the process's allowed CPU set.
        p_core_masks: vec![0; threads],
        e_core_masks: vec![],
    }
}

#[cfg(not(windows))]
pub fn pin_thread(_mask: usize, _high_priority: bool) {}

#[repr(align(64))]
struct CacheAlignedAtomicUsize(AtomicUsize);

struct SharedState {
    epoch: CacheAlignedAtomicUsize,
    done_count: CacheAlignedAtomicUsize,
    sleeping_count: CacheAlignedAtomicUsize,
    shutdown: AtomicBool,
    job_fn: CacheAlignedAtomicUsize,
    job_ctx: CacheAlignedAtomicUsize,
    n_workers: usize,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

unsafe impl Sync for SharedState {}
unsafe impl Send for SharedState {}

/// Persistent spin-barrier thread pool pinned to P-cores (main thread acts as worker 0).
pub struct PCorePool {
    shared: std::sync::Arc<SharedState>,
    handles: Vec<JoinHandle<()>>,
    pub n_threads: usize,
    pub topology: CoreTopology,
}

impl PCorePool {
    pub fn new() -> Self {
        let topology = detect_topology();
        let masks = if topology.p_core_masks.is_empty() {
            vec![1]
        } else {
            topology.p_core_masks.clone()
        };
        let n_threads = masks.len();

        // Pin calling thread to P-core 0.
        pin_thread(masks[0], true);

        let shared = std::sync::Arc::new(SharedState {
            epoch: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
            done_count: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
            sleeping_count: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            job_fn: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
            job_ctx: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
            n_workers: n_threads,
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let s = shared.clone();
            let mask = masks[tid];
            handles.push(thread::spawn(move || {
                pin_thread(mask, true);
                let mut seen_epoch = 0usize;
                loop {
                    // Tight spin wait for sub-microsecond dispatch between layers, then park cleanly at 0% CPU when idle.
                    let mut spins = 0u32;
                    loop {
                        let cur = s.epoch.0.load(Ordering::Acquire);
                        if s.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        if cur != seen_epoch {
                            seen_epoch = cur;
                            break;
                        }
                        std::hint::spin_loop();
                        spins = spins.wrapping_add(1);
                        if spins >= 8192 {
                            let guard = s.park_mu.lock().unwrap();
                            s.sleeping_count.0.fetch_add(1, Ordering::SeqCst);
                            if s.shutdown.load(Ordering::Acquire) {
                                s.sleeping_count.0.fetch_sub(1, Ordering::SeqCst);
                                return;
                            }
                            if s.epoch.0.load(Ordering::SeqCst) == seen_epoch {
                                let _g = s.park_cv.wait(guard).unwrap();
                            }
                            s.sleeping_count.0.fetch_sub(1, Ordering::SeqCst);
                            spins = 0;
                        }
                    }

                    if s.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    let fn_ptr = s.job_fn.0.load(Ordering::Acquire);
                    let ctx_ptr = s.job_ctx.0.load(Ordering::Acquire);
                    if fn_ptr != 0 {
                        let f: unsafe fn(usize, usize, usize) =
                            unsafe { std::mem::transmute(fn_ptr) };
                        unsafe { f(tid, s.n_workers, ctx_ptr) };
                    }

                    s.done_count.0.fetch_add(1, Ordering::Release);
                }
            }));
        }

        Self {
            shared,
            handles,
            n_threads,
            topology,
        }
    }

    /// Runs `f(tid, n_threads)` concurrently across all P-cores (including caller as `tid = 0`).
    #[inline]
    pub fn parallel_for<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if self.n_threads == 1 {
            f(0, 1);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            tid: usize,
            n_threads: usize,
            ctx: usize,
        ) {
            let func = &*(ctx as *const F);
            func(tid, n_threads);
        }

        let fn_addr = trampoline::<F> as *const () as usize;
        let ctx_addr = &f as *const F as usize;

        self.shared.done_count.0.store(0, Ordering::Release);
        self.shared.job_fn.0.store(fn_addr, Ordering::Release);
        self.shared.job_ctx.0.store(ctx_addr, Ordering::Release);
        self.shared.epoch.0.fetch_add(1, Ordering::SeqCst);
        if self.shared.sleeping_count.0.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.park_mu.lock().unwrap();
            self.shared.park_cv.notify_all();
        }

        // Worker 0 executes on the calling P-core.
        f(0, self.n_threads);

        let target = self.n_threads - 1;
        while self.shared.done_count.0.load(Ordering::Acquire) < target {
            std::hint::spin_loop();
        }
    }
}

impl Drop for PCorePool {
    fn drop(&mut self) {
        self.shared.job_fn.0.store(0, Ordering::Release);
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.epoch.0.fetch_add(1, Ordering::AcqRel);
        {
            let _g = self.shared.park_mu.lock().unwrap();
            self.shared.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
