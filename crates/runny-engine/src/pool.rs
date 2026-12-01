//! Persistent hybrid P-core / E-core thread pool using OS thread affinity (Windows & Linux) and lock-free spin barriers.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[derive(Clone, Debug)]
pub struct CoreTopology {
    pub p_core_masks: Vec<usize>,
    pub e_core_masks: Vec<usize>,
    #[cfg(target_os = "linux")]
    pub p_core_ids: Vec<usize>,
    #[cfg(target_os = "linux")]
    pub e_core_ids: Vec<usize>,
}

#[cfg(target_os = "windows")]
mod os_impl {
    use super::CoreTopology;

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

    const RELATION_PROCESSOR_CORE: u32 = 0;
    const THREAD_PRIORITY_HIGHEST: i32 = 2;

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
}

#[cfg(target_os = "linux")]
mod os_impl {
    use super::CoreTopology;
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
        fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    }

    const PRIO_PROCESS: i32 = 0;

    fn parse_cpu_list(text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for part in text.trim().split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if let Some((a, b)) = p.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                    for c in lo..=hi {
                        out.push(c);
                    }
                }
            } else if let Ok(c) = p.parse::<usize>() {
                out.push(c);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn read_cpu_ids_fallback() -> Vec<usize> {
        if let Ok(online) = fs::read_to_string("/sys/devices/system/cpu/online") {
            let ids = parse_cpu_list(&online);
            if !ids.is_empty() {
                return ids;
            }
        }
        let n = std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(1);
        (0..n).collect()
    }

    pub fn detect_topology() -> CoreTopology {
        let online_ids = read_cpu_ids_fallback();
        let cpu_base = Path::new("/sys/devices/system/cpu");

        // Deduplicate SMT siblings so each physical core gets 1 thread.
        let mut seen_phys_rep = BTreeSet::new();
        let mut physical_cpus = Vec::new();
        for &cpu in &online_ids {
            let online_file = cpu_base.join(format!("cpu{cpu}/online"));
            if let Ok(s) = fs::read_to_string(&online_file) {
                if s.trim() == "0" {
                    continue;
                }
            }
            let sib_path = cpu_base.join(format!("cpu{cpu}/topology/thread_siblings_list"));
            let rep = fs::read_to_string(&sib_path)
                .ok()
                .and_then(|s| parse_cpu_list(&s).into_iter().min())
                .unwrap_or(cpu);
            if seen_phys_rep.insert(rep) {
                physical_cpus.push(rep);
            }
        }
        if physical_cpus.is_empty() {
            physical_cpus.push(0);
        }

        // Check Intel hybrid sysfs (/sys/devices/cpu_core/cpus vs cpu_atom/cpus), then capacity/cpufreq.
        let mut p_ids = Vec::new();
        let mut e_ids = Vec::new();
        if let (Ok(core_s), Ok(atom_s)) = (
            fs::read_to_string("/sys/devices/cpu_core/cpus"),
            fs::read_to_string("/sys/devices/cpu_atom/cpus"),
        ) {
            let core_set: BTreeSet<usize> = parse_cpu_list(&core_s).into_iter().collect();
            let atom_set: BTreeSet<usize> = parse_cpu_list(&atom_s).into_iter().collect();
            for &cpu in &physical_cpus {
                if atom_set.contains(&cpu) && !core_set.contains(&cpu) {
                    e_ids.push(cpu);
                } else {
                    p_ids.push(cpu);
                }
            }
        } else {
            let mut scored = Vec::with_capacity(physical_cpus.len());
            for &cpu in &physical_cpus {
                let cap = fs::read_to_string(cpu_base.join(format!("cpu{cpu}/cpu_capacity")))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                let freq = fs::read_to_string(cpu_base.join(format!("cpu{cpu}/cpufreq/cpuinfo_max_freq")))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                scored.push((cpu, cap.or(freq).unwrap_or(0)));
            }
            let max_score = scored.iter().map(|(_, s)| *s).max().unwrap_or(0);
            let min_score = scored.iter().map(|(_, s)| *s).min().unwrap_or(0);
            if max_score > 0 && max_score != min_score {
                for (cpu, s) in scored {
                    if s == max_score {
                        p_ids.push(cpu);
                    } else {
                        e_ids.push(cpu);
                    }
                }
            } else {
                p_ids = physical_cpus;
            }
        }

        if p_ids.is_empty() {
            p_ids.push(0);
        }

        let p_core_masks = p_ids
            .iter()
            .map(|&id| 1usize.checked_shl(id as u32).unwrap_or(1))
            .collect();
        let e_core_masks = e_ids
            .iter()
            .map(|&id| 1usize.checked_shl(id as u32).unwrap_or(1))
            .collect();

        CoreTopology {
            p_core_masks,
            e_core_masks,
            p_core_ids: p_ids,
            e_core_ids: e_ids,
        }
    }

    pub fn pin_thread_cpu(cpu_id: usize, high_priority: bool) {
        let mut set = [0usize; 16]; // 1024-bit cpu_set_t
        let bits = usize::BITS as usize;
        let word = cpu_id / bits;
        if word < set.len() {
            set[word] = 1usize << (cpu_id % bits);
            unsafe {
                let _ = sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr());
            }
        }
        if high_priority {
            unsafe {
                let _ = setpriority(PRIO_PROCESS, 0, -5);
            }
        }
    }

    pub fn pin_thread(mask: usize, high_priority: bool) {
        let cpu_id = if mask != 0 { mask.trailing_zeros() as usize } else { 0 };
        pin_thread_cpu(cpu_id, high_priority);
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod os_impl {
    use super::CoreTopology;

    pub fn detect_topology() -> CoreTopology {
        let n = std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(1)
            .min(usize::BITS as usize);
        CoreTopology {
            p_core_masks: (0..n).map(|i| 1usize << i).collect(),
            e_core_masks: vec![],
        }
    }

    pub fn pin_thread(_mask: usize, _high_priority: bool) {}
}

pub fn detect_topology() -> CoreTopology {
    os_impl::detect_topology()
}

pub fn pin_thread(mask: usize, high_priority: bool) {
    os_impl::pin_thread(mask, high_priority);
}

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

fn spawn_worker(
    s: std::sync::Arc<SharedState>,
    tid: usize,
    target: usize,
    high_priority: bool,
) -> JoinHandle<()> {
    thread::spawn(move || {
        #[cfg(target_os = "linux")]
        os_impl::pin_thread_cpu(target, high_priority);
        #[cfg(not(target_os = "linux"))]
        pin_thread(target, high_priority);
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
                let f: unsafe fn(usize, usize, usize) = unsafe { std::mem::transmute(fn_ptr) };
                unsafe { f(tid, s.n_workers, ctx_ptr) };
            }

            s.done_count.0.fetch_add(1, Ordering::Release);
        }
    })
}

fn new_shared(n_workers: usize) -> std::sync::Arc<SharedState> {
    std::sync::Arc::new(SharedState {
        epoch: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
        done_count: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
        sleeping_count: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
        shutdown: AtomicBool::new(false),
        job_fn: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
        job_ctx: CacheAlignedAtomicUsize(AtomicUsize::new(0)),
        n_workers,
        park_mu: Mutex::new(()),
        park_cv: Condvar::new(),
    })
}

/// Persistent spin-barrier thread pool pinned to P-cores (main thread acts as worker 0),
/// plus dynamic work-stealing E-core helpers for DRAM-bandwidth-bound Q4_0 layers.
pub struct PCorePool {
    shared: std::sync::Arc<SharedState>,
    handles: Vec<JoinHandle<()>>,
    e_shared: Option<std::sync::Arc<SharedState>>,
    e_handles: Vec<JoinHandle<()>>,
    pub n_threads: usize,
    pub n_all_threads: usize,
    pub use_e_cores: bool,
    pub topology: CoreTopology,
}

impl PCorePool {
    pub fn new() -> Self {
        let topology = detect_topology();
        #[cfg(target_os = "linux")]
        let (p_targets, e_targets) = (
            if topology.p_core_ids.is_empty() {
                vec![0]
            } else {
                topology.p_core_ids.clone()
            },
            topology.e_core_ids.clone(),
        );
        #[cfg(not(target_os = "linux"))]
        let (p_targets, e_targets) = (
            if topology.p_core_masks.is_empty() {
                vec![1]
            } else {
                topology.p_core_masks.clone()
            },
            topology.e_core_masks.clone(),
        );
        let n_threads = p_targets.len();
        // Default to pure P-core spin pool (saturates dual-channel DDR5 with zero E-core contention).
        // Set RUNNY_PE_POOL=1 on systems with many slow cores where extra DRAM request queues help.
        let use_e_cores = !e_targets.is_empty()
            && std::env::var("RUNNY_PE_POOL").map(|v| v == "1").unwrap_or(false);

        // Pin calling thread to P-core 0.
        #[cfg(target_os = "linux")]
        os_impl::pin_thread_cpu(p_targets[0], true);
        #[cfg(not(target_os = "linux"))]
        pin_thread(p_targets[0], true);

        let shared = new_shared(n_threads);
        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for (tid, &target) in p_targets.iter().enumerate().skip(1) {
            handles.push(spawn_worker(shared.clone(), tid, target, true));
        }

        let (e_shared, e_handles) = if use_e_cores {
            let n_e = e_targets.len();
            let es = new_shared(n_e);
            let eh = e_targets
                .iter()
                .enumerate()
                .map(|(idx, &target)| spawn_worker(es.clone(), idx, target, false))
                .collect();
            (Some(es), eh)
        } else {
            (None, Vec::new())
        };

        let n_all_threads = n_threads + e_handles.len();
        Self {
            shared,
            handles,
            e_shared,
            e_handles,
            n_threads,
            n_all_threads,
            use_e_cores,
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

    /// Dynamic chunk work-stealing across P-cores + E-cores (saturates multi-channel DDR5 with zero P/E skew).
    #[inline]
    pub fn parallel_for_dynamic_all<F>(&self, total: usize, chunk_size: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let chunk = chunk_size.max(1);
        if self.n_all_threads == 1 || total <= chunk * 2 {
            f(0, total);
            return;
        }

        let cursor = CacheAlignedAtomicUsize(AtomicUsize::new(0));
        let worker_job = |_: usize, _: usize| loop {
            let start = cursor.0.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            f(start, end);
        };

        let Some(ref es) = self.e_shared else {
            self.parallel_for(|tid, nt| worker_job(tid, nt));
            return;
        };

        // Use all P-cores + E-cores only when matrix is big enough to amortize waking E-cores.
        if total < chunk * self.n_all_threads * 2 {
            self.parallel_for(|tid, nt| worker_job(tid, nt));
            return;
        }

        // Dispatch both E-core group and P-core group using the same work-stealing closure.
        fn run_both<J: Fn(usize, usize) + Sync>(
            pool: &PCorePool,
            es: &SharedState,
            job: &J,
        ) {
            unsafe fn tramp<J: Fn(usize, usize) + Sync>(tid: usize, nt: usize, ctx: usize) {
                let func = &*(ctx as *const J);
                func(tid, nt);
            }
            let fn_addr = tramp::<J> as *const () as usize;
            let ctx_addr = job as *const J as usize;

            es.done_count.0.store(0, Ordering::Release);
            es.job_fn.0.store(fn_addr, Ordering::Release);
            es.job_ctx.0.store(ctx_addr, Ordering::Release);
            es.epoch.0.fetch_add(1, Ordering::SeqCst);
            if es.sleeping_count.0.load(Ordering::SeqCst) > 0 {
                let _g = es.park_mu.lock().unwrap();
                es.park_cv.notify_all();
            }

            pool.shared.done_count.0.store(0, Ordering::Release);
            pool.shared.job_fn.0.store(fn_addr, Ordering::Release);
            pool.shared.job_ctx.0.store(ctx_addr, Ordering::Release);
            pool.shared.epoch.0.fetch_add(1, Ordering::SeqCst);
            if pool.shared.sleeping_count.0.load(Ordering::SeqCst) > 0 {
                let _g = pool.shared.park_mu.lock().unwrap();
                pool.shared.park_cv.notify_all();
            }

            job(0, pool.n_all_threads);

            let p_target = pool.n_threads - 1;
            while pool.shared.done_count.0.load(Ordering::Acquire) < p_target {
                std::hint::spin_loop();
            }
            let e_target = pool.e_handles.len();
            while es.done_count.0.load(Ordering::Acquire) < e_target {
                std::hint::spin_loop();
            }
        }

        run_both(self, es, &worker_job);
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
        if let Some(ref es) = self.e_shared {
            es.job_fn.0.store(0, Ordering::Release);
            es.shutdown.store(true, Ordering::Release);
            es.epoch.0.fetch_add(1, Ordering::AcqRel);
            {
                let _g = es.park_mu.lock().unwrap();
                es.park_cv.notify_all();
            }
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        for h in self.e_handles.drain(..) {
            let _ = h.join();
        }
    }
}
