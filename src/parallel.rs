use rayon::ThreadPoolBuilder;

/// Execute `f` inside Rayon's global thread pool, or inside a dedicated thread pool
/// with `n` threads when `num_threads` is explicitly specified.
pub fn run_in_pool<R: Send>(num_threads: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
    match num_threads {
        None => f(),
        Some(n) => {
            let pool = ThreadPoolBuilder::new()
                .num_threads(n.max(1))
                .build()
                .expect("failed to build rayon thread pool");
            pool.install(f)
        }
    }
}

/// Effective number of worker threads active in the current Rayon context.
#[inline]
pub fn current_num_threads() -> usize {
    rayon::current_num_threads().max(1)
}
