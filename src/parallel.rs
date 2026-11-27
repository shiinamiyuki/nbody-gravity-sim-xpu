use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::{ThreadPool, ThreadPoolBuilder};

fn pool_cache() -> &'static Mutex<HashMap<usize, Arc<ThreadPool>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Execute `f` inside Rayon's global thread pool, or inside a cached dedicated thread pool
/// with `n` threads when `num_threads` is explicitly specified.
pub fn run_in_pool<R: Send>(num_threads: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
    match num_threads {
        None => f(),
        Some(n) => {
            let n = n.max(1);
            let pool = {
                let mut guard = pool_cache().lock().expect("thread pool cache poisoned");
                guard
                    .entry(n)
                    .or_insert_with(|| {
                        Arc::new(
                            ThreadPoolBuilder::new()
                                .num_threads(n)
                                .build()
                                .expect("failed to build rayon thread pool"),
                        )
                    })
                    .clone()
            };
            pool.install(f)
        }
    }
}

/// Effective number of worker threads active in the current Rayon context.
#[inline]
pub fn current_num_threads() -> usize {
    rayon::current_num_threads().max(1)
}
