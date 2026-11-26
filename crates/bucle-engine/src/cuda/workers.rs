//! A caller-participating pool for the short CPU expert projection passes.

use std::{
    cell::Cell,
    hint::spin_loop,
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::{
        Condvar, Mutex, Once, PoisonError,
        atomic::{
            AtomicPtr, AtomicUsize,
            Ordering::{Acquire, Relaxed, Release, SeqCst},
        },
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Error, Result, anyhow, ensure};

const IDLE_SPIN: Duration = Duration::from_millis(1);

type Task<'a> = dyn Fn(usize) -> Result<()> + Sync + 'a;

thread_local! {
    static IN_TASK: Cell<bool> = const { Cell::new(false) };
}

static POOL: Pool = Pool {
    start: Once::new(),
    one: Mutex::new(()),
    posted: AtomicUsize::new(0),
    sleeping: Mutex::new(()),
    wake: Condvar::new(),
    current: AtomicPtr::new(ptr::null_mut()),
    active: AtomicUsize::new(0),
};

struct Pool {
    start: Once,
    one: Mutex<()>,
    posted: AtomicUsize,
    sleeping: Mutex<()>,
    wake: Condvar,
    current: AtomicPtr<Batch<'static>>,
    active: AtomicUsize,
}

struct Batch<'a> {
    task: &'a Task<'a>,
    n: usize,
    next: AtomicUsize,
    error: Mutex<Option<Error>>,
}

impl Batch<'_> {
    fn claim(&self) -> Option<usize> {
        let mut next = self.next.load(Relaxed);
        while next < self.n {
            match self
                .next
                .compare_exchange_weak(next, next + 1, Relaxed, Relaxed)
            {
                Ok(index) => return Some(index),
                Err(observed) => next = observed,
            }
        }
        None
    }

    fn drain(&self) -> bool {
        let mut ran = false;
        while let Some(index) = self.claim() {
            ran = true;
            invoke(self.task, index, |error| {
                let mut first = self.error.lock().unwrap_or_else(PoisonError::into_inner);
                if first.is_none() {
                    *first = Some(error);
                }
            });
        }
        ran
    }
}

/// Stops new readers from joining before waiting for existing readers to leave.
/// This also runs if the caller unwinds, before the borrowed batch is dropped.
struct Posted<'a>(&'a Pool);

impl Drop for Posted<'_> {
    fn drop(&mut self) {
        self.0.current.store(ptr::null_mut(), SeqCst);
        while self.0.active.load(SeqCst) != 0 {
            spin_loop();
        }
    }
}

struct Active<'a>(&'a AtomicUsize);

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

impl Pool {
    fn worker(&self) {
        let mut seen = 0;
        let mut idle_since = Instant::now();
        let mut spins = 0;
        loop {
            let now = self.posted.load(Acquire);
            if seen != now {
                seen = now;
                if self.try_drain() {
                    idle_since = Instant::now();
                    spins = 0;
                }
            }

            spin_loop();
            spins += 1;
            if spins == 32 {
                spins = 0;
                if idle_since.elapsed() >= IDLE_SPIN {
                    let guard = self.sleeping.lock().unwrap_or_else(PoisonError::into_inner);
                    drop(
                        self.wake
                            .wait_while(guard, |_| self.posted.load(Acquire) == seen)
                            .unwrap_or_else(PoisonError::into_inner),
                    );
                    idle_since = Instant::now();
                }
            }
        }
    }

    fn try_drain(&self) -> bool {
        if self.current.load(Relaxed).is_null() {
            return false;
        }
        self.active.fetch_add(1, SeqCst);
        let _active = Active(&self.active);
        let batch = self.current.load(SeqCst);
        // SAFETY: The active increment precedes the pointer load in the SeqCst
        // order. Either we see null (or a newer batch), or the publisher sees us
        // as active after clearing the pointer and waits before dropping the
        // batch. The guard stays active for the entire use of the borrowed task.
        unsafe { batch.as_ref() }.is_some_and(Batch::drain)
    }

    fn post(&self) {
        let _guard = self.sleeping.lock().unwrap_or_else(PoisonError::into_inner);
        self.posted.fetch_add(1, Release);
        self.wake.notify_all();
    }
}

fn invoke(task: &Task<'_>, index: usize, mut report: impl FnMut(Error)) {
    IN_TASK.with(|in_task| {
        let was_in_task = in_task.replace(true);
        // Keep error reporting inside the catch too: a discarded error can
        // contain a user-defined destructor.
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
            if let Err(error) = task(index) {
                report(error);
            }
        })) {
            let message = match payload.downcast::<String>() {
                Ok(message) => *message,
                Err(payload) => match payload.downcast::<&'static str>() {
                    Ok(message) => (*message).to_owned(),
                    Err(payload) => {
                        // Dropping an arbitrary panic payload could panic again.
                        std::mem::forget(payload);
                        "non-string panic payload".to_owned()
                    }
                },
            };
            report(anyhow!("CPU expert task {index} panicked: {message}"));
        }
        in_task.set(was_in_task);
    });
}

/// Runs every task and returns the first error reported, after all tasks finish.
pub(super) fn run(n: usize, task: &Task<'_>) -> Result<()> {
    if n <= 1 || IN_TASK.get() {
        let mut first = None;
        for index in 0..n {
            invoke(task, index, |error| {
                if first.is_none() {
                    first = Some(error);
                }
            });
        }
        return first.map_or(Ok(()), Err);
    }

    let _one = POOL.one.lock().unwrap_or_else(PoisonError::into_inner);
    POOL.start.call_once(|| {
        let n = thread::available_parallelism().map_or(1, |n| n.get());
        for _ in 1..n {
            // If the OS refuses more threads, the caller and any workers that
            // have already started can still execute every batch.
            if thread::Builder::new().spawn(|| POOL.worker()).is_err() {
                break;
            }
        }
    });
    let batch = Batch {
        task,
        n,
        next: AtomicUsize::new(0),
        error: Mutex::new(None),
    };
    // Erase the lifetime only in the raw pointer. The posted guard clears the
    // pointer and waits for every reader before the borrowed batch can go away.
    let posted = Posted(&POOL);
    POOL.current
        .store(ptr::from_ref(&batch).cast_mut().cast(), SeqCst);
    POOL.post();
    batch.drain();
    drop(posted);
    batch
        .error
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
        .map_or(Ok(()), Err)
}

struct Chunks<'a, T> {
    data: *mut T,
    chunk: usize,
    borrow: PhantomData<&'a mut [T]>,
}

// SAFETY: Sending an individual mutable chunk to a worker only requires T: Send.
// The pointer is shared, but dereferencing it requires the unique, in-bounds
// index guaranteed by run.
unsafe impl<T: Send> Sync for Chunks<'_, T> {}

impl<'a, T> Chunks<'a, T> {
    fn new(data: &'a mut [T], chunk: usize) -> Self {
        Self {
            data: data.as_mut_ptr(),
            chunk,
            borrow: PhantomData,
        }
    }

    /// The index must be in bounds and not used by any other concurrent call.
    unsafe fn apply(
        &self,
        index: usize,
        task: &impl Fn(usize, &mut [T]) -> Result<()>,
    ) -> Result<()> {
        // SAFETY: The caller guarantees this index denotes a complete, disjoint
        // chunk. The original mutable slice remains borrowed during the call.
        let chunk = unsafe {
            std::slice::from_raw_parts_mut(self.data.add(index * self.chunk), self.chunk)
        };
        task(index, chunk)
    }
}

/// Gives each task one full chunk; the remainder is left alone.
pub(super) fn for_each_chunk<T: Send>(
    data: &mut [T],
    chunk: usize,
    task: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    ensure!(chunk != 0, "CPU expert chunk size must be nonzero");
    let n = data.len() / chunk;
    let chunks = Chunks::new(data, chunk);
    run(n, &|index| {
        // SAFETY: run calls this once per index below n and joins all calls
        // before returning. The original &mut slice is not used in between.
        unsafe { chunks.apply(index, &task) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_index_runs_once() -> Result<()> {
        for n in [0, 1, 2, 256] {
            let visits: Vec<_> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            run(n, &|index| {
                visits[index].fetch_add(1, Relaxed);
                Ok(())
            })?;
            assert!(visits.iter().all(|visits| visits.load(Relaxed) == 1));
        }
        Ok(())
    }

    #[test]
    fn propagates_error_after_all_tasks_finish() {
        let finished = AtomicUsize::new(0);
        let error = run(32, &|index| {
            if index == 0 {
                return Err(anyhow!("test error"));
            }
            finished.fetch_add(1, Relaxed);
            Ok(())
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "test error");
        assert_eq!(finished.load(Relaxed), 31);
    }

    #[test]
    fn nested_run_uses_the_same_thread() -> Result<()> {
        run(32, &|_| {
            let current = thread::current().id();
            run(8, &|_| {
                ensure!(
                    thread::current().id() == current,
                    "nested run moved threads"
                );
                Ok(())
            })
        })
    }

    #[test]
    fn returns_error_on_panic_and_can_run_again() -> Result<()> {
        for n in [1, 32] {
            let error = run(n, &|index| {
                assert_ne!(index, 0, "test panic");
                Ok(())
            })
            .unwrap_err();
            assert!(error.to_string().contains("test panic"));
        }
        run(32, &|_| Ok(()))
    }

    #[test]
    fn covers_exact_chunks_without_touching_remainder() -> Result<()> {
        let mut data = [0; 13];
        for_each_chunk(&mut data, 3, |index, chunk| {
            chunk.fill(index + 1);
            Ok(())
        })?;
        assert_eq!(data, [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 0]);
        assert!(for_each_chunk(&mut data, 0, |_, _| Ok(())).is_err());
        Ok(())
    }
}
