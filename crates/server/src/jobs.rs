//! A job queue kept as the `jobs` table in the game database. Each kind of job has its
//! own worker thread, so a long tournament never holds up a game analysis. Jobs survive
//! restarts: one left running goes back on the queue.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::api::AppState;
use crate::db::Job;

/// How long an idle worker sleeps before checking the table again, in case a job was
/// queued without a notification (for example by another process).
const IDLE_POLL: Duration = Duration::from_secs(5);

/// Job kinds, each with a worker of its own.
pub(crate) const ANALYSIS: &str = "analysis";
pub(crate) const TOURNAMENT: &str = "tournament";

/// Wakes the workers when a job is queued.
#[derive(Clone, Default)]
pub(crate) struct JobSignal(Arc<(Mutex<u64>, Condvar)>);

impl JobSignal {
    pub fn notify(&self) {
        let (generation, condvar) = &*self.0;
        *generation.lock().expect("job signal poisoned") += 1;
        condvar.notify_all();
    }

    fn wait(&self, timeout: Duration) {
        let (generation, condvar) = &*self.0;
        let guard = generation.lock().expect("job signal poisoned");
        let seen = *guard;
        let _guard = condvar
            .wait_timeout_while(guard, timeout, |current| *current == seen)
            .expect("job signal poisoned");
    }
}

/// Starts the thread that runs queued jobs of `kind` for as long as the process lives.
///
/// # Panics
///
/// Panics if the operating system cannot start a thread.
pub fn spawn_worker(state: AppState, kind: &'static str) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name(format!("jobs-{kind}"))
        .spawn(move || {
            loop {
                while run_next(&state, kind) {}
                state.jobs.wait(IDLE_POLL);
            }
        })
        .expect("start a job worker")
}

/// Claims and runs the oldest queued job of `kind`. Returns whether there was one.
pub(crate) fn run_next(state: &AppState, kind: &str) -> bool {
    let job = match state.database.claim_next_job(kind) {
        Ok(Some(job)) => job,
        Ok(None) => return false,
        Err(error) => {
            tracing::error!(%error, "could not claim a job");
            return false;
        }
    };
    tracing::info!(job = job.id, kind = %job.kind, "job started");
    let outcome = catch_unwind(AssertUnwindSafe(|| run(state, &job)))
        .unwrap_or_else(|_| Err("the job panicked".to_owned()));
    let recorded = match outcome {
        Ok(result) => state.database.finish_job(job.id, &result),
        Err(error) => {
            tracing::warn!(job = job.id, %error, "job failed");
            state.database.fail_job(job.id, &error).map_err(Into::into)
        }
    };
    if let Err(error) = recorded {
        tracing::error!(job = job.id, %error, "could not record the job's outcome");
    } else {
        tracing::info!(job = job.id, "job finished");
    }
    true
}

fn run(state: &AppState, job: &Job) -> Result<serde_json::Value, String> {
    match job.kind.as_str() {
        ANALYSIS => crate::analysis::run_job(state, job),
        TOURNAMENT => crate::tournament::run_job(state, job),
        other => Err(format!("unknown job kind {other}")),
    }
}

/// Starts the thread that queues the nightly bot tournament at `hour` (UTC) every day.
/// A night is skipped while the previous tournament is still queued or running.
///
/// # Panics
///
/// Panics if the operating system cannot start a thread.
pub fn spawn_tournament_scheduler(state: AppState, hour: u64) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("tournament-scheduler".to_owned())
        .spawn(move || {
            loop {
                let now = unix_now();
                let next = next_run(now, hour);
                tracing::info!(in_seconds = next - now, "next bot tournament scheduled");
                // Sleep in short steps so a clock change can't strand the scheduler.
                while unix_now() < next {
                    std::thread::sleep(Duration::from_secs((next - unix_now()).min(300)));
                }
                match crate::tournament::enqueue(&state, next / 86_400, None) {
                    Ok(true) => tracing::info!("nightly bot tournament queued"),
                    Ok(false) => tracing::info!("previous tournament still running; skipped"),
                    Err(error) => tracing::error!(%error, "could not queue the tournament"),
                }
            }
        })
        .expect("start the tournament scheduler")
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after Unix epoch")
        .as_secs()
}

/// The next time of day `hour`:00 UTC strictly after `now`, in Unix seconds.
pub(crate) fn next_run(now: u64, hour: u64) -> u64 {
    let today = now / 86_400 * 86_400 + hour * 3600;
    if today > now { today } else { today + 86_400 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_next_run_is_the_coming_hour_today_or_tomorrow() {
        let midnight = 20_000 * 86_400;
        assert_eq!(next_run(midnight, 4), midnight + 4 * 3600);
        assert_eq!(
            next_run(midnight + 4 * 3600, 4),
            midnight + 86_400 + 4 * 3600
        );
        assert_eq!(
            next_run(midnight + 5 * 3600, 4),
            midnight + 86_400 + 4 * 3600
        );
    }
}
