//! What a running Job is doing, and when it last got further.
//!
//! The Island sends this with every lease renewal, so the Coordinator can tell
//! a slow Job from one that hangs before its first output, and fail the latter
//! without waiting for the maximum run time.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

/// What a Job is doing
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Stage {
    /// Getting its model. Downloads have their own limit for missing data.
    Downloading = 1,
    /// Loading the model into memory
    Loading = 2,
    /// Reading the prompt or producing output
    Generating = 3,
}

impl Stage {
    fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Downloading),
            2 => Some(Self::Loading),
            3 => Some(Self::Generating),
            _ => None,
        }
    }

    /// The name the Coordinator knows
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Downloading => "downloading",
            Self::Loading => "loading",
            Self::Generating => "generating",
        }
    }
}

/// Shared by the thread that runs a Job and the task that renews its lease
#[derive(Debug)]
pub struct JobActivity {
    start: Instant,
    stage: AtomicU8,
    /// Milliseconds from `start` to the last progress
    last_ms: AtomicU64,
}

impl Default for JobActivity {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            stage: AtomicU8::new(0),
            last_ms: AtomicU64::new(0),
        }
    }
}

impl JobActivity {
    /// The Job got further in `stage`
    pub fn advance(&self, stage: Stage) {
        self.last_ms
            .store(self.start.elapsed().as_millis() as u64, Ordering::Release);
        self.stage.store(stage as u8, Ordering::Release);
    }

    /// Stop reporting, e.g. while the result waits for the Coordinator
    pub fn clear(&self) {
        self.stage.store(0, Ordering::Release);
    }

    /// The stage and the seconds since the last progress in it. No stage for
    /// a Job that does not report, and no seconds while it downloads.
    pub fn report(&self) -> (Option<Stage>, Option<u64>) {
        let stage = Stage::from_u8(self.stage.load(Ordering::Acquire));
        let idle = match stage {
            Some(Stage::Loading | Stage::Generating) => {
                let now = self.start.elapsed().as_millis() as u64;
                Some(now.saturating_sub(self.last_ms.load(Ordering::Acquire)) / 1000)
            }
            _ => None,
        };
        (stage, idle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_reports_its_stage_and_the_time_since_its_last_progress() {
        let mut progress = JobActivity::default();
        assert_eq!(progress.report(), (None, None));

        progress.advance(Stage::Downloading);
        assert_eq!(progress.report(), (Some(Stage::Downloading), None));

        progress.advance(Stage::Loading);
        assert_eq!(progress.report(), (Some(Stage::Loading), Some(0)));

        // As if the Job had started, and last got further, 90 seconds ago
        let Some(start) = progress
            .start
            .checked_sub(std::time::Duration::from_secs(90))
        else {
            return; // The computer started less than 90 seconds ago
        };
        progress.start = start;
        progress.last_ms = AtomicU64::new(0);
        assert_eq!(progress.report(), (Some(Stage::Loading), Some(90)));

        progress.advance(Stage::Generating);
        assert_eq!(progress.report(), (Some(Stage::Generating), Some(0)));

        progress.clear();
        assert_eq!(progress.report(), (None, None));
    }
}
