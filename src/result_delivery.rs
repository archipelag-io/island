//! Acknowledged delivery of a container Job's results.
//!
//! The Island publishes results on core NATS (`host.<id>.result`) and the
//! Job's status on JetStream (`host.<id>.status`). Core NATS is at most once
//! and the two routes are independent, so without acknowledgements a result
//! could arrive after "succeeded", or not at all, while the Job still
//! succeeded.
//!
//! When the Coordinator asks for it (`result_ack` in the Job assignment),
//! every result message is a NATS request instead, and the Coordinator
//! replies once it has handled it:
//!
//! | Reply | Meaning | The Island |
//! |-------|---------|------------|
//! | `{"status":"stored"}` | the whole result is stored on the Job | goes on with the next result |
//! | `{"status":"received"}` | a part is held, the result is not whole yet | sends the next part |
//! | `{"status":"retry","error":...}` | the Coordinator is busy | sends the same message again later |
//! | `{"status":"refused","error":...}` | the result cannot be used | fails the Job with the error |
//!
//! A message without a reply in time (or with no Coordinator listening) is
//! sent again, with growing pauses, a few times. When the last part of a
//! result is answered `received`, the Coordinator lost earlier parts (it
//! restarted, or dropped them as stale), so the whole result is sent again.
//! Storing is idempotent on the Coordinator's side (per result `seq`, and
//! parts replace their earlier copies), so repeats are harmless.
//!
//! The Island reports "succeeded" only after every result was stored, and
//! says how many in the status (`results`), so the Coordinator knows
//! nothing is still on its way. If a result is never acknowledged, the Job
//! fails instead of succeeding without its result.

use anyhow::Result;
use serde::Deserialize;
use std::time::Duration;
use tracing::{debug, warn};

/// How hard the Island tries to get each result message acknowledged.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RetryPolicy {
    /// Attempts per message, the first one included
    pub attempts: u32,
    /// How long one attempt waits for the reply. Storing a 32 MB result
    /// takes the Coordinator a few seconds.
    pub timeout: Duration,
    /// Pause before the second attempt; it doubles for each further one
    pub backoff: Duration,
    /// How often a whole result is sent again because its parts were lost
    pub restarts: u32,
}

impl RetryPolicy {
    /// About a minute per message in all (15 s for each of 5 attempts, plus
    /// 1 + 2 + 4 + 8 s of pauses), so a Coordinator restart or blue-green
    /// switch is ridden out, and well within what the Job's lease allows
    /// (it is renewed while the Island waits).
    pub(crate) const DEFAULT: Self = Self {
        attempts: 5,
        timeout: Duration::from_secs(15),
        backoff: Duration::from_secs(1),
        restarts: 2,
    };
}

/// The Coordinator's reply to a result message.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub(crate) enum Ack {
    Stored,
    Received,
    Retry {
        #[serde(default)]
        error: Option<String>,
    },
    Refused {
        #[serde(default)]
        error: Option<String>,
    },
}

/// Why a result was not delivered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DeliveryError {
    /// The Coordinator refused the result, with its reason
    Refused(String),
    /// No acknowledgement after every attempt; the last problem
    Unacknowledged(String),
}

impl DeliveryError {
    /// The Job's error. A refusal the Coordinator already words as the
    /// Cargo's fault (`Cargo error: Result too large ...`) is kept as is,
    /// so it costs the Island no Karma.
    pub(crate) fn job_error(&self) -> String {
        match self {
            Self::Refused(reason) if reason.starts_with(crate::messages::CARGO_ERROR) => {
                reason.clone()
            }
            Self::Refused(reason) => format!("Result refused by the Coordinator: {}", reason),
            Self::Unacknowledged(last) => {
                format!("{}: {}", crate::messages::RESULT_NOT_ACKNOWLEDGED, last)
            }
        }
    }
}

/// Sends one request and returns the reply's payload.
pub(crate) trait ResultTransport {
    async fn request(&self, payload: Vec<u8>, timeout: Duration) -> Result<Vec<u8>>;
}

/// Send the messages of one result (one whole message, or its parts in
/// order) until the Coordinator says the result is stored.
pub(crate) async fn deliver<T: ResultTransport>(
    transport: &T,
    messages: &[Vec<u8>],
    policy: RetryPolicy,
) -> std::result::Result<(), DeliveryError> {
    let mut restarts = 0;
    'result: loop {
        for (index, message) in messages.iter().enumerate() {
            match send(transport, message, policy).await? {
                Ack::Stored => return Ok(()),
                Ack::Received if index + 1 < messages.len() => {}
                // The last part did not complete the result: earlier parts
                // were lost on the Coordinator's side
                Ack::Received => {
                    restarts += 1;
                    if restarts > policy.restarts {
                        return Err(DeliveryError::Unacknowledged(format!(
                            "the result's parts did not reach the Coordinator after {} tries",
                            restarts
                        )));
                    }
                    warn!(
                        "The Coordinator is missing parts of a result; sending all {} again",
                        messages.len()
                    );
                    continue 'result;
                }
                Ack::Refused { error } => {
                    return Err(DeliveryError::Refused(
                        error.unwrap_or_else(|| "no reason given".to_string()),
                    ))
                }
                Ack::Retry { .. } => unreachable!("send() retries these"),
            }
        }
        // No messages at all: nothing to store
        return Ok(());
    }
}

/// One message, sent until it gets a reply other than `retry`.
async fn send<T: ResultTransport>(
    transport: &T,
    message: &[u8],
    policy: RetryPolicy,
) -> std::result::Result<Ack, DeliveryError> {
    let mut pause = policy.backoff;
    let mut last = String::from("no attempt made");
    for attempt in 1..=policy.attempts.max(1) {
        if attempt > 1 {
            tokio::time::sleep(pause).await;
            pause = pause.saturating_mul(2);
        }
        match transport.request(message.to_vec(), policy.timeout).await {
            Ok(reply) => match serde_json::from_slice::<Ack>(&reply) {
                Ok(Ack::Retry { error }) => {
                    last = error.unwrap_or_else(|| "the Coordinator was busy".to_string());
                    debug!("Result attempt {} deferred: {}", attempt, last);
                }
                Ok(ack) => return Ok(ack),
                Err(e) => {
                    last = format!("unreadable acknowledgement: {}", e);
                    warn!("Result attempt {}: {}", attempt, last);
                }
            },
            Err(e) => {
                last = format!("{:#}", e);
                warn!("Result attempt {} not acknowledged: {}", attempt, last);
            }
        }
    }
    Err(DeliveryError::Unacknowledged(format!(
        "{} attempts, last: {}",
        policy.attempts.max(1),
        last
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// Answers requests from a script and records what was sent.
    struct Scripted {
        replies: Mutex<VecDeque<Result<&'static str, &'static str>>>,
        sent: Mutex<Vec<Vec<u8>>>,
    }

    impl Scripted {
        fn new(replies: Vec<Result<&'static str, &'static str>>) -> Self {
            Self {
                replies: Mutex::new(replies.into()),
                sent: Mutex::new(Vec::new()),
            }
        }

        fn sent(&self) -> Vec<String> {
            self.sent
                .lock()
                .unwrap()
                .iter()
                .map(|m| String::from_utf8(m.clone()).unwrap())
                .collect()
        }
    }

    impl ResultTransport for Scripted {
        async fn request(&self, payload: Vec<u8>, _timeout: Duration) -> Result<Vec<u8>> {
            self.sent.lock().unwrap().push(payload);
            match self.replies.lock().unwrap().pop_front() {
                Some(Ok(reply)) => Ok(reply.as_bytes().to_vec()),
                Some(Err(e)) => Err(anyhow::anyhow!(e)),
                None => Err(anyhow::anyhow!("request timed out")),
            }
        }
    }

    const FAST: RetryPolicy = RetryPolicy {
        attempts: 3,
        timeout: Duration::from_millis(10),
        backoff: Duration::ZERO,
        restarts: 1,
    };

    const STORED: &str = r#"{"status":"stored"}"#;
    const RECEIVED: &str = r#"{"status":"received"}"#;

    fn messages(n: usize) -> Vec<Vec<u8>> {
        (0..n).map(|i| format!("m{}", i).into_bytes()).collect()
    }

    #[tokio::test]
    async fn a_whole_result_is_stored() {
        let t = Scripted::new(vec![Ok(STORED)]);
        assert_eq!(deliver(&t, &messages(1), FAST).await, Ok(()));
        assert_eq!(t.sent(), ["m0"]);
    }

    #[tokio::test]
    async fn parts_go_in_order_until_stored() {
        let t = Scripted::new(vec![Ok(RECEIVED), Ok(RECEIVED), Ok(STORED)]);
        assert_eq!(deliver(&t, &messages(3), FAST).await, Ok(()));
        assert_eq!(t.sent(), ["m0", "m1", "m2"]);
    }

    #[tokio::test]
    async fn an_unanswered_message_is_sent_again() {
        let t = Scripted::new(vec![
            Ok(RECEIVED),
            Err("no responders"),
            Err("request timed out"),
            Ok(STORED),
        ]);
        assert_eq!(deliver(&t, &messages(2), FAST).await, Ok(()));
        assert_eq!(t.sent(), ["m0", "m1", "m1", "m1"]);
    }

    #[tokio::test]
    async fn a_busy_coordinator_is_asked_again() {
        let t = Scripted::new(vec![
            Ok(r#"{"status":"retry","error":"Too many pending results"}"#),
            Ok(STORED),
        ]);
        assert_eq!(deliver(&t, &messages(1), FAST).await, Ok(()));
        assert_eq!(t.sent(), ["m0", "m0"]);
    }

    #[tokio::test]
    async fn no_acknowledgement_fails_after_every_attempt() {
        let t = Scripted::new(vec![]);
        let err = deliver(&t, &messages(1), FAST).await.unwrap_err();
        assert_eq!(t.sent().len(), 3);
        match &err {
            DeliveryError::Unacknowledged(last) => assert!(last.contains("timed out"), "{last}"),
            other => panic!("unexpected {:?}", other),
        }
        assert!(err
            .job_error()
            .starts_with(crate::messages::RESULT_NOT_ACKNOWLEDGED));
    }

    #[tokio::test]
    async fn lost_parts_send_the_whole_result_again() {
        // The last part does not complete the result: parts 0 and 1 were lost
        let t = Scripted::new(vec![
            Ok(RECEIVED),
            Ok(RECEIVED),
            Ok(RECEIVED),
            Ok(RECEIVED),
            Ok(RECEIVED),
            Ok(STORED),
        ]);
        assert_eq!(deliver(&t, &messages(3), FAST).await, Ok(()));
        assert_eq!(t.sent(), ["m0", "m1", "m2", "m0", "m1", "m2"]);
    }

    #[tokio::test]
    async fn parts_lost_again_and_again_give_up() {
        let t = Scripted::new(vec![Ok(RECEIVED); 10]);
        let err = deliver(&t, &messages(2), FAST).await.unwrap_err();
        assert!(matches!(err, DeliveryError::Unacknowledged(_)));
        // The first try and one restart
        assert_eq!(t.sent().len(), 4);
    }

    #[tokio::test]
    async fn a_refusal_stops_delivery() {
        let t = Scripted::new(vec![Ok(
            r#"{"status":"refused","error":"Job is not assigned to this Island"}"#,
        )]);
        let err = deliver(&t, &messages(3), FAST).await.unwrap_err();
        assert_eq!(
            err,
            DeliveryError::Refused("Job is not assigned to this Island".to_string())
        );
        assert_eq!(t.sent(), ["m0"]);
        assert_eq!(
            err.job_error(),
            "Result refused by the Coordinator: Job is not assigned to this Island"
        );
    }

    #[tokio::test]
    async fn a_cargo_error_refusal_is_kept_as_is() {
        let t = Scripted::new(vec![Ok(
            r#"{"status":"refused","error":"Cargo error: Result too large: too many results"}"#,
        )]);
        let err = deliver(&t, &messages(1), FAST).await.unwrap_err();
        assert_eq!(
            err.job_error(),
            "Cargo error: Result too large: too many results"
        );
    }

    #[tokio::test]
    async fn an_unreadable_reply_counts_as_no_reply() {
        let t = Scripted::new(vec![Ok("ok"), Ok(STORED)]);
        assert_eq!(deliver(&t, &messages(1), FAST).await, Ok(()));
        assert_eq!(t.sent().len(), 2);
    }

    #[test]
    fn replies_parse() {
        assert_eq!(serde_json::from_str::<Ack>(STORED).unwrap(), Ack::Stored);
        assert_eq!(
            serde_json::from_str::<Ack>(r#"{"status":"refused"}"#).unwrap(),
            Ack::Refused { error: None }
        );
    }
}
