//! Per-Island NATS login (Coordinator docs: per-island-credentials.md).
//!
//! The Island asks the Coordinator for its own token over HTTPS
//! (`POST <api_url>/api/v1/islands`), keeps it in `~/.island/state.json`, and
//! connects to NATS with it instead of the shared password. While the
//! Coordinator has the feature off (`404`), or cannot issue a token, the Island
//! keeps using the credentials in `nats_url`.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// What the Island needs to connect to NATS with its own login.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IslandLogin {
    /// `<island id>.<token>`, sent as the NATS connect token.
    pub nats_token: String,
    /// The only reply-subject prefix this Island may listen on.
    pub inbox_prefix: String,
}

impl IslandLogin {
    pub fn new(host_id: &str, token: &str) -> Self {
        Self {
            nats_token: format!("{host_id}.{token}"),
            inbox_prefix: inbox_prefix(host_id),
        }
    }
}

pub fn inbox_prefix(host_id: &str) -> String {
    format!("_INBOX.{host_id}")
}

/// The code an Island shows while its own login is unconfirmed. Its owner
/// enters the code at `url`; until then the login gets only the
/// permissions of an Island waiting for approval.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Confirmation {
    pub code: String,
    pub url: String,
}

/// The Coordinator's answer to a token request.
#[derive(Debug, PartialEq, Eq)]
pub enum TokenReply {
    /// A new token (store it; it is shown once), and the code to confirm it
    /// when the Coordinator wants the owner to confirm it.
    Issued {
        token: String,
        confirmation: Option<Confirmation>,
    },
    /// The Coordinator does not issue tokens (feature off, or an older Coordinator).
    NotOffered,
    /// The id already has a token and this request did not carry the latest one.
    AlreadyRegistered,
    /// The Island is suspended or rejected.
    Suspended,
    /// Anything else (rate limit, server error, bad answer): try again later.
    Failed(String),
}

#[derive(Serialize)]
struct TokenRequest<'a> {
    id: &'a str,
    version: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    current_token: Option<&'a str>,
}

#[derive(Deserialize)]
struct TokenResponse {
    token: String,
    #[serde(default)]
    confirm_code: Option<String>,
    #[serde(default)]
    confirm_url: Option<String>,
}

/// The Coordinator API to ask for a token: `api_url` from the config, or the
/// public Coordinator when the Island uses the public NATS server.
pub fn api_url_for(api_url: Option<&str>, nats_url: &str) -> Option<String> {
    if let Some(url) = api_url.filter(|u| !u.trim().is_empty()) {
        return Some(url.trim_end_matches('/').to_string());
    }
    if nats_url.contains("sail.archipelag.io") {
        return Some("https://app.archipelag.io".to_string());
    }
    None
}

/// Ask the Coordinator for a token. `current_token` is the latest token this
/// Island holds, when it has one (needed to get a new one).
pub async fn request_token(
    api_url: &str,
    host_id: &str,
    current_token: Option<&str>,
) -> Result<TokenReply> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .user_agent(concat!("island/", env!("CARGO_PKG_VERSION")))
        .build()
        .context("Failed to build HTTP client")?;

    let body = TokenRequest {
        id: host_id,
        version: env!("CARGO_PKG_VERSION"),
        current_token,
    };

    let response = match client
        .post(format!("{api_url}/api/v1/islands"))
        .json(&body)
        .send()
        .await
    {
        Ok(response) => response,
        Err(e) => return Ok(TokenReply::Failed(e.to_string())),
    };

    let status = response.status().as_u16();
    let text = response.text().await.unwrap_or_default();
    Ok(classify(status, &text))
}

fn classify(status: u16, body: &str) -> TokenReply {
    match status {
        200 | 201 => match serde_json::from_str::<TokenResponse>(body) {
            Ok(r) if !r.token.is_empty() && !r.token.contains('.') => TokenReply::Issued {
                confirmation: r
                    .confirm_code
                    .filter(|c| !c.is_empty())
                    .map(|code| Confirmation {
                        code,
                        url: r
                            .confirm_url
                            .unwrap_or_else(|| "https://app.archipelag.io/pair".to_string()),
                    }),
                token: r.token,
            },
            _ => TokenReply::Failed("unexpected answer from the Coordinator".to_string()),
        },
        404 | 405 => TokenReply::NotOffered,
        409 => TokenReply::AlreadyRegistered,
        403 => TokenReply::Suspended,
        other => TokenReply::Failed(format!("HTTP {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn login_uses_id_dot_token_and_own_inbox() {
        let login = IslandLogin::new("abc", "tok");
        assert_eq!(login.nats_token, "abc.tok");
        assert_eq!(login.inbox_prefix, "_INBOX.abc");
    }

    #[test]
    fn replies_are_classified() {
        assert_eq!(
            classify(201, r#"{"token":"t0k","island_id":"x"}"#),
            TokenReply::Issued {
                token: "t0k".into(),
                confirmation: None
            }
        );
        assert_eq!(
            classify(200, r#"{"token":"new"}"#),
            TokenReply::Issued {
                token: "new".into(),
                confirmation: None
            }
        );
        assert_eq!(
            classify(
                201,
                r#"{"token":"t","status":"claimed","confirm_code":"ABCD2345","confirm_url":"https://x.test/pair"}"#
            ),
            TokenReply::Issued {
                token: "t".into(),
                confirmation: Some(Confirmation {
                    code: "ABCD2345".into(),
                    url: "https://x.test/pair".into()
                })
            }
        );
        assert!(matches!(
            classify(201, r#"{"token":"a.b"}"#),
            TokenReply::Failed(_)
        ));
        assert!(matches!(classify(201, "nope"), TokenReply::Failed(_)));
        assert_eq!(classify(404, ""), TokenReply::NotOffered);
        assert_eq!(classify(409, ""), TokenReply::AlreadyRegistered);
        assert_eq!(classify(403, ""), TokenReply::Suspended);
        assert!(matches!(classify(429, ""), TokenReply::Failed(_)));
    }

    #[test]
    fn api_url_comes_from_config_or_the_public_server() {
        assert_eq!(
            api_url_for(Some("https://x.test/"), "nats://localhost:4222").as_deref(),
            Some("https://x.test")
        );
        assert_eq!(
            api_url_for(None, "tls://island:pw@sail.archipelag.io:4222").as_deref(),
            Some("https://app.archipelag.io")
        );
        assert_eq!(api_url_for(None, "nats://localhost:4222"), None);
        assert_eq!(api_url_for(Some(""), "nats://localhost:4222"), None);
    }
}
