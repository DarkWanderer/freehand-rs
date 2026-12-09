//! [`Model`] backed by the Claude Messages API over plain HTTP (there is no official Rust SDK).

use std::str::FromStr;
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::message::ContentBlock;
use crate::model::{Model, Request, Response, StopReason, Usage};

const API_VERSION: &str = "2026-10-21";
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl FromStr for Effort {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" => Self::Xhigh,
            "max" => Self::Max,
            _ => bail!("unknown effort `{s}` (low, medium, high, xhigh, max)"),
        })
    }
}

#[derive(Debug, Clone)]
pub enum Auth {
    ApiKey(String),
    Bearer(String),
    /// Fetch a short-lived token from `ant auth print-credentials` for every request.
    AntCli,
}

impl Auth {
    /// `ANTHROPIC_API_KEY`, then `ANTHROPIC_AUTH_TOKEN`, then the `ant` CLI's sign-in.
    pub fn from_env() -> Self {
        let var = |k| std::env::var(k).ok().filter(|v: &String| !v.is_empty());
        var("ANTHROPIC_API_KEY")
            .map(Self::ApiKey)
            .or_else(|| var("ANTHROPIC_AUTH_TOKEN").map(Self::Bearer))
            .unwrap_or(Self::AntCli)
    }

    async fn apply(&self, req: reqwest::RequestBuilder) -> anyhow::Result<reqwest::RequestBuilder> {
        Ok(match self {
            Self::ApiKey(k) => req.header("x-api-key", k),
            Self::Bearer(t) => req.bearer_auth(t),
            Self::AntCli => {
                let out = tokio::process::Command::new("ant")
                    .args(["auth", "print-credentials", "--access-token"])
                    .output()
                    .await
                    .context("no ANTHROPIC_API_KEY set and `ant` CLI not runnable; run `ant auth login` or set ANTHROPIC_API_KEY")?;
                if !out.status.success() {
                    bail!(
                        "`ant auth print-credentials` failed; run `ant auth login` or set ANTHROPIC_API_KEY"
                    );
                }
                req.bearer_auth(String::from_utf8_lossy(&out.stdout).trim())
            }
        })
    }
}

#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    pub base_url: String,
    pub model: String,
    pub max_tokens: u32,
    pub effort: Effort,
    /// Server-side refusal fallbacks (first-party API only).
    pub fallbacks: bool,
    pub max_retries: u32,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.anthropic.com".into(),
            model: "claude-opus-5-5".into(),
            max_tokens: 16_000,
            effort: Effort::High,
            fallbacks: true,
            max_retries: 4,
        }
    }
}

pub struct Anthropic {
    http: reqwest::Client,
    auth: Auth,
    config: AnthropicConfig,
}

#[derive(Deserialize)]
struct WireResponse {
    content: Vec<ContentBlock>,
    stop_reason: StopReason,
    #[serde(default)]
    stop_details: Option<Value>,
    #[serde(default)]
    usage: Usage,
}

impl Anthropic {
    pub fn new(auth: Auth, config: AnthropicConfig) -> anyhow::Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()
            .context("building HTTP client")?;
        Ok(Self { http, auth, config })
    }

    fn body(&self, request: &Request<'_>) -> Value {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| json!({"name": t.name, "description": t.description, "input_schema": t.input_schema, "strict": true}))
            .collect();
        let mut body = json!({
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": request.system,
            "messages": request.messages,
            "tools": tools,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.config.effort},
            // Automatic prompt caching: each turn re-reads the growing prefix from cache.
            "cache_control": {"type": "ephemeral"},
        });
        if self.config.fallbacks {
            body["fallbacks"] = json!("default");
        }
        body
    }

    async fn send(&self, body: &Value) -> Result<Response, Attempt> {
        let mut req = self
            .http
            .post(format!(
                "{}/v1/messages",
                self.config.base_url.trim_end_matches('/')
            ))
            .header("anthropic-version", API_VERSION)
            .json(body);
        if self.config.fallbacks {
            req = req.header("anthropic-beta", FALLBACK_BETA);
        }
        let req = self.auth.apply(req).await.map_err(Attempt::Fatal)?;
        let resp = req
            .send()
            .await
            .map_err(|e| Attempt::Retry(anyhow!(e).context("sending request"), None))?;
        let status = resp.status();
        if !status.is_success() {
            let retry_after = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok())
                .map(Duration::from_secs);
            let text = resp.text().await.unwrap_or_default();
            let err = anyhow!("Messages API returned {status}: {text}");
            let retryable = matches!(status.as_u16(), 408 | 409 | 429 | 500..=599);
            return Err(if retryable {
                Attempt::Retry(err, retry_after)
            } else {
                Attempt::Fatal(err)
            });
        }
        let wire: WireResponse = resp
            .json()
            .await
            .map_err(|e| Attempt::Retry(anyhow!(e).context("decoding response"), None))?;
        let refusal_category = (wire.stop_reason == StopReason::Refusal)
            .then(|| {
                wire.stop_details
                    .as_ref()?
                    .get("category")?
                    .as_str()
                    .map(str::to_owned)
            })
            .flatten();
        Ok(Response {
            content: wire.content,
            stop_reason: wire.stop_reason,
            refusal_category,
            usage: wire.usage,
        })
    }
}

enum Attempt {
    Retry(anyhow::Error, Option<Duration>),
    Fatal(anyhow::Error),
}

/// Exponential backoff from 500 ms, capped at 30 s.
fn backoff(attempt: u32) -> Duration {
    Duration::from_millis(500u64.saturating_mul(1 << attempt.min(6))).min(Duration::from_secs(30))
}

impl Model for Anthropic {
    async fn complete(&self, request: Request<'_>) -> anyhow::Result<Response> {
        let body = self.body(&request);
        let mut attempt = 0;
        loop {
            match self.send(&body).await {
                Ok(r) => return Ok(r),
                Err(Attempt::Fatal(e)) => return Err(e),
                Err(Attempt::Retry(e, _)) if attempt >= self.config.max_retries => return Err(e),
                Err(Attempt::Retry(e, after)) => {
                    let wait = after.unwrap_or_else(|| backoff(attempt));
                    tracing::warn!("{e:#}; retrying in {:.1}s", wait.as_secs_f64());
                    tokio::time::sleep(wait).await;
                    attempt += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{Message, Role};
    use crate::tool::ToolSpec;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn client(server: &MockServer, fallbacks: bool) -> anyhow::Result<Anthropic> {
        Anthropic::new(
            Auth::ApiKey("k".into()),
            AnthropicConfig {
                base_url: server.uri(),
                fallbacks,
                max_retries: 2,
                ..Default::default()
            },
        )
    }

    fn spec() -> Vec<ToolSpec> {
        vec![ToolSpec {
            name: "bash".into(),
            description: "d".into(),
            input_schema: json!({"type": "object"}),
        }]
    }

    fn user(text: &str) -> Vec<Message> {
        vec![Message {
            role: Role::User,
            content: vec![ContentBlock::text(text)],
        }]
    }

    #[tokio::test]
    async fn sends_expected_request_and_parses_reply() -> anyhow::Result<()> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "k"))
            .and(header("anthropic-version", API_VERSION))
            .and(header("anthropic-beta", FALLBACK_BETA))
            .and(body_partial_json(json!({
                "model": "claude-opus-5-5",
                "system": "sys",
                "fallbacks": "default",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "tools": [{"name": "bash", "strict": true}],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "s"},
                    {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}}
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 100}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let msgs = user("hi");
        let tools = spec();
        let r = client(&server, true)?
            .complete(Request {
                system: "sys",
                messages: &msgs,
                tools: &tools,
            })
            .await?;
        assert_eq!(r.stop_reason, StopReason::ToolUse);
        assert_eq!(r.usage.context_tokens(), 110);
        assert!(matches!(r.content[0], ContentBlock::Opaque(_)));
        Ok(())
    }

    #[tokio::test]
    async fn reads_refusal_category() -> anyhow::Result<()> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [], "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "category": "cyber"}, "usage": {}
            })))
            .mount(&server)
            .await;
        let msgs = user("x");
        let r = client(&server, false)?
            .complete(Request {
                system: "",
                messages: &msgs,
                tools: &[],
            })
            .await?;
        assert_eq!(r.stop_reason, StopReason::Refusal);
        assert_eq!(r.refusal_category.as_deref(), Some("cyber"));
        Ok(())
    }

    #[tokio::test]
    async fn retries_overload_then_succeeds() -> anyhow::Result<()> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(529).insert_header("retry-after", "0"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {}
            })))
            .mount(&server)
            .await;
        let msgs = user("x");
        let r = client(&server, false)?
            .complete(Request {
                system: "",
                messages: &msgs,
                tools: &[],
            })
            .await?;
        assert_eq!(r.stop_reason, StopReason::EndTurn);
        Ok(())
    }

    #[tokio::test]
    async fn does_not_retry_bad_request() -> anyhow::Result<()> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_string("bad"))
            .expect(1)
            .mount(&server)
            .await;
        let msgs = user("x");
        let err = client(&server, false)?
            .complete(Request {
                system: "",
                messages: &msgs,
                tools: &[],
            })
            .await
            .err()
            .context("expected an error")?;
        assert!(format!("{err}").contains("400"));
        Ok(())
    }

    #[test]
    fn omits_fallbacks_when_disabled() -> anyhow::Result<()> {
        let c = Anthropic::new(
            Auth::ApiKey("k".into()),
            AnthropicConfig {
                fallbacks: false,
                ..Default::default()
            },
        )?;
        let body = c.body(&Request {
            system: "",
            messages: &[],
            tools: &[],
        });
        assert!(body.get("fallbacks").is_none());
        Ok(())
    }

    #[test]
    fn backoff_grows_and_caps() {
        assert_eq!(backoff(0), Duration::from_millis(500));
        assert_eq!(backoff(1), Duration::from_secs(1));
        assert_eq!(backoff(20), Duration::from_secs(30));
    }

    #[test]
    fn parses_effort() {
        assert_eq!("xhigh".parse::<Effort>().ok(), Some(Effort::Xhigh));
        assert!("huge".parse::<Effort>().is_err());
    }
}
