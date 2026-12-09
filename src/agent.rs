//! The loop: send the transcript, run the tools the model calls, append the results, repeat
//! until the model replies without a tool call.

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::message::{ContentBlock, Message, Transcript};
use crate::model::{Model, Request, StopReason, Usage};
use crate::tool::{ToolOutput, Toolbox};

#[derive(Debug, Clone, Default)]
pub struct AgentConfig {
    /// Model calls allowed per [`Agent::submit`]; `None` is unlimited.
    pub max_turns: Option<NonZeroUsize>,
    /// Append a meter (turn, context size, elapsed time) after each round of tool results,
    /// so the model can budget its own context.
    pub status_line: bool,
}

/// How a [`Agent::submit`] ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The model replied without calling a tool; this is its reply.
    Done(String),
    Refused {
        category: Option<String>,
    },
    TurnLimit,
    /// The reply hit `max_tokens` without a tool call to run.
    OutputLimit(String),
}

/// What the loop reports while it runs.
#[derive(Debug)]
pub enum Event<'a> {
    Text(&'a str),
    ToolCall {
        name: &'a str,
        input: &'a Value,
    },
    ToolResult {
        output: &'a ToolOutput,
    },
    TurnEnd {
        turn: usize,
        usage: &'a Usage,
        transcript: &'a Transcript,
    },
}

pub struct Agent<M> {
    model: M,
    tools: Toolbox,
    system: String,
    transcript: Transcript,
    config: AgentConfig,
    started: Instant,
    usage: Usage,
}

impl<M: Model> Agent<M> {
    pub fn new(model: M, tools: Toolbox, system: impl Into<String>, config: AgentConfig) -> Self {
        Self {
            model,
            tools,
            system: system.into(),
            transcript: Transcript::default(),
            config,
            started: Instant::now(),
            usage: Usage::default(),
        }
    }

    /// Continue an earlier conversation.
    pub fn with_transcript(mut self, transcript: Transcript) -> Self {
        self.transcript = transcript;
        self
    }

    pub fn transcript(&self) -> &Transcript {
        &self.transcript
    }

    /// Token totals over every model call so far.
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// Runs one user message to completion. Dropping the future cancels the turn; the
    /// transcript stays valid (unanswered tool calls are closed on the next message).
    pub async fn submit(
        &mut self,
        text: &str,
        observe: &mut (dyn FnMut(Event<'_>) + Send),
    ) -> anyhow::Result<Outcome> {
        self.transcript.push_user(vec![ContentBlock::text(text)]);
        let mut turn = 0;
        loop {
            if self.config.max_turns.is_some_and(|max| turn >= max.get()) {
                return Ok(Outcome::TurnLimit);
            }
            turn += 1;
            let response = self
                .model
                .complete(Request {
                    system: &self.system,
                    messages: self.transcript.messages(),
                    tools: self.tools.specs(),
                })
                .await?;
            self.usage += response.usage;

            if response.stop_reason == StopReason::Refusal {
                // The declined reply is not kept: replaying it would only invite another refusal.
                return Ok(Outcome::Refused {
                    category: response.refusal_category,
                });
            }
            for block in &response.content {
                if let ContentBlock::Text { text, .. } = block {
                    observe(Event::Text(text));
                }
            }
            let reply = Message {
                role: crate::message::Role::Assistant,
                content: response.content,
            };
            let calls: Vec<(String, String, Value)> = reply
                .tool_uses()
                .map(|(id, name, input)| (id.to_owned(), name.to_owned(), input.clone()))
                .collect();
            let text = reply.text();
            self.transcript.push_assistant(reply.content);

            if calls.is_empty() {
                observe(Event::TurnEnd {
                    turn,
                    usage: &response.usage,
                    transcript: &self.transcript,
                });
                return Ok(match response.stop_reason {
                    StopReason::MaxTokens => Outcome::OutputLimit(text),
                    // pause_turn only comes from server tools, which this runtime does not declare.
                    _ => Outcome::Done(text),
                });
            }

            let mut results = Vec::with_capacity(calls.len() + 1);
            // Run in order: commands in one reply often depend on each other's side effects.
            for (id, name, input) in calls {
                observe(Event::ToolCall {
                    name: &name,
                    input: &input,
                });
                let output = self.tools.call(&name, input).await;
                observe(Event::ToolResult { output: &output });
                results.push(ContentBlock::tool_result(
                    id,
                    output.content,
                    output.is_error,
                ));
            }
            if self.config.status_line {
                results.push(ContentBlock::text(status_line(
                    turn,
                    &response.usage,
                    self.started.elapsed(),
                )));
            }
            self.transcript.push_user(results);
            observe(Event::TurnEnd {
                turn,
                usage: &response.usage,
                transcript: &self.transcript,
            });
        }
    }
}

fn status_line(turn: usize, usage: &Usage, elapsed: Duration) -> String {
    format!(
        "[harness] turn {turn} · context {} tokens · {}s elapsed",
        usage.context_tokens() + usage.output_tokens,
        elapsed.as_secs()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Response;
    use crate::tool::{BoxFuture, Tool, ToolSpec};
    use serde_json::{Map, json};
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// Replays canned responses and records the transcript length it was called with.
    struct Scripted {
        replies: Mutex<VecDeque<Response>>,
        seen: Mutex<Vec<usize>>,
    }

    impl Scripted {
        fn new(replies: Vec<Response>) -> Self {
            Self {
                replies: Mutex::new(replies.into()),
                seen: Mutex::default(),
            }
        }
    }

    impl Model for Scripted {
        async fn complete(&self, request: Request<'_>) -> anyhow::Result<Response> {
            self.seen
                .lock()
                .map_err(|_| anyhow::anyhow!("poisoned"))?
                .push(request.messages.len());
            self.replies
                .lock()
                .map_err(|_| anyhow::anyhow!("poisoned"))?
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("script exhausted"))
        }
    }

    struct Echo;
    impl Tool for Echo {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "echo".into(),
                description: String::new(),
                input_schema: json!({}),
            }
        }
        fn call(&self, input: Value) -> BoxFuture<'_, ToolOutput> {
            Box::pin(async move { ToolOutput::ok(input.to_string()) })
        }
    }

    fn reply(stop: StopReason, content: Vec<ContentBlock>) -> Response {
        Response {
            content,
            stop_reason: stop,
            refusal_category: None,
            usage: Usage {
                input_tokens: 7,
                ..Default::default()
            },
        }
    }

    fn call(id: &str, name: &str) -> ContentBlock {
        ContentBlock::ToolUse {
            id: id.into(),
            name: name.into(),
            input: json!({"x": id}),
            extra: Map::new(),
        }
    }

    fn agent(replies: Vec<Response>, config: AgentConfig) -> Agent<Scripted> {
        Agent::new(
            Scripted::new(replies),
            Toolbox::default().with(Echo),
            "sys",
            config,
        )
    }

    #[tokio::test]
    async fn runs_tools_until_plain_reply() -> anyhow::Result<()> {
        let mut a = agent(
            vec![
                reply(
                    StopReason::ToolUse,
                    vec![
                        ContentBlock::text("looking"),
                        call("1", "echo"),
                        call("2", "nope"),
                    ],
                ),
                reply(StopReason::EndTurn, vec![ContentBlock::text("done")]),
            ],
            AgentConfig {
                status_line: true,
                ..Default::default()
            },
        );
        let mut events = Vec::new();
        let out = a
            .submit("task", &mut |e| {
                events.push(format!("{e:?}").chars().take(12).collect::<String>())
            })
            .await?;
        assert_eq!(out, Outcome::Done("done".into()));

        let msgs = a.transcript().messages();
        assert_eq!(msgs.len(), 4);
        let results = &msgs[2].content;
        assert_eq!(
            results[0],
            ContentBlock::tool_result("1", r#"{"x":"1"}"#, false)
        );
        assert!(matches!(
            &results[1],
            ContentBlock::ToolResult { is_error: true, .. }
        ));
        assert!(
            matches!(&results[2], ContentBlock::Text { text, .. } if text.starts_with("[harness] turn 1"))
        );
        assert_eq!(
            *a.model
                .seen
                .lock()
                .map_err(|_| anyhow::anyhow!("poisoned"))?,
            vec![1, 3]
        );
        assert_eq!(a.usage().input_tokens, 14);
        assert_eq!(
            events.iter().filter(|e| e.starts_with("ToolCall")).count(),
            2
        );
        Ok(())
    }

    #[tokio::test]
    async fn stops_at_turn_limit() -> anyhow::Result<()> {
        let mut a = agent(
            vec![
                reply(StopReason::ToolUse, vec![call("1", "echo")]),
                reply(StopReason::ToolUse, vec![call("2", "echo")]),
            ],
            AgentConfig {
                max_turns: NonZeroUsize::new(1),
                ..Default::default()
            },
        );
        assert_eq!(a.submit("t", &mut |_| {}).await?, Outcome::TurnLimit);
        Ok(())
    }

    #[tokio::test]
    async fn refusal_is_not_kept() -> anyhow::Result<()> {
        let mut r = reply(StopReason::Refusal, vec![]);
        r.refusal_category = Some("cyber".into());
        let mut a = agent(vec![r], AgentConfig::default());
        assert_eq!(
            a.submit("t", &mut |_| {}).await?,
            Outcome::Refused {
                category: Some("cyber".into())
            }
        );
        assert_eq!(a.transcript().len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn reports_output_limit() -> anyhow::Result<()> {
        let mut a = agent(
            vec![reply(
                StopReason::MaxTokens,
                vec![ContentBlock::text("half")],
            )],
            AgentConfig::default(),
        );
        assert_eq!(
            a.submit("t", &mut |_| {}).await?,
            Outcome::OutputLimit("half".into())
        );
        Ok(())
    }

    #[tokio::test]
    async fn model_error_propagates() {
        let mut a = agent(vec![], AgentConfig::default());
        assert!(a.submit("t", &mut |_| {}).await.is_err());
    }
}
