//! Conversation transcript in the Messages API wire format.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Note given to a tool call that never got a result, so the transcript stays valid after an interrupt.
pub const NO_RESULT: &str =
    "[harness] this tool call has no result: it was interrupted before it returned";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
        // Kept so a block the API sent (e.g. with citations) goes back exactly as received.
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        is_error: bool,
    },
    /// Blocks the runtime does not interpret (thinking, fallback, ...). They must be
    /// replayed unchanged: the API rejects or drops edited thinking blocks.
    #[serde(untagged)]
    Opaque(Value),
}

impl ContentBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            extra: Map::new(),
        }
    }

    pub fn tool_result(
        tool_use_id: impl Into<String>,
        content: impl Into<String>,
        is_error: bool,
    ) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            content: content.into(),
            is_error,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn tool_uses(&self) -> impl Iterator<Item = (&str, &str, &Value)> {
        self.content.iter().filter_map(|b| match b {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => Some((id.as_str(), name.as_str(), input)),
            _ => None,
        })
    }

    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Append-only message list. Every `tool_use` gets a `tool_result` in the next user
/// message: if a turn was interrupted, the next push fills the gap with [`NO_RESULT`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Transcript(Vec<Message>);

impl Transcript {
    pub fn messages(&self) -> &[Message] {
        &self.0
    }

    pub fn last(&self) -> Option<&Message> {
        self.0.last()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn push_assistant(&mut self, content: Vec<ContentBlock>) {
        self.0.push(Message {
            role: Role::Assistant,
            content,
        });
    }

    pub fn push_user(&mut self, content: Vec<ContentBlock>) {
        let answered: Vec<&str> = content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.as_str()),
                _ => None,
            })
            .collect();
        let missing: Vec<ContentBlock> = match self.0.last() {
            Some(m) if m.role == Role::Assistant => m
                .tool_uses()
                .filter(|(id, _, _)| !answered.contains(id))
                .map(|(id, _, _)| ContentBlock::tool_result(id, NO_RESULT, true))
                .collect(),
            _ => Vec::new(),
        };
        // The API wants tool results ahead of any other block in the user message.
        let mut blocks = missing;
        blocks.extend(content);
        self.0.push(Message {
            role: Role::User,
            content: blocks,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn unknown_blocks_round_trip_unchanged() -> anyhow::Result<()> {
        let raw = json!([
            {"type": "thinking", "thinking": "", "signature": "abc"},
            {"type": "text", "text": "hi", "citations": [{"x": 1}]},
            {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}, "caller": {"type": "direct"}},
            {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}}
        ]);
        let blocks: Vec<ContentBlock> = serde_json::from_value(raw.clone())?;
        assert!(matches!(blocks[0], ContentBlock::Opaque(_)));
        assert!(matches!(blocks[1], ContentBlock::Text { .. }));
        assert!(matches!(blocks[2], ContentBlock::ToolUse { .. }));
        assert!(matches!(blocks[3], ContentBlock::Opaque(_)));
        assert_eq!(serde_json::to_value(&blocks)?, raw);
        Ok(())
    }

    #[test]
    fn tool_result_omits_false_is_error() -> anyhow::Result<()> {
        let v = serde_json::to_value(ContentBlock::tool_result("t", "ok", false))?;
        assert_eq!(
            v,
            json!({"type": "tool_result", "tool_use_id": "t", "content": "ok"})
        );
        Ok(())
    }

    #[test]
    fn push_user_fills_unanswered_tool_calls() {
        let mut t = Transcript::default();
        t.push_user(vec![ContentBlock::text("go")]);
        let call = |id: &str| ContentBlock::ToolUse {
            id: id.into(),
            name: "bash".into(),
            input: json!({}),
            extra: Map::new(),
        };
        t.push_assistant(vec![call("a"), call("b")]);
        t.push_user(vec![
            ContentBlock::tool_result("b", "done", false),
            ContentBlock::text("next"),
        ]);
        let last = &t.messages()[2].content;
        assert_eq!(last.len(), 3);
        assert_eq!(last[0], ContentBlock::tool_result("a", NO_RESULT, true));
        assert_eq!(last[1], ContentBlock::tool_result("b", "done", false));
    }

    #[test]
    fn push_user_after_user_adds_nothing() {
        let mut t = Transcript::default();
        t.push_user(vec![ContentBlock::text("a")]);
        t.push_user(vec![ContentBlock::text("b")]);
        assert_eq!(t.len(), 2);
        assert_eq!(t.messages()[1].content.len(), 1);
    }

    #[test]
    fn message_text_joins_text_blocks() {
        let m = Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::text("a"),
                ContentBlock::Opaque(json!({"type": "x"})),
                ContentBlock::text("b"),
            ],
        };
        assert_eq!(m.text(), "a\nb");
    }
}
