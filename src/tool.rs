//! Tools the model can call.

use std::future::Future;
use std::pin::Pin;

use serde::Serialize;
use serde_json::Value;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutput {
    pub content: String,
    pub is_error: bool,
}

impl ToolOutput {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
        }
    }
}

pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;
    fn call(&self, input: Value) -> BoxFuture<'_, ToolOutput>;
}

/// The tools of one agent, looked up by name.
#[derive(Default)]
pub struct Toolbox {
    tools: Vec<Box<dyn Tool>>,
    specs: Vec<ToolSpec>,
}

impl Toolbox {
    pub fn with(mut self, tool: impl Tool + 'static) -> Self {
        self.specs.push(tool.spec());
        self.tools.push(Box::new(tool));
        self
    }

    pub fn specs(&self) -> &[ToolSpec] {
        &self.specs
    }

    pub async fn call(&self, name: &str, input: Value) -> ToolOutput {
        match self.specs.iter().position(|s| s.name == name) {
            Some(i) => self.tools[i].call(input).await,
            None => ToolOutput::error(format!("[harness] unknown tool `{name}`; nothing was run")),
        }
    }
}
