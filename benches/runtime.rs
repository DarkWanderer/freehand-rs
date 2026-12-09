//! Harness overhead: everything the runtime adds around model latency and command time.

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use freehand::bash::{Bash, BashConfig, truncate_middle};
use freehand::message::ContentBlock;
use freehand::model::{Request, Response, StopReason, Usage};
use freehand::tool::{BoxFuture, Tool, ToolOutput, ToolSpec, Toolbox};
use freehand::{Agent, AgentConfig, Model};
use serde_json::{Map, Value, json};

/// Calls the tool `turns` times, then ends; answers instantly so only the loop is measured.
struct Loop {
    turns: usize,
    calls: AtomicUsize,
}

impl Model for Loop {
    async fn complete(&self, _: Request<'_>) -> anyhow::Result<Response> {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        let content = if n < self.turns {
            vec![
                ContentBlock::Opaque(json!({"type": "thinking", "thinking": "", "signature": "s"})),
                ContentBlock::ToolUse {
                    id: format!("t{n}"),
                    name: "noop".into(),
                    input: json!({"command": "x"}),
                    extra: Map::new(),
                },
            ]
        } else {
            vec![ContentBlock::text("done")]
        };
        let stop_reason = if n < self.turns {
            StopReason::ToolUse
        } else {
            StopReason::EndTurn
        };
        Ok(Response {
            content,
            stop_reason,
            refusal_category: None,
            usage: Usage::default(),
        })
    }
}

struct Noop;
impl Tool for Noop {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "noop".into(),
            description: String::new(),
            input_schema: json!({}),
        }
    }
    fn call(&self, _: Value) -> BoxFuture<'_, ToolOutput> {
        Box::pin(async { ToolOutput::ok("x".repeat(2000)) })
    }
}

fn bench(c: &mut Criterion) {
    let Ok(rt) = tokio::runtime::Runtime::new() else {
        return;
    };

    let big = "line of command output\n".repeat(50_000);
    c.bench_function("truncate_middle 1.1MB to 40k chars", |b| {
        b.iter(|| truncate_middle(black_box(&big), 40_000))
    });

    c.bench_function("agent loop 100 tool turns", |b| {
        b.to_async(&rt).iter(|| async {
            let model = Loop {
                turns: 100,
                calls: AtomicUsize::new(0),
            };
            let config = AgentConfig {
                status_line: true,
                ..Default::default()
            };
            let mut agent = Agent::new(model, Toolbox::default().with(Noop), "sys", config);
            black_box(agent.submit("go", &mut |_| {}).await)
        })
    });

    let bash = Bash::new(BashConfig {
        workdir: PathBuf::from("/"),
        default_timeout: Duration::from_secs(10),
        max_output_chars: 40_000,
        outputs_dir: None,
    });
    c.bench_function("bash spawn `true`", |b| {
        b.to_async(&rt)
            .iter(|| async { black_box(bash.run("true", Duration::from_secs(10)).await) })
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
