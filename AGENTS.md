# AGENTS.md

## Commands

```sh
cargo clippy --all-targets      # lints deny unwrap/expect, tests included
cargo test                      # unit tests plus tests/cli.rs, which runs the binary against a mock API
cargo llvm-cov --summary-only   # coverage
cargo bench --bench runtime     # harness overhead: loop, truncation, bash spawn
```

## Conventions

- Tests return `anyhow::Result<()>` and use `?` instead of `unwrap`.
- Diagnostics go through `tracing` to stderr; only the agent's reply is written to stdout.
- Never edit or drop content blocks the API returned: `ContentBlock::Opaque` exists so thinking and fallback blocks replay unchanged. See [the runtime design](docs/architecture/runtime.md).
- Bash tests spawn real processes and sleep; keep their timings generous.
