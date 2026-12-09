# freehand-rs

A minimal coding agent in Rust: one loop, one `bash` tool, a transcript the model sees in full, after Microsoft's FreeHand.

## Problem

Agent harnesses grow many tools, prompts and policies. A frontier model needs little of that: a shell, the full conversation and a meter for its own context. This crate is that runtime as a small library, with a CLI that wraps it as a coding agent.

There is no sandbox and no approval prompt: commands run with your permissions.

## Quickstart

```sh
cargo install --path .
ant auth login          # or: export ANTHROPIC_API_KEY=...
freehand -C path/to/repo                  # interactive; Ctrl-C cancels a turn, /exit quits
freehand -C path/to/repo -p "fix the failing test"   # headless; final reply on stdout
```

`freehand --help` lists the flags. Each run keeps its transcript and full tool outputs in a session directory; pass `--session DIR` to resume one.

## Further reading

- [Documentation index](docs/README.md)
- [Agent instructions](AGENTS.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
