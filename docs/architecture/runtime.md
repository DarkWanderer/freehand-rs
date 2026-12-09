# Runtime

The crate is a library (`src/lib.rs`) and a CLI (`src/main.rs`) that wires it to the Claude Messages API and one bash tool.

```mermaid
flowchart LR
    CLI -->|submit| Agent
    Agent -->|Request| Model[Model: Anthropic]
    Model -->|Response| Agent
    Agent -->|tool_use| Toolbox --> Bash
    Bash -->|ToolOutput| Agent
    Agent -->|Event| CLI
```

| Module | Holds |
| --- | --- |
| `message` | `ContentBlock`, `Message` and the append-only `Transcript` |
| `model` | the `Model` trait, `Request`, `Response`, `StopReason`, `Usage` |
| `tool` | the `Tool` trait and `Toolbox` |
| `bash` | the bash tool and `truncate_middle` |
| `anthropic` | `Model` over `POST /v1/messages` with retries |
| `agent` | the loop, `Outcome` and `Event` |

## The loop

`Agent::submit` appends the user's message, then repeats: send the transcript, append the reply, run each `tool_use` in order, append all results in one user message. A reply without a tool call ends it with `Outcome::Done`. Other endings:

| Outcome | When |
| --- | --- |
| `Refused` | `stop_reason` is `refusal`; the declined reply is not kept |
| `TurnLimit` | `max_turns` model calls in this submit (CLI: 1000 headless, unlimited interactive) |
| `OutputLimit` | the reply hit `max_tokens` with no tool call |

After each tool round the loop appends a `[harness]` status line with the turn, context tokens and elapsed time, so the model can manage its own context.

Dropping the `submit` future cancels the turn. The bash tool kills its process group on drop, and `Transcript::push_user` answers any `tool_use` left without a result, so the transcript stays valid.

## Bash tool

Each call is a fresh `bash -lc` in the work directory, in its own process group, stdin closed, stdout and stderr on one pipe so they interleave. On timeout (default 120 s, per call `timeout_s`) the whole group gets `SIGKILL`. A job detached with `nohup … > LOG 2>&1 &` releases the pipe and keeps running.

Output over `max_output_chars` keeps its head and tail; the full text goes to `outputs/` in the session directory. Capture stops at 16 MiB in memory.

## Claude client

The request uses `claude-opus-5-5`, adaptive thinking, `output_config.effort` (default `high`), strict tool schemas, automatic prompt caching, and server-side refusal fallbacks (`fallbacks: "default"`, off with `--no-fallbacks`). 408, 409, 429 and 5xx are retried with backoff or `retry-after`.

Credentials come from `ANTHROPIC_API_KEY`, then `ANTHROPIC_AUTH_TOKEN`, then `ant auth print-credentials` on every request.

## Why

- **One tool.** As in FreeHand, the model builds whatever else it needs from the shell; every extra tool is prompt and code to maintain.
- **Opaque blocks.** Thinking blocks are bound to the conversation that produced them and are rejected or dropped if edited, so any block the runtime does not interpret is stored and replayed as received.
- **Append-only transcript.** For the same reason the model cannot edit its transcript between turns, unlike FreeHand.
- **Tools in order, not in parallel.** Commands in one reply often depend on each other's side effects.
- **No SDK.** There is no official Anthropic SDK for Rust, so the client is plain HTTP with `reqwest`.
- **Fresh shell per call.** A persistent shell would carry state the model cannot see; a fresh one is predictable and easy to kill.

## Why not

- **Streaming.** Not needed for correctness; replies arrive whole, with a 10-minute HTTP timeout. It would show progress sooner.
- **Cost meter.** FreeHand shows dollars; this shows tokens, because prices change and live outside the API.
