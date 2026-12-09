//! `freehand`: an interactive or headless coding agent on top of the runtime.

use std::io::Write;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use clap::Parser;
use freehand::anthropic::{Anthropic, AnthropicConfig, Auth, Effort};
use freehand::bash::{Bash, BashConfig};
use freehand::message::Transcript;
use freehand::tool::Toolbox;
use freehand::{Agent, AgentConfig, Event, Outcome};
use tokio::io::{AsyncBufReadExt, BufReader};

const PROMPT: &str = include_str!("prompt.md");

#[derive(Parser)]
#[command(
    version,
    about = "Minimal coding agent: one loop, one bash tool, no sandbox"
)]
struct Cli {
    /// Run this task headless: activity goes to stderr, the final reply to stdout.
    #[arg(short, long)]
    prompt: Option<String>,
    #[arg(long, env = "FREEHAND_MODEL", default_value = "claude-opus-5-5")]
    model: String,
    /// low, medium, high, xhigh or max.
    #[arg(long, default_value = "high")]
    effort: Effort,
    #[arg(long, default_value_t = 16_000)]
    max_tokens: u32,
    /// Model calls per message [default: 1000 headless, unlimited interactive].
    #[arg(long)]
    max_turns: Option<NonZeroUsize>,
    /// Directory the agent works in.
    #[arg(short = 'C', long, default_value = ".")]
    workdir: PathBuf,
    /// Default seconds before a bash command's process group is killed.
    #[arg(long, default_value_t = 120)]
    bash_timeout: u64,
    #[arg(long, default_value_t = 40_000)]
    max_output_chars: usize,
    /// Session directory: transcript.json is resumed from and saved there, with full tool outputs.
    #[arg(long)]
    session: Option<PathBuf>,
    #[arg(
        long,
        env = "ANTHROPIC_BASE_URL",
        default_value = "https://api.anthropic.com"
    )]
    api_base: String,
    /// Do not ask the API to rerun refused requests on a fallback model.
    #[arg(long)]
    no_fallbacks: bool,
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        .without_time()
        .with_target(false)
        .init();
    match run(Cli::parse()).await {
        Ok(code) => code,
        Err(e) => {
            tracing::error!("{e:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> anyhow::Result<ExitCode> {
    let workdir = cli
        .workdir
        .canonicalize()
        .with_context(|| format!("workdir {}", cli.workdir.display()))?;
    let session = match &cli.session {
        Some(dir) => dir.clone(),
        None => default_session_dir()?,
    };
    std::fs::create_dir_all(&session)
        .with_context(|| format!("creating session {}", session.display()))?;
    let transcript_path = session.join("transcript.json");
    let transcript = load_transcript(&transcript_path)?;

    let model = Anthropic::new(
        Auth::from_env(),
        AnthropicConfig {
            base_url: cli.api_base,
            model: cli.model,
            max_tokens: cli.max_tokens,
            effort: cli.effort,
            fallbacks: !cli.no_fallbacks,
            ..Default::default()
        },
    )?;
    let bash = Bash::new(BashConfig {
        workdir: workdir.clone(),
        default_timeout: Duration::from_secs(cli.bash_timeout),
        max_output_chars: cli.max_output_chars,
        outputs_dir: Some(session.join("outputs")),
    });
    let headless = cli.prompt.is_some();
    let config = AgentConfig {
        max_turns: cli.max_turns.or(if headless {
            NonZeroUsize::new(1000)
        } else {
            None
        }),
        status_line: true,
    };
    let mut agent = Agent::new(
        model,
        Toolbox::default().with(bash),
        system_prompt(&workdir),
        config,
    )
    .with_transcript(transcript);
    tracing::info!("session {}", session.display());

    let mut observe = |event: Event<'_>| report(event, headless, &transcript_path);
    match cli.prompt {
        Some(task) => {
            let outcome = agent.submit(&task, &mut observe).await?;
            Ok(finish(outcome, true))
        }
        None => {
            interactive(&mut agent, &mut observe).await?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

async fn interactive<M: freehand::Model>(
    agent: &mut Agent<M>,
    observe: &mut (dyn FnMut(Event<'_>) + Send),
) -> anyhow::Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        eprint_flush("› ")?;
        let line = tokio::select! {
            line = lines.next_line() => line.context("reading stdin")?,
            _ = tokio::signal::ctrl_c() => None,
        };
        let Some(line) = line else { return Ok(()) };
        let task = line.trim();
        match task {
            "" => continue,
            "/exit" | "/quit" => return Ok(()),
            _ => {}
        }
        tokio::select! {
            outcome = agent.submit(task, observe) => match outcome {
                // An interactive session keeps going whatever one message's outcome was.
                Ok(outcome) => { let _ = finish(outcome, false); }
                Err(e) => tracing::error!("{e:#}"),
            },
            _ = tokio::signal::ctrl_c() => tracing::warn!("interrupted"),
        }
    }
}

fn report(event: Event<'_>, headless: bool, transcript_path: &Path) {
    match event {
        Event::Text(text) if headless => tracing::info!("{text}"),
        Event::Text(text) => {
            let _ = writeln!(std::io::stdout().lock(), "{text}");
        }
        Event::ToolCall { input, .. } => {
            let what = input
                .get("description")
                .or(input.get("command"))
                .and_then(|v| v.as_str());
            tracing::info!("$ {}", what.unwrap_or("<invalid call>"));
        }
        Event::ToolResult { output } => {
            let last = output.content.lines().last().unwrap_or_default();
            tracing::debug!("{}", output.content);
            tracing::info!("  {last}");
        }
        Event::TurnEnd { transcript, .. } => {
            if let Err(e) = save_transcript(transcript_path, transcript) {
                tracing::warn!("could not save transcript: {e:#}");
            }
        }
    }
}

fn finish(outcome: Outcome, headless: bool) -> ExitCode {
    match outcome {
        Outcome::Done(text) => {
            if headless {
                let _ = writeln!(std::io::stdout().lock(), "{text}");
            }
            ExitCode::SUCCESS
        }
        Outcome::Refused { category } => {
            tracing::error!(
                "the model declined ({})",
                category.as_deref().unwrap_or("no category")
            );
            ExitCode::from(2)
        }
        Outcome::TurnLimit => {
            tracing::error!("turn limit reached");
            ExitCode::from(3)
        }
        Outcome::OutputLimit(text) => {
            if headless {
                let _ = writeln!(std::io::stdout().lock(), "{text}");
            }
            tracing::error!("reply cut off at max_tokens");
            ExitCode::from(4)
        }
    }
}

fn system_prompt(workdir: &Path) -> String {
    let mut prompt = format!(
        "{PROMPT}\nWorking directory: {}\nPlatform: {} {}\n",
        workdir.display(),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    // The project's own instructions for agents, as FreeHand loads them.
    if let Ok(agents_md) = std::fs::read_to_string(workdir.join("AGENTS.md")) {
        prompt.push_str("\n# AGENTS.md\n\n");
        prompt.push_str(&agents_md);
    }
    prompt
}

fn default_session_dir() -> anyhow::Result<PathBuf> {
    let base = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))
        .context("neither XDG_STATE_HOME nor HOME is set; pass --session")?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    Ok(base
        .join("freehand-rs/sessions")
        .join(format!("{stamp}-{}", std::process::id())))
}

fn load_transcript(path: &Path) -> anyhow::Result<Transcript> {
    match std::fs::read_to_string(path) {
        Ok(text) => {
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Transcript::default()),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

fn save_transcript(path: &Path, transcript: &Transcript) -> anyhow::Result<()> {
    // Write then rename so a crash never leaves a half-written transcript.
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(transcript)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn eprint_flush(s: &str) -> anyhow::Result<()> {
    let mut err = std::io::stderr().lock();
    err.write_all(s.as_bytes())?;
    err.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use freehand::message::ContentBlock;

    #[test]
    fn transcript_round_trips_through_session_file() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("transcript.json");
        assert!(load_transcript(&path)?.is_empty());
        let mut t = Transcript::default();
        t.push_user(vec![ContentBlock::text("hi")]);
        save_transcript(&path, &t)?;
        assert_eq!(load_transcript(&path)?, t);
        Ok(())
    }

    #[test]
    fn system_prompt_includes_agents_md() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        assert!(!system_prompt(dir.path()).contains("# AGENTS.md"));
        std::fs::write(dir.path().join("AGENTS.md"), "use tabs")?;
        assert!(system_prompt(dir.path()).ends_with("use tabs"));
        Ok(())
    }

    #[test]
    fn cli_parses_headless_flags() -> anyhow::Result<()> {
        let cli = Cli::try_parse_from([
            "freehand",
            "-p",
            "fix it",
            "--effort",
            "max",
            "--max-turns",
            "5",
        ])?;
        assert_eq!(cli.prompt.as_deref(), Some("fix it"));
        assert_eq!(cli.effort, Effort::Max);
        assert_eq!(cli.max_turns, NonZeroUsize::new(5));
        Ok(())
    }
}
