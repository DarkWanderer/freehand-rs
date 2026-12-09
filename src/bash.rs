//! The one tool: run a command with `bash -lc` and return its combined output.

use std::borrow::Cow;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::net::unix::pipe;
use tokio::process::Command;

use crate::tool::{BoxFuture, Tool, ToolOutput, ToolSpec};

/// Bytes kept in memory per command; past this the rest is drained and discarded so a
/// runaway command cannot exhaust memory before its timeout.
const CAPTURE_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct BashConfig {
    pub workdir: PathBuf,
    pub default_timeout: Duration,
    pub max_output_chars: usize,
    /// Where the full text of truncated outputs is written; `None` keeps only the truncated text.
    pub outputs_dir: Option<PathBuf>,
}

pub struct Bash {
    config: BashConfig,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    command: String,
    timeout_s: Option<u64>,
    #[serde(rename = "description")]
    _description: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Exit {
    Code(i32),
    Signal(i32),
    TimedOut(Duration),
}

#[derive(Debug)]
pub struct Execution {
    pub output: String,
    pub exit: Exit,
    pub elapsed: Duration,
}

impl Bash {
    pub fn new(config: BashConfig) -> Self {
        Self { config }
    }

    /// Runs `command` in its own process group, killed whole on timeout or when the future is dropped.
    pub async fn run(&self, command: &str, timeout: Duration) -> anyhow::Result<Execution> {
        let start = Instant::now();
        let (reader, writer) = std::io::pipe().context("creating output pipe")?;
        let mut cmd = Command::new("bash");
        cmd.arg("-lc")
            .arg(command)
            .current_dir(&self.config.workdir)
            .stdin(Stdio::null())
            .stdout(writer.try_clone().context("cloning pipe")?)
            .stderr(writer)
            .process_group(0);
        let mut child = cmd.spawn().context("spawning bash")?;
        // Drop our copies of the write end, or the read below never sees EOF.
        drop(cmd);
        let mut group = GroupGuard(child.id().and_then(|id| i32::try_from(id).ok()));
        let mut rx = pipe::Receiver::from_owned_fd(reader.into()).context("reading pipe")?;

        let mut captured = Vec::new();
        let mut discarded = 0usize;
        let mut chunk = vec![0u8; 64 * 1024];
        let deadline = tokio::time::sleep(timeout);
        tokio::pin!(deadline);
        // EOF arrives once bash and every child still holding the pipe have exited.
        let timed_out = loop {
            tokio::select! {
                read = rx.read(&mut chunk) => match read {
                    Ok(0) | Err(_) => break false,
                    Ok(n) => {
                        let room = CAPTURE_LIMIT.saturating_sub(captured.len()).min(n);
                        captured.extend_from_slice(&chunk[..room]);
                        discarded += n - room;
                    }
                },
                () = &mut deadline => break true,
            }
        };
        if timed_out {
            group.kill();
        }
        let status = child.wait().await.context("waiting for bash")?;
        group.disarm();

        let mut output = String::from_utf8_lossy(&captured).into_owned();
        if discarded > 0 {
            output.push_str(&format!(
                "\n[harness] {discarded} further bytes of output were discarded"
            ));
        }
        let exit = if timed_out {
            Exit::TimedOut(timeout)
        } else {
            use std::os::unix::process::ExitStatusExt;
            status
                .code()
                .map(Exit::Code)
                .or(status.signal().map(Exit::Signal))
                .unwrap_or(Exit::Code(-1))
        };
        Ok(Execution {
            output,
            exit,
            elapsed: start.elapsed(),
        })
    }

    fn render(&self, exec: Execution) -> String {
        let body = match truncate_middle(&exec.output, self.config.max_output_chars) {
            Cow::Borrowed(s) => s.to_owned(),
            Cow::Owned(short) => {
                let saved = self
                    .config
                    .outputs_dir
                    .as_ref()
                    .map(|dir| save_full_output(dir, &exec.output));
                match saved {
                    Some(Ok(path)) => format!("{short}\n[harness] full output: {}", path.display()),
                    Some(Err(e)) => {
                        format!("{short}\n[harness] full output could not be saved: {e:#}")
                    }
                    None => short,
                }
            }
        };
        let status = match exec.exit {
            Exit::Code(c) => format!("exit code {c}"),
            Exit::Signal(s) => format!("killed by signal {s}"),
            Exit::TimedOut(t) => format!("timed out after {}s; process group killed", t.as_secs()),
        };
        format!("{body}\n[{status}, {:.1}s]", exec.elapsed.as_secs_f64())
    }
}

impl Tool for Bash {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".into(),
            description: format!(
                "Run a command with `bash -lc` in {}. Each call is a fresh shell: cd and exported \
                 variables do not carry over. Returns stdout and stderr interleaved, then the exit \
                 code. The whole process group is killed after timeout_s seconds (default {}). \
                 Long outputs are cut in the middle. For a job that must outlive the call, detach \
                 it and log to a file: `nohup CMD > LOG 2>&1 &`, then read LOG later.",
                self.config.workdir.display(),
                self.config.default_timeout.as_secs(),
            ),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to run."},
                    "timeout_s": {"type": "integer", "description": "Seconds before the command is killed."},
                    "description": {"type": "string", "description": "A few words saying what the command does, shown to the user."}
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        }
    }

    fn call(&self, input: Value) -> BoxFuture<'_, ToolOutput> {
        Box::pin(async move {
            let input: Input = match serde_json::from_value(input) {
                Ok(i) => i,
                Err(e) => {
                    return ToolOutput::error(format!(
                        "[harness] invalid arguments ({e}); nothing was run"
                    ));
                }
            };
            let timeout = input
                .timeout_s
                .map_or(self.config.default_timeout, Duration::from_secs);
            match self.run(&input.command, timeout).await {
                Ok(exec) => ToolOutput::ok(self.render(exec)),
                Err(e) => ToolOutput::error(format!("[harness] {e:#}")),
            }
        })
    }
}

/// Kills the process group when dropped while armed, so a cancelled turn leaves nothing running.
struct GroupGuard(Option<i32>);

impl GroupGuard {
    fn kill(&self) {
        if let Some(pgid) = self.0 {
            // ESRCH just means the group is already gone.
            let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
        }
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for GroupGuard {
    fn drop(&mut self) {
        self.kill();
    }
}

fn save_full_output(dir: &std::path::Path, output: &str) -> anyhow::Result<PathBuf> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let path = dir.join(format!("bash-{stamp}.txt"));
    std::fs::write(&path, output).with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

/// Keeps the head and tail of `s` (in chars) and marks what was cut from the middle.
pub fn truncate_middle(s: &str, max_chars: usize) -> Cow<'_, str> {
    let total = s.chars().count();
    if total <= max_chars {
        return Cow::Borrowed(s);
    }
    let head = max_chars / 2;
    let tail = max_chars - head;
    let byte_at = |n: usize| s.char_indices().nth(n).map_or(s.len(), |(i, _)| i);
    let head_end = byte_at(head);
    let tail_start = byte_at(total - tail);
    Cow::Owned(format!(
        "{}\n…[{} chars truncated]…\n{}",
        &s[..head_end],
        total - head - tail,
        &s[tail_start..]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bash(dir: &std::path::Path) -> Bash {
        Bash::new(BashConfig {
            workdir: dir.to_path_buf(),
            default_timeout: Duration::from_secs(10),
            max_output_chars: 1000,
            outputs_dir: Some(dir.join("outputs")),
        })
    }

    #[test]
    fn truncate_keeps_short_text() {
        assert!(matches!(
            truncate_middle("hello", 5),
            Cow::Borrowed("hello")
        ));
    }

    #[test]
    fn truncate_cuts_middle_on_char_boundaries() {
        let s = "ααααβββββγγγγ";
        let t = truncate_middle(s, 6);
        assert_eq!(t, "ααα\n…[7 chars truncated]…\nγγγ");
    }

    #[test]
    fn truncate_to_zero_keeps_only_marker() {
        assert_eq!(truncate_middle("abc", 0), "\n…[3 chars truncated]…\n");
    }

    #[tokio::test]
    async fn combines_stdout_and_stderr_with_exit_code() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let exec = bash(dir.path())
            .run("echo out; echo err >&2; exit 3", Duration::from_secs(5))
            .await?;
        assert_eq!(exec.output, "out\nerr\n");
        assert_eq!(exec.exit, Exit::Code(3));
        Ok(())
    }

    #[tokio::test]
    async fn runs_in_workdir() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let exec = bash(dir.path())
            .run("pwd -P", Duration::from_secs(5))
            .await?;
        assert_eq!(
            exec.output.trim(),
            dir.path().canonicalize()?.to_string_lossy()
        );
        Ok(())
    }

    #[tokio::test]
    async fn timeout_kills_whole_group() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let marker = dir.path().join("survived");
        // The background child keeps the pipe open; only a group kill ends it.
        let cmd = format!("(sleep 2; touch {}) & echo started; wait", marker.display());
        let exec = bash(dir.path())
            .run(&cmd, Duration::from_millis(300))
            .await?;
        assert_eq!(exec.exit, Exit::TimedOut(Duration::from_millis(300)));
        assert_eq!(exec.output, "started\n");
        tokio::time::sleep(Duration::from_millis(2500)).await;
        assert!(!marker.exists());
        Ok(())
    }

    #[tokio::test]
    async fn detached_job_keeps_running() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let marker = dir.path().join("done");
        let cmd = format!(
            "nohup sh -c 'sleep 0.3; touch {}' > /dev/null 2>&1 &",
            marker.display()
        );
        let exec = bash(dir.path()).run(&cmd, Duration::from_secs(5)).await?;
        assert_eq!(exec.exit, Exit::Code(0));
        tokio::time::sleep(Duration::from_millis(800)).await;
        assert!(marker.exists());
        Ok(())
    }

    #[tokio::test]
    async fn tool_rejects_bad_arguments() {
        let dir = std::env::temp_dir();
        let out = bash(&dir).call(json!({"cmd": "ls"})).await;
        assert!(out.is_error);
        assert!(out.content.contains("nothing was run"));
    }

    #[tokio::test]
    async fn tool_truncates_and_saves_full_output() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let out = bash(dir.path())
            .call(json!({"command": "seq 1 2000", "description": "count"}))
            .await;
        assert!(!out.is_error);
        assert!(out.content.contains("chars truncated"));
        assert!(out.content.contains("[exit code 0,"));
        let saved = std::fs::read_dir(dir.path().join("outputs"))?.count();
        assert_eq!(saved, 1);
        Ok(())
    }

    #[tokio::test]
    async fn tool_honours_timeout_argument() {
        let dir = std::env::temp_dir();
        let out = bash(&dir)
            .call(json!({"command": "sleep 5", "timeout_s": 0}))
            .await;
        assert!(out.content.contains("timed out after 0s"));
    }
}
