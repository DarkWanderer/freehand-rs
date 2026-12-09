//! End to end: the binary against a mock Messages API, running real bash commands.

use serde_json::json;
use wiremock::matchers::{body_string_contains, method};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn mock_api() -> MockServer {
    let server = MockServer::start().await;
    // Once the transcript holds a tool result, the task is done.
    Mock::given(method("POST"))
        .and(body_string_contains("tool_result"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "content": [{"type": "text", "text": "wrote hello.txt"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 20, "output_tokens": 4}
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "tool_use", "id": "t1", "name": "bash",
                 "input": {"command": "echo hi > hello.txt", "description": "write file"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 8}
        })))
        .mount(&server)
        .await;
    server
}

#[tokio::test]
async fn headless_run_executes_tools_and_saves_session() -> anyhow::Result<()> {
    let server = mock_api().await;
    let work = tempfile::tempdir()?;
    let session = tempfile::tempdir()?;
    let out = tokio::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
        .args(["-p", "write hello.txt", "--no-fallbacks", "-C"])
        .arg(work.path())
        .arg("--session")
        .arg(session.path())
        .env("ANTHROPIC_API_KEY", "test")
        .env("ANTHROPIC_BASE_URL", server.uri())
        .output()
        .await?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "wrote hello.txt\n");
    assert!(stderr.contains("$ write file"), "stderr: {stderr}");
    assert_eq!(
        std::fs::read_to_string(work.path().join("hello.txt"))?,
        "hi\n"
    );

    let transcript: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        session.path().join("transcript.json"),
    )?)?;
    let messages = transcript.as_array().map(Vec::len);
    assert_eq!(messages, Some(4));
    // The thinking block went back to the API exactly as it came.
    assert_eq!(
        transcript[1]["content"][0],
        json!({"type": "thinking", "thinking": "", "signature": "sig"})
    );
    Ok(())
}

#[tokio::test]
async fn headless_run_resumes_session() -> anyhow::Result<()> {
    let server = mock_api().await;
    let work = tempfile::tempdir()?;
    let session = tempfile::tempdir()?;
    for _ in 0..2 {
        let status = tokio::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
            .args(["-p", "again", "--no-fallbacks", "-C"])
            .arg(work.path())
            .arg("--session")
            .arg(session.path())
            .env("ANTHROPIC_API_KEY", "test")
            .env("ANTHROPIC_BASE_URL", server.uri())
            .output()
            .await?
            .status;
        assert!(status.success());
    }
    let transcript: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        session.path().join("transcript.json"),
    )?)?;
    // The second run sees the first run's tool result, so it ends straight away.
    assert_eq!(transcript.as_array().map(Vec::len), Some(6));
    Ok(())
}

#[tokio::test]
async fn api_error_exits_nonzero() -> anyhow::Result<()> {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401))
        .mount(&server)
        .await;
    let work = tempfile::tempdir()?;
    let out = tokio::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
        .args(["-p", "x", "-C"])
        .arg(work.path())
        .arg("--session")
        .arg(work.path().join("s"))
        .env("ANTHROPIC_API_KEY", "test")
        .env("ANTHROPIC_BASE_URL", server.uri())
        .output()
        .await?;
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("401"));
    Ok(())
}

#[tokio::test]
async fn interactive_session_reads_stdin_until_eof() -> anyhow::Result<()> {
    use tokio::io::AsyncWriteExt;
    let server = mock_api().await;
    let work = tempfile::tempdir()?;
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
        .args(["--no-fallbacks", "-C"])
        .arg(work.path())
        .arg("--session")
        .arg(work.path().join("s"))
        .env("ANTHROPIC_API_KEY", "test")
        .env("ANTHROPIC_BASE_URL", server.uri())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow::anyhow!("no stdin"))?;
    stdin.write_all(b"\nwrite hello.txt\n/exit\n").await?;
    drop(stdin);
    let out = child.wait_with_output().await?;
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "wrote hello.txt\n");
    assert!(work.path().join("hello.txt").exists());
    Ok(())
}
