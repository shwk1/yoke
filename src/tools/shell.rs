use std::process::Stdio;
use std::time::Duration;
use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

use crate::tools::{Tool, ToolError, ToolExecContext};
use crate::types::ToolRisk;

/// Execute a shell command inside `workspace_root` in an isolated Linux process group,
/// enforcing a hard timeout and killing the entire process group (`-pgid`) on expiration.
pub struct RunShellTool;

#[async_trait]
impl Tool for RunShellTool {
    fn name(&self) -> &'static str {
        "run_shell"
    }

    fn description(&self) -> &'static str {
        "Run a bash command inside the workspace with stdin closed, timeout enforcement, and bounded output."
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Exec
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "minLength": 1 },
                "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 300 }
            },
            "required": ["command"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolExecContext) -> Result<String, ToolError> {
        let command = args["command"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidArgs("missing 'command'".into()))?;
        // SECURITY: clamp the model-supplied timeout to the configured one.
        // Without this, a malicious/compromised model can pass timeout_secs=300
        // (the schema maximum) to keep a resource-heavy process alive 10x longer
        // than the operator configured, or chain such calls for a DoS.
        let timeout = args
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .map(Duration::from_secs)
            .unwrap_or(ctx.timeout)
            .min(ctx.timeout);

        let mut cmd = Command::new("bash");
        // SECURITY: `-c` (not `-lc`): a login shell sources /etc/profile and
        // ~/.bash_profile, which are attacker-influenceable in some setups and
        // add unpredictable startup latency/behavior. No login semantics needed.
        cmd.arg("-c")
            .arg(command)
            .current_dir(&ctx.workspace_root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                // Start a new session/process group so timeouts kill all descendant processes.
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = cmd.spawn()?;
        let pid = child.id();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let read_cap = (ctx.max_output_bytes * 4).clamp(64 * 1024, 1024 * 1024);
        let out_task = tokio::spawn(async move {
            match stdout {
                Some(r) => read_capped(r, read_cap).await,
                None => String::new(),
            }
        });
        let err_task = tokio::spawn(async move {
            match stderr {
                Some(r) => read_capped(r, read_cap).await,
                None => String::new(),
            }
        });

        let wait_res = tokio::time::timeout(timeout, child.wait()).await;

        match wait_res {
            Ok(Ok(status)) => {
                // SECURITY: bound the drain of the output pipes. Once the child
                // exits, its write ends are closed, so these complete promptly;
                // but if a *descendant* inherited the pipes and keeps them open,
                // `out_task.await` would hang forever (child.wait() returns as
                // soon as the direct child exits). Cap the drain so a stray
                // background process cannot wedge the agent loop.
                let drain = async {
                    let out_str = out_task.await.unwrap_or_default();
                    let err_str = err_task.await.unwrap_or_default();
                    (out_str, err_str)
                };
                let (out_str, err_str) =
                    match tokio::time::timeout(Duration::from_secs(2), drain).await {
                        Ok(pair) => pair,
                        Err(_) => {
                            (String::new(), String::new())
                        }
                    };
                let code = status.code().unwrap_or(-1);
                let mut combined = format!("exit_code: {code}\n");
                if !out_str.is_empty() {
                    combined.push_str("--- stdout ---\n");
                    combined.push_str(&out_str);
                    if !out_str.ends_with('\n') {
                        combined.push('\n');
                    }
                }
                if !err_str.is_empty() {
                    combined.push_str("--- stderr ---\n");
                    combined.push_str(&err_str);
                }
                Ok(combined)
            }
            Ok(Err(io_err)) => {
                out_task.abort();
                err_task.abort();
                Err(ToolError::Io(io_err))
            }
            Err(_) => {
                // Timeout expired: terminate the entire process group (-pgid).
                if let Some(p) = pid {
                    kill_process_group(p).await;
                }
                let _ = child.wait().await;
                out_task.abort();
                err_task.abort();
                Err(ToolError::Execution(format!(
                    "command timed out after {}s and process group was killed",
                    timeout.as_secs()
                )))
            }
        }
    }
}

async fn read_capped<R: AsyncRead + Unpin>(mut reader: R, cap: usize) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut overflow = false;
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) => break,
            Ok(n) => {
                if buf.len() < cap {
                    let take = n.min(cap - buf.len());
                    buf.extend_from_slice(&chunk[..take]);
                    if take < n {
                        overflow = true;
                    }
                } else {
                    overflow = true;
                }
            }
            Err(_) => break,
        }
    }
    let mut s = String::from_utf8_lossy(&buf).into_owned();
    if overflow {
        s.push_str("\n[... stream capped during read ...]");
    }
    s
}

#[cfg(unix)]
async fn kill_process_group(pid: u32) {
    let pgid = -(pid as libc::pid_t);
    unsafe {
        libc::kill(pgid, libc::SIGTERM);
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    unsafe {
        libc::kill(pgid, libc::SIGKILL);
    }
}

#[cfg(not(unix))]
async fn kill_process_group(_pid: u32) {}
