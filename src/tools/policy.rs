use std::collections::HashSet;
use async_trait::async_trait;

use crate::config::PermissionPolicy;
use crate::types::{ToolCall, ToolRisk};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    ApproveOnce,
    ApproveSession,
    Deny,
}

/// Interactive or programmatic approval handler for `Write` / `Exec` tools.
#[async_trait]
pub trait ApprovalHandler: Send + Sync {
    async fn request_approval(&self, call: &ToolCall, risk: ToolRisk) -> ApprovalDecision;
}

/// Helper handler for tests/headless runs that approves all tool calls.
pub struct AutoApproveAll;

#[async_trait]
impl ApprovalHandler for AutoApproveAll {
    async fn request_approval(&self, _call: &ToolCall, _risk: ToolRisk) -> ApprovalDecision {
        ApprovalDecision::ApproveOnce
    }
}

/// Helper handler for non-interactive runs that denies all prompted calls.
pub struct AutoDenyAll;

#[async_trait]
impl ApprovalHandler for AutoDenyAll {
    async fn request_approval(&self, _call: &ToolCall, _risk: ToolRisk) -> ApprovalDecision {
        ApprovalDecision::Deny
    }
}

/// Enforces `PermissionPolicy` and tracks per-session approvals.
pub struct PermissionGate {
    policy: PermissionPolicy,
    session_approved_tools: HashSet<String>,
}

impl PermissionGate {
    pub fn new(policy: PermissionPolicy) -> Self {
        Self {
            policy,
            session_approved_tools: HashSet::new(),
        }
    }

    /// Check whether `call` is allowed to run, prompting `handler` when required.
    pub async fn check(
        &mut self,
        call: &ToolCall,
        risk: ToolRisk,
        handler: &dyn ApprovalHandler,
    ) -> Result<(), String> {
        match &self.policy {
            PermissionPolicy::AutoReadOnly => {
                if risk == ToolRisk::ReadOnly {
                    Ok(())
                } else {
                    Err(format!(
                        "policy 'auto_read_only' blocks {:?} tool '{}'",
                        risk, call.name
                    ))
                }
            }
            PermissionPolicy::DenyExec => match risk {
                ToolRisk::ReadOnly => Ok(()),
                ToolRisk::Exec => Err(format!(
                    "policy 'deny_exec' blocks exec tool '{}'",
                    call.name
                )),
                ToolRisk::Write => self.prompt_or_cached(call, risk, handler).await,
            },
            PermissionPolicy::Allowlist(allowed) => {
                if risk == ToolRisk::ReadOnly || allowed.iter().any(|n| n == &call.name) {
                    Ok(())
                } else {
                    Err(format!(
                        "tool '{}' is not in configured allowlist",
                        call.name
                    ))
                }
            }
            PermissionPolicy::AskWriteExec => {
                if risk == ToolRisk::ReadOnly {
                    Ok(())
                } else {
                    self.prompt_or_cached(call, risk, handler).await
                }
            }
        }
    }

    async fn prompt_or_cached(
        &mut self,
        call: &ToolCall,
        risk: ToolRisk,
        handler: &dyn ApprovalHandler,
    ) -> Result<(), String> {
        if self.session_approved_tools.contains(&call.name) {
            return Ok(());
        }
        match handler.request_approval(call, risk).await {
            ApprovalDecision::ApproveOnce => Ok(()),
            ApprovalDecision::ApproveSession => {
                self.session_approved_tools.insert(call.name.clone());
                Ok(())
            }
            ApprovalDecision::Deny => Err(format!("user denied execution of tool '{}'", call.name)),
        }
    }
}
