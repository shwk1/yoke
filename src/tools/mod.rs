pub mod fs_edit;
pub mod fs_read;
pub mod fs_search;
pub mod policy;
pub mod registry;
pub mod shell;
pub mod web_search;

use std::path::{Component, Path, PathBuf};
use thiserror::Error;

pub use fs_edit::PatchFileTool;
pub use fs_read::ReadFileTool;
pub use fs_search::SearchTextTool;
pub use policy::{ApprovalDecision, ApprovalHandler, AutoApproveAll, AutoDenyAll, PermissionGate};
pub use registry::{Tool, ToolExecContext, ToolRegistry};
pub use shell::RunShellTool;
pub use web_search::WebSearchTool;

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("path escapes workspace root: {0}")]
    PathEscape(String),
    #[error("invalid arguments: {0}")]
    InvalidArgs(String),
    #[error("execution failed: {0}")]
    Execution(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Resolve and confine a user/model-supplied path strictly within `workspace_root`.
/// Blocks `..` escapes and symlinks pointing outside `workspace_root`.
pub fn resolve_workspace_path(
    workspace_root: &Path,
    requested: &str,
    allow_missing_leaf: bool,
) -> Result<PathBuf, ToolError> {
    let canonical_root = std::fs::canonicalize(workspace_root)?;
    let req_path = Path::new(requested);

    let candidate = if req_path.is_absolute() {
        req_path.to_path_buf()
    } else {
        canonical_root.join(req_path)
    };

    // Always check lexical containment first so we never act as an existence oracle outside workspace.
    let mut normalized = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(ToolError::PathEscape(requested.to_string()));
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }

    if !normalized.starts_with(&canonical_root) {
        return Err(ToolError::PathEscape(requested.to_string()));
    }

    // SECURITY: reject any symlink component *before* canonicalizing.
    // `canonicalize` resolves symlinks, so a link pointing outside the
    // workspace would be silently followed and only caught by the
    // post-check below; rejecting up-front closes the swap/TOCTOU window
    // where a link is replaced after validation but before the tool opens
    // the file.
    check_no_symlink_components(&canonical_root, &normalized)?;

    if normalized.exists() {
        let canonical_target = std::fs::canonicalize(&normalized)?;
        if !canonical_target.starts_with(&canonical_root) {
            return Err(ToolError::PathEscape(requested.to_string()));
        }
        return Ok(canonical_target);
    }

    if !allow_missing_leaf {
        return Err(ToolError::Execution(format!("path does not exist: {requested}")));
    }

    // Verify nearest existing ancestor is also inside canonical_root (guards against symlink parents).
    let mut ancestor = normalized.as_path();
    while !ancestor.exists() {
        ancestor = ancestor
            .parent()
            .ok_or_else(|| ToolError::PathEscape(requested.to_string()))?;
    }
    let canonical_ancestor = std::fs::canonicalize(ancestor)?;
    if !canonical_ancestor.starts_with(&canonical_root) {
        return Err(ToolError::PathEscape(requested.to_string()));
    }

    Ok(normalized)
}

/// Reject any component of `path` (relative to `root`) that is a symlink.
///
/// Uses `symlink_metadata` (does not follow links) so a swapped-in link is
/// detected even when its target does not exist yet.
fn check_no_symlink_components(root: &Path, path: &Path) -> Result<(), ToolError> {
    let relative = path.strip_prefix(root).unwrap_or(path);
    let mut current = root.to_path_buf();
    for comp in relative.components() {
        current.push(comp.as_os_str());
        let meta = std::fs::symlink_metadata(&current)?;
        if meta.file_type().is_symlink() {
            return Err(ToolError::PathEscape(format!(
                "symlink component not allowed: {}",
                comp.as_os_str().to_string_lossy()
            )));
        }
    }
    Ok(())
}

/// Truncate tool output preserving head + tail when it exceeds `max_bytes`.
pub fn truncate_output(raw: &str, max_bytes: usize) -> (String, bool, usize) {
    let original_bytes = raw.len();
    if original_bytes <= max_bytes || max_bytes < 128 {
        return (raw.to_string(), false, original_bytes);
    }

    let head_budget = (max_bytes * 2) / 3;
    let tail_budget = max_bytes.saturating_sub(head_budget + 80);

    let head_end = floor_char_boundary(raw, head_budget);
    let tail_start = ceil_char_boundary(raw, original_bytes.saturating_sub(tail_budget));

    let omitted = original_bytes.saturating_sub(head_end + (original_bytes - tail_start));
    let truncated = format!(
        "{}\n\n[... {} bytes omitted ...]\n\n{}",
        &raw[..head_end],
        omitted,
        &raw[tail_start..]
    );
    (truncated, true, original_bytes)
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}
