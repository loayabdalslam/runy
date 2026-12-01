//! Workspace-scoped Builtin Tools for RUNNY CLI, Agent Mode, and Studio UI.

use runny_format::{read_rny_header, TensorPlacement};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

pub fn resolve_workspace_path(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let trimmed = rel.trim();
    let p = Path::new(trimmed);
    if p.is_absolute() {
        let canon_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let canon_p = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        if canon_p.starts_with(&canon_root) {
            return Ok(canon_p);
        }
        return Err("Absolute path outside workspace is not allowed".to_string());
    }
    let mut out = root.to_path_buf();
    for comp in p.components() {
        match comp {
            Component::Normal(c) => out.push(c),
            Component::CurDir => {}
            Component::ParentDir => {
                if out != root {
                    out.pop();
                }
            }
            _ => return Err("Invalid path component".to_string()),
        }
    }
    Ok(out)
}

pub fn tool_list_files(root: &Path, rel: &str) -> Result<String, String> {
    let dir = if rel.trim().is_empty() || rel.trim() == "." {
        root.to_path_buf()
    } else {
        resolve_workspace_path(root, rel)?
    };
    let entries = fs::read_dir(&dir).map_err(|e| e.to_string())?;
    let mut items = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == "target" || name == ".git" {
            continue;
        }
        let meta = entry.metadata();
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        items.push(format!(
            "{{\"name\":\"{}\",\"is_dir\":{},\"size\":{}}}",
            json_escape(&name),
            is_dir,
            size
        ));
    }
    items.sort();
    Ok(format!("[{}]", items.join(",")))
}

pub fn tool_read_file(root: &Path, rel: &str, start: usize, end: usize) -> Result<String, String> {
    let p = resolve_workspace_path(root, rel)?;
    let content = fs::read_to_string(&p).map_err(|e| e.to_string())?;
    let lines: Vec<&str> = content.lines().collect();
    let s = start.saturating_sub(1).min(lines.len());
    let e = if end == 0 {
        lines.len().min(s + 200)
    } else {
        end.min(lines.len())
    };
    let slice = lines[s..e].join("\n");
    Ok(format!(
        "{{\"path\":\"{}\",\"total_lines\":{},\"start\":{},\"end\":{},\"content\":\"{}\"}}",
        json_escape(rel),
        lines.len(),
        s + 1,
        e,
        json_escape(&slice)
    ))
}

pub fn tool_grep_search(root: &Path, query: &str, rel_dir: &str) -> Result<String, String> {
    if query.trim().is_empty() {
        return Ok("[]".to_string());
    }
    let dir = if rel_dir.trim().is_empty() || rel_dir.trim() == "." {
        root.to_path_buf()
    } else {
        resolve_workspace_path(root, rel_dir)?
    };
    let q_lower = query.to_lowercase();
    let mut matches = Vec::new();
    visit_grep(&dir, root, &q_lower, &mut matches);
    Ok(format!("[{}]", matches.join(",")))
}

fn visit_grep(dir: &Path, root: &Path, q_lower: &str, out: &mut Vec<String>) {
    if out.len() >= 40 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= 40 {
            return;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == "target" || name == ".git" || name.ends_with(".rny") {
            continue;
        }
        if path.is_dir() {
            visit_grep(&path, root, q_lower, out);
        } else if let Ok(text) = fs::read_to_string(&path) {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            for (idx, line) in text.lines().enumerate() {
                if line.to_lowercase().contains(q_lower) {
                    out.push(format!(
                        "{{\"file\":\"{}\",\"line\":{},\"text\":\"{}\"}}",
                        json_escape(&rel),
                        idx + 1,
                        json_escape(line.trim())
                    ));
                    if out.len() >= 40 {
                        return;
                    }
                }
            }
        }
    }
}

pub fn tool_edit_file(root: &Path, rel: &str, target: &str, replacement: &str) -> Result<String, String> {
    let p = resolve_workspace_path(root, rel)?;
    if target.is_empty() {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&p, replacement).map_err(|e| e.to_string())?;
        return Ok(format!(
            "{{\"status\":\"written\",\"path\":\"{}\"}}",
            json_escape(rel)
        ));
    }
    let content = fs::read_to_string(&p).map_err(|e| e.to_string())?;
    if !content.contains(target) {
        return Err("Target text not found in file".to_string());
    }
    let updated = content.replacen(target, replacement, 1);
    fs::write(&p, updated).map_err(|e| e.to_string())?;
    Ok(format!(
        "{{\"status\":\"edited\",\"path\":\"{}\"}}",
        json_escape(rel)
    ))
}

/// Returns a cross-platform `Command` for running Python scripts (`python3` on Linux/macOS, `python` on Windows).
pub fn python_command(root: &Path) -> Command {
    if let Ok(custom) = std::env::var("RUNNY_PYTHON") {
        if !custom.trim().is_empty() {
            return Command::new(custom);
        }
    }
    #[cfg(target_os = "windows")]
    let candidates = [
        root.join(".venv/Scripts/python.exe"),
        PathBuf::from("python"),
        PathBuf::from("python3"),
    ];
    #[cfg(not(target_os = "windows"))]
    let candidates = [
        root.join(".venv/bin/python3"),
        root.join(".venv/bin/python"),
        PathBuf::from("python3"),
        PathBuf::from("python"),
    ];
    for cand in candidates {
        if cand.is_absolute() && !cand.exists() {
            continue;
        }
        if Command::new(&cand)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Command::new(cand);
        }
    }
    #[cfg(target_os = "windows")]
    return Command::new("python");
    #[cfg(not(target_os = "windows"))]
    return Command::new("python3");
}

/// Resolves a workspace asset path (e.g. `tools/rny_convert.py`, `ui/index.html`) checking
/// `root` first, then `RUNNY_HOME`, then next to the `runny` executable.
pub fn resolve_asset_path(root: &Path, rel: &str) -> PathBuf {
    let direct = root.join(rel);
    if direct.exists() {
        return direct;
    }
    if let Ok(home) = std::env::var("RUNNY_HOME") {
        let p = PathBuf::from(home).join(rel);
        if p.exists() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            let p = anc.join(rel);
            if p.exists() {
                return p;
            }
        }
    }
    direct
}

pub fn tool_run_terminal(root: &Path, command: &str) -> Result<String, String> {
    #[cfg(target_os = "windows")]
    let out = Command::new("powershell")
        .args(["-NoProfile", "-Command", command])
        .current_dir(root)
        .output()
        .map_err(|e| e.to_string())?;
    #[cfg(not(target_os = "windows"))]
    let out = {
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".to_string());
        Command::new(shell)
            .args(["-c", command])
            .current_dir(root)
            .output()
            .map_err(|e| e.to_string())?
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let code = out.status.code().unwrap_or(-1);
    Ok(format!(
        "{{\"exit_code\":{},\"stdout\":\"{}\",\"stderr\":\"{}\"}}",
        code,
        json_escape(&stdout),
        json_escape(&stderr)
    ))
}

pub fn tool_the1_discover(vars_csv: &str, rows_semicolon: &str, target_name: &str) -> Result<String, String> {
    let vars: Vec<String> = vars_csv
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let mut x_rows = Vec::new();
    let mut y_vals = Vec::new();
    for line in rows_semicolon.split(';').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let nums: Vec<f64> = line
            .split(',')
            .filter_map(|p| p.trim().parse::<f64>().ok())
            .collect();
        if nums.len() >= 2 {
            y_vals.push(*nums.last().unwrap());
            x_rows.push(nums[..nums.len() - 1].to_vec());
        }
    }
    if x_rows.is_empty() {
        return Err("Provide observation rows as 'x1,x2,y; x1,x2,y; ...'".to_string());
    }
    let res = crate::racore::the1_discover(
        &x_rows,
        &y_vals,
        &vars,
        if target_name.trim().is_empty() { "y" } else { target_name.trim() },
        0.04,
    );
    Ok(format!(
        "{{\"equation\":\"{}\",\"latex\":\"{}\",\"train_r2\":{:.6},\"rmse\":{:.6},\"complexity\":{},\"elapsed_ms\":{:.3}}}",
        json_escape(&res.equation),
        json_escape(&res.latex),
        res.train_r2,
        res.rmse,
        res.complexity,
        res.elapsed_ms
    ))
}

pub fn tool_inspect_rny(root: &Path, rel: &str) -> Result<String, String> {
    let p = resolve_workspace_path(root, rel)?;
    let (hdr, descs) = read_rny_header(&p).map_err(|e| e.to_string())?;
    let mut hot_bytes = 0u64;
    let mut cold_bytes = 0u64;
    for d in &descs {
        if d.placement == TensorPlacement::HotL3 {
            hot_bytes += d.byte_len;
        } else {
            cold_bytes += d.byte_len;
        }
    }
    let cfg = &hdr.config;
    Ok(format!(
        "{{\"version\":{},\"source_format\":\"{}\",\"tensors\":{},\"vocab_len\":{},\"total_params\":{},\"d_model\":{},\"n_layers\":{},\"n_experts\":{},\"hot_l3_mb\":{:.2},\"cold_dram_mb\":{:.2}}}",
        hdr.version,
        json_escape(&hdr.source_format),
        hdr.n_tensors,
        hdr.vocab.len(),
        cfg.total_parameters(),
        cfg.d_model,
        cfg.n_layers,
        cfg.n_experts,
        hot_bytes as f64 / (1024.0 * 1024.0),
        cold_bytes as f64 / (1024.0 * 1024.0)
    ))
}
