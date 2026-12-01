//! Pure-Rust HTTP/1.1 + SSE server powering the RUNNY Antigravity/Gemini Studio UI.

use crate::model::{run_speculative_decode_streaming_racore, EngineState, SparseMoEModel};
use crate::pool::PCorePool;
use crate::racore::RacoreConfig;
use crate::tools::{
    json_escape, python_command, resolve_asset_path, tool_edit_file, tool_grep_search,
    tool_inspect_rny, tool_list_files, tool_read_file, tool_run_terminal, tool_the1_discover,
};
use runny_format::ModelConfig;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};

pub struct RuntimeSession {
    pub pool: PCorePool,
    pub model_name: String,
    pub model: SparseMoEModel,
    pub state: EngineState,
    pub workspace_root: PathBuf,
}

impl RuntimeSession {
    pub fn new(workspace_root: PathBuf) -> Self {
        let pool = PCorePool::new();
        let default_real = workspace_root.join("models/qwen2.5-0.5b-instruct.rny");
        if default_real.exists() {
            if let Ok(model) = SparseMoEModel::from_rny_file(&default_real, 512) {
                let state = EngineState::new(&model.config, 512, 16);
                return Self {
                    pool,
                    model_name: "models/qwen2.5-0.5b-instruct.rny".to_string(),
                    model,
                    state,
                    workspace_root,
                };
            }
        }
        let cfg = ModelConfig::mini_test();
        let model = SparseMoEModel::new_synthetic(cfg.clone(), 512);
        let state = EngineState::new(&cfg, 512, 16);
        Self {
            pool,
            model_name: "preset:mini_test (instant)".to_string(),
            model,
            state,
            workspace_root,
        }
    }

    pub fn load_target(&mut self, target: &str) -> Result<String, String> {
        let trimmed = target.trim();
        if trimmed == "preset:ultra_sparse_7b" || trimmed == "7b" {
            let cfg = ModelConfig::ultra_sparse_7b();
            let model = SparseMoEModel::new_synthetic(cfg.clone(), 512);
            let state = EngineState::new(&cfg, 512, 16);
            self.model = model;
            self.state = state;
            self.model_name = "preset:ultra_sparse_7b (6.86B / 1.64 GB)".to_string();
        } else if trimmed == "preset:sparse_7b" {
            let cfg = ModelConfig::sparse_7b_runny();
            let model = SparseMoEModel::new_synthetic(cfg.clone(), 512);
            let state = EngineState::new(&cfg, 512, 16);
            self.model = model;
            self.state = state;
            self.model_name = "preset:sparse_7b (6.96B / 1.68 GB)".to_string();
        } else if trimmed == "preset:mini_test" || trimmed == "mini" {
            let cfg = ModelConfig::mini_test();
            let model = SparseMoEModel::new_synthetic(cfg.clone(), 512);
            let state = EngineState::new(&cfg, 512, 16);
            self.model = model;
            self.state = state;
            self.model_name = "preset:mini_test".to_string();
        } else {
            let p = if Path::new(trimmed).is_absolute() {
                PathBuf::from(trimmed)
            } else {
                self.workspace_root.join(trimmed)
            };
            let model = SparseMoEModel::from_rny_file(&p, 512).map_err(|e| e.to_string())?;
            let state = EngineState::new(&model.config, 512, 16);
            self.model = model;
            self.state = state;
            self.model_name = trimmed.to_string();
        }
        Ok(self.system_json())
    }

    pub fn system_json(&self) -> String {
        let cfg = &self.model.config;
        let ram_mb = self.model.packed_weight_bytes() as f64 / (1024.0 * 1024.0);
        let simd = if cfg!(target_arch = "x86_64") {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    "AVX2"
                } else {
                    "Scalar"
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                "Scalar"
            }
        } else {
            std::env::consts::ARCH
        };
        format!(
            "{{\"version\":\"{}\",\"os\":\"{}\",\"arch\":\"{}\",\"simd\":\"{}\",\"p_cores\":{},\"e_cores\":{},\"model_name\":\"{}\",\"source_format\":\"{}\",\"total_params\":{},\"active_params_full\":{},\"ram_mb\":{:.2},\"n_layers\":{},\"n_experts\":{},\"d_model\":{},\"vocab_size\":{},\"tools\":[\"list_files\",\"read_file\",\"grep_search\",\"edit_file\",\"run_terminal\",\"inspect_rny\",\"convert_model\",\"benchmark_compare\",\"the1_discover\"]}}",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            simd,
            self.pool.topology.p_core_masks.len(),
            self.pool.topology.e_core_masks.len(),
            json_escape(&self.model_name),
            json_escape(&self.model.source_format),
            cfg.total_parameters(),
            cfg.active_parameters_full_depth(),
            ram_mb,
            cfg.n_layers,
            cfg.n_experts,
            cfg.d_model,
            cfg.vocab_size
        )
    }
}

/// Minimal reliable JSON string/number/bool extractor for flat request objects.
fn json_get_str(body: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = body.find(&needle)?;
    let rest = &body[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after[1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => {
                if let Some(esc) = chars.next() {
                    match esc {
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        other => out.push(other),
                    }
                }
            }
            other => out.push(other),
        }
    }
    None
}

fn json_get_bool(body: &str, key: &str, default: bool) -> bool {
    let needle = format!("\"{key}\"");
    let Some(pos) = body.find(&needle) else {
        return default;
    };
    let rest = &body[pos + needle.len()..];
    let Some(colon) = rest.find(':') else {
        return default;
    };
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("true") {
        true
    } else if after.starts_with("false") {
        false
    } else {
        default
    }
}

fn json_get_usize(body: &str, key: &str, default: usize) -> usize {
    let needle = format!("\"{key}\"");
    let Some(pos) = body.find(&needle) else {
        return default;
    };
    let rest = &body[pos + needle.len()..];
    let Some(colon) = rest.find(':') else {
        return default;
    };
    let after = rest[colon + 1..].trim_start();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<usize>().unwrap_or(default)
}

fn send_http(mut stream: TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn send_sse_event(stream: &mut TcpStream, event: &str, data_json: &str) -> std::io::Result<()> {
    let msg = format!("event: {event}\ndata: {data_json}\n\n");
    stream.write_all(msg.as_bytes())?;
    stream.flush()
}

fn scan_models_json(root: &Path) -> String {
    let mut files = Vec::new();
    fn walk(dir: &Path, root: &Path, out: &mut Vec<String>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if name == "target" || name == ".git" {
                continue;
            }
            if p.is_dir() {
                walk(&p, root, out);
            } else {
                let lower = name.to_lowercase();
                if lower.ends_with(".rny")
                    || lower.ends_with(".safetensors")
                    || lower.ends_with(".gguf")
                    || lower.ends_with(".onnx")
                    || lower.ends_with(".pt")
                    || lower.ends_with(".bin")
                {
                    let rel = p
                        .strip_prefix(root)
                        .unwrap_or(&p)
                        .to_string_lossy()
                        .replace('\\', "/");
                    let size_mb = entry
                        .metadata()
                        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                        .unwrap_or(0.0);
                    out.push(format!(
                        "{{\"path\":\"{}\",\"size_mb\":{:.2}}}",
                        json_escape(&rel),
                        size_mb
                    ));
                }
            }
        }
    }
    walk(root, root, &mut files);
    format!(
        "{{\"presets\":[\"preset:mini_test\",\"preset:ultra_sparse_7b\",\"preset:sparse_7b\"],\"files\":[{}]}}",
        files.join(",")
    )
}

fn handle_client(mut stream: TcpStream, session: Arc<Mutex<RuntimeSession>>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() || request_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() {
            return;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("Content-Length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    let mut body_buf = vec![0u8; content_length.min(4 * 1024 * 1024)];
    if content_length > 0 && reader.read_exact(&mut body_buf).is_err() {
        return;
    }
    let body = String::from_utf8_lossy(&body_buf).into_owned();

    if method == "OPTIONS" {
        let hdr = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(hdr.as_bytes());
        return;
    }

    let root = {
        let guard = session.lock().unwrap();
        guard.workspace_root.clone()
    };

    // Static UI assets
    if method == "GET" && (path == "/" || path == "/index.html") {
        let html = fs::read(resolve_asset_path(&root, "ui/index.html"))
            .unwrap_or_else(|_| b"<h1>RUNNY UI not found in ui/index.html</h1>".to_vec());
        send_http(stream, "200 OK", "text/html; charset=utf-8", &html);
        return;
    }
    if method == "GET" && path == "/styles.css" {
        let css = fs::read(resolve_asset_path(&root, "ui/styles.css")).unwrap_or_default();
        send_http(stream, "200 OK", "text/css; charset=utf-8", &css);
        return;
    }
    if method == "GET" && path == "/app.js" {
        let js = fs::read(resolve_asset_path(&root, "ui/app.js")).unwrap_or_default();
        send_http(
            stream,
            "200 OK",
            "application/javascript; charset=utf-8",
            &js,
        );
        return;
    }

    if method == "GET" && path == "/api/system" {
        let json = session.lock().unwrap().system_json();
        send_http(stream, "200 OK", "application/json", json.as_bytes());
        return;
    }

    if method == "GET" && path == "/api/models" {
        let json = scan_models_json(&root);
        send_http(stream, "200 OK", "application/json", json.as_bytes());
        return;
    }

    if method == "GET" && path == "/api/hf/local" {
        let script = resolve_asset_path(&root, "tools/hf_manager.py");
        let out = python_command(&root)
            .arg(script)
            .arg("--scan")
            .current_dir(&root)
            .output();
        match out {
            Ok(o) if o.status.success() => {
                send_http(stream, "200 OK", "application/json", &o.stdout);
            }
            Ok(o) => {
                let err = String::from_utf8_lossy(&o.stderr);
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&err)).as_bytes(),
                );
            }
            Err(e) => {
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())).as_bytes(),
                );
            }
        }
        return;
    }

    if method == "POST" && path == "/api/hf/download" {
        let repo_id = json_get_str(&body, "repo_id").unwrap_or_default();
        let output = json_get_str(&body, "output").unwrap_or_else(|| {
            let slug = repo_id.split('/').last().unwrap_or("model").to_lowercase();
            format!("models/{slug}.rny")
        });
        let quant = json_get_str(&body, "quant").unwrap_or_else(|| "auto".to_string());
        let hot_layers = json_get_usize(&body, "hot_layers", 2);

        let _ = stream.set_nodelay(true);
        let sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if stream.write_all(sse_hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }

        if repo_id.trim().is_empty() {
            let _ = send_sse_event(&mut stream, "error", "{\"error\":\"repo_id is required\"}");
            return;
        }

        let hf_script = resolve_asset_path(&root, "tools/hf_manager.py");
        let mut child = match python_command(&root)
            .arg("-u")
            .arg(hf_script)
            .args([
                "--download",
                repo_id.trim(),
                "-o",
                &output,
                "--quant",
                &quant,
                "--hot-layers",
                &hot_layers.to_string(),
            ])
            .current_dir(&root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let _ = send_sse_event(
                    &mut stream,
                    "error",
                    &format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())),
                );
                return;
            }
        };

        if let Some(stdout) = child.stdout.take() {
            let mut r = BufReader::new(stdout);
            let mut line = String::new();
            while r.read_line(&mut line).unwrap_or(0) > 0 {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    let _ = send_sse_event(&mut stream, "progress", trimmed);
                }
                line.clear();
            }
        }

        let status = child.wait();
        if let Ok(st) = status {
            if !st.success() {
                let mut err_str = String::new();
                if let Some(mut se) = child.stderr.take() {
                    let _ = se.read_to_string(&mut err_str);
                }
                let _ = send_sse_event(
                    &mut stream,
                    "error",
                    &format!("{{\"error\":\"{}\"}}", json_escape(&err_str)),
                );
            }
        }
        let _ = send_sse_event(&mut stream, "done", "{}");
        return;
    }

    if method == "POST" && path == "/api/load" {
        let target = json_get_str(&body, "model").unwrap_or_else(|| "preset:mini_test".to_string());
        let res = session.lock().unwrap().load_target(&target);
        match res {
            Ok(json) => send_http(stream, "200 OK", "application/json", json.as_bytes()),
            Err(err) => send_http(
                stream,
                "400 Bad Request",
                "application/json",
                format!("{{\"error\":\"{}\"}}", json_escape(&err)).as_bytes(),
            ),
        }
        return;
    }

    if method == "POST" && path == "/api/convert" {
        let preset = json_get_str(&body, "preset");
        let hf_repo = json_get_str(&body, "hf_repo");
        let input = json_get_str(&body, "input");
        let quant = json_get_str(&body, "quant").unwrap_or_else(|| "auto".to_string());
        let output =
            json_get_str(&body, "output").unwrap_or_else(|| "models/converted.rny".to_string());
        let hot_layers = json_get_usize(&body, "hot_layers", 2);

        let conv_script = resolve_asset_path(&root, "tools/rny_convert.py");
        let mut cmd = python_command(&root);
        cmd.arg(conv_script);
        if let Some(pr) = preset.filter(|s| !s.is_empty()) {
            cmd.args(["--preset", &pr]);
        } else if let Some(hf) = hf_repo.filter(|s| !s.is_empty()) {
            cmd.args(["--hf", &hf, "--quant", &quant]);
        } else if let Some(inp) = input.filter(|s| !s.is_empty()) {
            cmd.args([&inp, "--quant", &quant]);
        }
        cmd.args([
            "-o",
            &output,
            "--hot-layers",
            &hot_layers.to_string(),
            "--json",
        ]);
        cmd.current_dir(&root);

        match cmd.output() {
            Ok(out) if out.status.success() => {
                send_http(stream, "200 OK", "application/json", &out.stdout);
            }
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr);
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&err)).as_bytes(),
                );
            }
            Err(e) => {
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())).as_bytes(),
                );
            }
        }
        return;
    }

    if method == "POST" && path == "/api/compare_suite" {
        let suite_script = resolve_asset_path(&root, "tools/compare_suite.py");
        let mut child = match python_command(&root)
            .arg(suite_script)
            .current_dir(&root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())).as_bytes(),
                );
                return;
            }
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(body.as_bytes());
        }
        match child.wait_with_output() {
            Ok(o) if o.status.success() => {
                send_http(stream, "200 OK", "application/json", &o.stdout);
            }
            Ok(o) => {
                let err = String::from_utf8_lossy(&o.stderr);
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&err)).as_bytes(),
                );
            }
            Err(e) => {
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())).as_bytes(),
                );
            }
        }
        return;
    }

    if method == "POST" && path == "/api/compare" {
        let cmp_script = resolve_asset_path(&root, "tools/compare_runtimes.py");
        let out = python_command(&root)
            .arg(cmp_script)
            .arg("--json")
            .current_dir(&root)
            .output();
        match out {
            Ok(o) if o.status.success() => {
                send_http(stream, "200 OK", "application/json", &o.stdout);
            }
            Ok(o) => {
                let err = String::from_utf8_lossy(&o.stderr);
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&err)).as_bytes(),
                );
            }
            Err(e) => {
                send_http(
                    stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())).as_bytes(),
                );
            }
        }
        return;
    }

    if method == "POST" && path == "/api/tool" {
        let tool = json_get_str(&body, "tool").unwrap_or_default();
        let res = match tool.as_str() {
            "list_files" => {
                let p = json_get_str(&body, "path").unwrap_or_else(|| ".".to_string());
                tool_list_files(&root, &p)
            }
            "read_file" => {
                let p = json_get_str(&body, "path").unwrap_or_default();
                let start = json_get_usize(&body, "start", 1);
                let end = json_get_usize(&body, "end", 0);
                tool_read_file(&root, &p, start, end)
            }
            "grep_search" => {
                let q = json_get_str(&body, "query").unwrap_or_default();
                let p = json_get_str(&body, "path").unwrap_or_else(|| ".".to_string());
                tool_grep_search(&root, &q, &p)
            }
            "edit_file" => {
                let p = json_get_str(&body, "path").unwrap_or_default();
                let t = json_get_str(&body, "target").unwrap_or_default();
                let r = json_get_str(&body, "replacement").unwrap_or_default();
                tool_edit_file(&root, &p, &t, &r)
            }
            "run_terminal" => {
                let c = json_get_str(&body, "command").unwrap_or_default();
                tool_run_terminal(&root, &c)
            }
            "inspect_rny" => {
                let p = json_get_str(&body, "path").unwrap_or_default();
                tool_inspect_rny(&root, &p)
            }
            "the1_discover" => {
                let vars = json_get_str(&body, "vars").unwrap_or_else(|| "m,v".to_string());
                let rows = json_get_str(&body, "data").unwrap_or_else(|| "1,2,2; 2,3,9; 0.5,4,4; 3,1.5,3.375; 2.5,2.5,7.8125".to_string());
                let target = json_get_str(&body, "target").unwrap_or_else(|| "E_k".to_string());
                tool_the1_discover(&vars, &rows, &target)
            }
            _ => Err(format!("Unknown builtin tool: {tool}")),
        };
        match res {
            Ok(json) => send_http(stream, "200 OK", "application/json", json.as_bytes()),
            Err(err) => send_http(
                stream,
                "400 Bad Request",
                "application/json",
                format!("{{\"error\":\"{}\"}}", json_escape(&err)).as_bytes(),
            ),
        }
        return;
    }

    if method == "POST" && path == "/api/generate" {
        let prompt = json_get_str(&body, "prompt").unwrap_or_else(|| "hello".to_string());
        let max_tokens = json_get_usize(&body, "max_tokens", 64).clamp(8, 512);
        let speculative = json_get_bool(&body, "speculative", true);
        let early_exit = json_get_bool(&body, "early_exit", true);
        let fast_i6 = json_get_bool(&body, "fast_i6", true);
        let racore_on = json_get_bool(&body, "racore", false);
        let agent_tools = json_get_bool(&body, "agent_tools", true);
        let high_accept_sim = json_get_bool(&body, "high_accept_sim", true);

        let _ = stream.set_nodelay(true);
        let sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if stream.write_all(sse_hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }

        // Stage 1: Thinking
        let _ = send_sse_event(
            &mut stream,
            "stage",
            &format!(
                "{{\"stage\":\"thinking\",\"label\":\"THINKING\",\"detail\":\"Tokenizing prompt & preparing P-core AVX2 LUT arena ({})\"}}",
                json_escape(&prompt)
            ),
        );

        // Optional Builtin Agent Tools pipeline (runs real workspace tools!)
        if agent_tools {
            let keyword = prompt
                .split_whitespace()
                .max_by_key(|w| w.len())
                .unwrap_or("runny");
            let _ = send_sse_event(
                &mut stream,
                "stage",
                &format!(
                    "{{\"stage\":\"grep\",\"label\":\"GREP\",\"detail\":\"Searching workspace for '{}'\"}}",
                    json_escape(keyword)
                ),
            );
            if let Ok(grep_res) = tool_grep_search(&root, keyword, ".") {
                let _ = send_sse_event(
                    &mut stream,
                    "tool",
                    &format!(
                        "{{\"tool\":\"grep_search\",\"query\":\"{}\",\"result\":{}}}",
                        json_escape(keyword),
                        grep_res
                    ),
                );
            }

            let _ = send_sse_event(
                &mut stream,
                "stage",
                "{\"stage\":\"read\",\"label\":\"READ\",\"detail\":\"Inspecting Cargo.toml & active workspace artifacts\"}",
            );
            if let Ok(read_res) = tool_read_file(&root, "Cargo.toml", 1, 20) {
                let _ = send_sse_event(
                    &mut stream,
                    "tool",
                    &format!("{{\"tool\":\"read_file\",\"path\":\"Cargo.toml\",\"result\":{read_res}}}"),
                );
            }
        }

        let _ = send_sse_event(
            &mut stream,
            "stage",
            "{\"stage\":\"edit\",\"label\":\"EDIT\",\"detail\":\"Running RUNNY 1.58-bit speculative forward pass\"}",
        );

        // Execute real inference and stream every generated token live over SSE.
        let mut tok_idx = 0usize;
        let tel = {
            let mut guard = session.lock().unwrap();
            let RuntimeSession {
                pool,
                model,
                state,
                ..
            } = &mut *guard;
            let model_ref: &SparseMoEModel = &*model;
            let prompt_ids = model_ref.encode_prompt(&prompt);
            // For real Q4 models, SuffixDrafter proposes up to 4 tokens ONLY when a real trigram matches (0 overhead otherwise).
            let draft_len = if !model_ref.is_synthetic && model_ref.lm_head.is_q4() {
                if speculative { 4 } else { 0 }
            } else if speculative {
                15
            } else {
                0
            };
            // Never run synthetic oracle on real trained models (keeps inference 100% lossless).
            let use_oracle = model_ref.is_synthetic && speculative && high_accept_sim;
            let ee_thresh = if model_ref.is_synthetic && early_exit {
                10.0
            } else if early_exit {
                0.02
            } else {
                0.0
            };
            let racore_cfg = if racore_on {
                RacoreConfig::balanced()
            } else {
                RacoreConfig::off()
            };
            let (_gen_ids, tel) = run_speculative_decode_streaming_racore(
                pool,
                model_ref,
                state,
                &prompt_ids,
                max_tokens,
                draft_len,
                ee_thresh,
                use_oracle,
                fast_i6,
                racore_cfg,
                |tok_id| {
                    let txt = model_ref.decode_token(tok_id);
                    let ok = send_sse_event(
                        &mut stream,
                        "token",
                        &format!(
                            "{{\"index\":{},\"id\":{},\"text\":\"{}\"}}",
                            tok_idx,
                            tok_id,
                            json_escape(&txt)
                        ),
                    )
                    .is_ok();
                    tok_idx += 1;
                    ok
                },
            );
            tel
        };

        let ms_per_pass = (tel.elapsed_secs / tel.forward_passes.max(1) as f64) * 1000.0;
        let _ = send_sse_event(
            &mut stream,
            "stats",
            &format!(
                "{{\"tokens\":{},\"passes\":{},\"tok_per_sec\":{:.1},\"ms_per_pass\":{:.2},\"avg_layers\":{:.1},\"avg_accept\":{:.2}}}",
                tel.tokens_generated,
                tel.forward_passes,
                tel.tokens_per_sec,
                ms_per_pass,
                tel.avg_layers_per_pass,
                tel.avg_accepted_per_pass
            ),
        );
        let _ = send_sse_event(
            &mut stream,
            "stage",
            &format!(
                "{{\"stage\":\"done\",\"label\":\"DONE\",\"detail\":\"Emitted {} tokens at {:.1} tok/s\"}}",
                tel.tokens_generated, tel.tokens_per_sec
            ),
        );
        let _ = send_sse_event(&mut stream, "done", "{}");
        return;
    }

    send_http(stream, "404 Not Found", "text/plain", b"Not Found");
}

pub fn run_http_server(workspace_root: PathBuf, port: u16) -> std::io::Result<()> {
    let host = std::env::var("RUNNY_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    let session = Arc::new(Mutex::new(RuntimeSession::new(workspace_root)));
    println!(
        "RUNNY v{} ({}/{}) Studio Server listening on http://{addr}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("Press Ctrl+C to stop.");

    for stream in listener.incoming().flatten() {
        let sess = session.clone();
        std::thread::spawn(move || handle_client(stream, sess));
    }
    Ok(())
}
