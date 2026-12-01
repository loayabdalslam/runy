use runny_engine::model::{
    run_speculative_decode, run_speculative_decode_streaming_racore, EngineState, SparseMoEModel,
};
use runny_engine::pool::PCorePool;
use runny_engine::racore::{the1_discover, RacoreConfig};
use runny_engine::server::{run_http_server, RuntimeSession};
use runny_engine::tools::{
    python_command, resolve_asset_path, tool_grep_search, tool_inspect_rny, tool_list_files,
    tool_read_file,
};
use runny_format::ModelConfig;
use std::env;
use std::io::{self, Write};
use std::time::Instant;

fn print_help() {
    println!(
        r#"RUNNY v{} ({}/{}) — Ultra-Sparse 1.58-bit & Lossless Q4_0 CPU Inference Runtime & CLI

USAGE:
  runny <command> [options]

COMMANDS:
  bench                              Run 6.86B Sparse-MoE hardware & decode benchmark
  convert <input> -o <out.rny>       Convert Safetensors/HF/PyTorch/GGUF/ONNX/Ollama -> .rny
  convert --preset <name> -o <out>   Export preset (mini_test | ultra_sparse_7b_demo)
  inspect <file.rny>                 Inspect RNY1..RNY4 header, tensor placement, Hot-L3 budget
  run <target> -p "<prompt>"         Run inference on <.rny | preset:7b | preset:mini>
    [--max-tokens N] [--racore] [--no-spec] [--no-early-exit] [--no-oracle]
  the1 [--vars m,a] --data "..."     Run native The1 (racore) inductive law discovery
  compare [--ollama-model NAME]      Compare CPU performance (PyTorch, ORT, Ollama, RUNNY)
  terminal | repl                    Launch interactive RUNNY terminal shell + builtin tools
  serve [--port 8420] [--host IP]    Launch local HTTP+SSE Studio server for Web UI
  version | -V | --version           Print version and platform details
  help                               Show this help message"#,
        env!("CARGO_PKG_VERSION"),
        env::consts::OS,
        env::consts::ARCH
    );
}

fn cmd_bench() {
    let pool = PCorePool::new();
    let cfg = ModelConfig::ultra_sparse_7b();
    let total_params = cfg.total_parameters();
    let active_full = cfg.active_parameters_full_depth();

    println!("==================================================================");
    println!(
        "  RUNNY v{} ({}/{}) — Ultra-Sparse 7B CPU Inference Runtime",
        env!("CARGO_PKG_VERSION"),
        env::consts::OS,
        env::consts::ARCH
    );
    println!("==================================================================");
    println!(
        "Hardware : {} P-cores (active pool), {} E-cores",
        pool.topology.p_core_masks.len(),
        pool.topology.e_core_masks.len()
    );
    println!(
        "Model    : {:.2}B total params ({:.1}M active/full-depth, {} layers, {} experts Top-{})",
        total_params as f64 / 1e9,
        active_full as f64 / 1e6,
        cfg.n_layers,
        cfg.n_experts,
        cfg.top_k_experts
    );

    let t0 = Instant::now();
    println!("Allocating & packing full 6.86B 1.58-bit weights into aligned arenas...");
    let model = SparseMoEModel::new_synthetic(cfg.clone(), 512);
    let weight_gb = model.packed_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Ready in {:.2}s | Actual RAM footprint: {:.2} GB (zero-weight-sharing)",
        t0.elapsed().as_secs_f64(),
        weight_gb
    );

    let mut state = EngineState::new(&cfg, 512, 16);
    let prompt: Vec<u32> = (0..64).map(|i| (i % 16 + 100) as u32).collect();

    println!("\nRunning end-to-end 6.86B Transformer decode benchmarks (fast_i6 LUT)...\n");

    let (_g1, tel1) =
        run_speculative_decode(&pool, &model, &mut state, &prompt, 32, 0, 0.0, false, true);
    println!(
        "[1] Baseline M=1 (28 layers, no spec)        : {:>7.1} tok/s | {:>6.2} ms/pass | {:.1} layers/pass",
        tel1.tokens_per_sec,
        (tel1.elapsed_secs / tel1.forward_passes as f64) * 1e3,
        tel1.avg_layers_per_pass
    );

    let (_g2, tel2) =
        run_speculative_decode(&pool, &model, &mut state, &prompt, 64, 15, 0.0, false, true);
    println!(
        "[2] Speculative M=16 + Suffix (28 layers)    : {:>7.1} tok/s | {:>6.2} ms/pass | avg accept {:.2} tok/pass",
        tel2.tokens_per_sec,
        (tel2.elapsed_secs / tel2.forward_passes as f64) * 1e3,
        tel2.avg_accepted_per_pass
    );

    let (_g3, tel3) =
        run_speculative_decode(&pool, &model, &mut state, &prompt, 128, 15, 10.0, true, true);
    println!(
        "[3] M=16 + Early-Exit (6 layers, 16-tok)     : {:>7.1} tok/s | {:>6.2} ms/pass | avg {:.1} layers | {:.2} tok/pass",
        tel3.tokens_per_sec,
        (tel3.elapsed_secs / tel3.forward_passes as f64) * 1e3,
        tel3.avg_layers_per_pass,
        tel3.avg_accepted_per_pass
    );

    let (_g4, tel4) =
        run_speculative_decode(&pool, &model, &mut state, &prompt, 96, 15, 0.0, true, true);
    println!(
        "[4] M=16 Full 28 layers (16-tok verified)    : {:>7.1} tok/s | {:>6.2} ms/pass | {:.2} tok/pass",
        tel4.tokens_per_sec,
        (tel4.elapsed_secs / tel4.forward_passes as f64) * 1e3,
        tel4.avg_accepted_per_pass
    );
}

fn cmd_convert(args: &[String]) {
    let root = env::current_dir().unwrap();
    let script = resolve_asset_path(&root, "tools/rny_convert.py");
    let status = python_command(&root)
        .arg(script)
        .args(args)
        .status()
        .expect("Failed to invoke python tools/rny_convert.py");
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}

fn cmd_inspect(path: &str) {
    let root = env::current_dir().unwrap();
    match tool_inspect_rny(&root, path) {
        Ok(json) => println!("{json}"),
        Err(e) => {
            eprintln!("Inspect failed: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_run(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: runny run <target.rny|preset:7b|preset:mini> -p \"<prompt>\" [--racore]");
        std::process::exit(1);
    }
    let target = &args[0];
    let mut prompt = "Hello RUNNY".to_string();
    let mut max_tokens = 64usize;
    let mut speculative = true;
    let mut early_exit = false;
    let mut oracle = false;
    let mut racore = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-p" | "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--max-tokens" | "-n" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--racore" => {
                racore = true;
                i += 1;
            }
            "--no-spec" => {
                speculative = false;
                i += 1;
            }
            "--no-early-exit" => {
                early_exit = false;
                i += 1;
            }
            "--no-oracle" => {
                oracle = false;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let root = env::current_dir().unwrap();
    let mut sess = RuntimeSession::new(root);
    if let Err(e) = sess.load_target(target) {
        eprintln!("Failed to load '{target}': {e}");
        std::process::exit(1);
    }

    println!(
        "Loaded: {} | Params: {:.2}M | RAM: {:.2} MB{}",
        sess.model_name,
        sess.model.config.total_parameters() as f64 / 1e6,
        sess.model.packed_weight_bytes() as f64 / (1024.0 * 1024.0),
        if racore { " | Mode: The1 Racore" } else { "" }
    );
    let ids = sess.model.encode_prompt(&prompt);
    let draft_len = if !sess.model.is_synthetic && sess.model.lm_head.is_q4() && !oracle {
        if speculative { 4 } else { 0 }
    } else if speculative {
        15
    } else {
        0
    };
    let racore_cfg = if racore {
        RacoreConfig::balanced()
    } else {
        RacoreConfig::off()
    };
    let (gen_ids, tel) = run_speculative_decode_streaming_racore(
        &sess.pool,
        &sess.model,
        &mut sess.state,
        &ids,
        max_tokens,
        draft_len,
        if early_exit { 10.0 } else { 0.0 },
        speculative && oracle,
        true,
        racore_cfg,
        |_| true,
    );
    print!("Output: ");
    for &id in &gen_ids {
        print!("{}", sess.model.decode_token(id));
    }
    println!();
    println!(
        "Stats : {} tokens | {:.1} tok/s | {:.2} ms/pass | {:.1} avg layers | {:.2} tok/pass",
        tel.tokens_generated,
        tel.tokens_per_sec,
        (tel.elapsed_secs / tel.forward_passes.max(1) as f64) * 1e3,
        tel.avg_layers_per_pass,
        tel.avg_accepted_per_pass
    );
}

fn cmd_the1(args: &[String]) {
    let mut vars = "m,v".to_string();
    let mut data = "1,2,2; 2,3,9; 0.5,4,4; 3,1.5,3.375; 2.5,2.5,7.8125".to_string();
    let mut target = "E_k".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vars" if i + 1 < args.len() => {
                vars = args[i + 1].clone();
                i += 2;
            }
            "--data" if i + 1 < args.len() => {
                data = args[i + 1].clone();
                i += 2;
            }
            "--target" if i + 1 < args.len() => {
                target = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }
    let var_list: Vec<String> = vars.split(',').map(|s| s.trim().to_string()).collect();
    let mut x_rows = Vec::new();
    let mut y_vals = Vec::new();
    for line in data.split(';').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let nums: Vec<f64> = line
            .split(',')
            .filter_map(|p| p.trim().parse::<f64>().ok())
            .collect();
        if nums.len() >= 2 {
            y_vals.push(*nums.last().unwrap());
            x_rows.push(nums[..nums.len() - 1].to_vec());
        }
    }
    let res = the1_discover(&x_rows, &y_vals, &var_list, &target, 0.04);
    println!("The1 (racore) Symbolic World Model Discovery:");
    println!("  Equation   : {}", res.equation);
    println!("  LaTeX      : {}", res.latex);
    println!("  Train R^2  : {:.6}", res.train_r2);
    println!("  RMSE       : {:.6}", res.rmse);
    println!("  Complexity : {} (solved in {:.3} ms)", res.complexity, res.elapsed_ms);
}

fn cmd_compare(args: &[String]) {
    let root = env::current_dir().unwrap();
    let script = resolve_asset_path(&root, "tools/compare_runtimes.py");
    let status = python_command(&root)
        .arg(script)
        .args(args)
        .status()
        .expect("Failed to invoke python tools/compare_runtimes.py");
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}

fn cmd_terminal() {
    let root = env::current_dir().unwrap();
    let mut sess = RuntimeSession::new(root.clone());
    println!("==================================================================");
    println!("  RUNNY Interactive Terminal (type /help for commands, /exit quit)");
    println!("==================================================================");
    println!("Active model: {}", sess.model_name);

    let stdin = io::stdin();
    loop {
        print!("\nrunny> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).is_err() || line.is_empty() {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/exit" || trimmed == "/quit" {
            break;
        }
        if trimmed == "/help" {
            println!("Commands: /load <target>, /inspect <path.rny>, /ls [dir], /grep <q>, /read <file>, /bench, /compare, /tools, /exit");
            println!("Or type any text prompt to run inference on the loaded model.");
            continue;
        }
        if trimmed == "/tools" {
            println!("Builtin tools: list_files, read_file, grep_search, edit_file, run_terminal, inspect_rny, convert_model, benchmark_compare");
            continue;
        }
        if trimmed == "/bench" {
            cmd_bench();
            continue;
        }
        if trimmed == "/compare" {
            cmd_compare(&[]);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/load ") {
            match sess.load_target(rest.trim()) {
                Ok(j) => println!("Loaded: {j}"),
                Err(e) => println!("Error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/inspect ") {
            match tool_inspect_rny(&root, rest.trim()) {
                Ok(j) => println!("{j}"),
                Err(e) => println!("Error: {e}"),
            }
            continue;
        }
        if trimmed == "/ls" || trimmed.starts_with("/ls ") {
            let dir = trimmed.strip_prefix("/ls").unwrap_or(".").trim();
            match tool_list_files(&root, dir) {
                Ok(j) => println!("{j}"),
                Err(e) => println!("Error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/grep ") {
            match tool_grep_search(&root, rest.trim(), ".") {
                Ok(j) => println!("{j}"),
                Err(e) => println!("Error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/read ") {
            match tool_read_file(&root, rest.trim(), 1, 80) {
                Ok(j) => println!("{j}"),
                Err(e) => println!("Error: {e}"),
            }
            continue;
        }

        // Direct prompt execution
        let ids = sess.model.encode_prompt(trimmed);
        let (gen_ids, tel) = run_speculative_decode(
            &sess.pool,
            &sess.model,
            &mut sess.state,
            &ids,
            48,
            8,
            0.0,
            false,
            true,
        );
        for &id in &gen_ids {
            print!("{}", sess.model.decode_token(id));
        }
        println!(
            "\n[{} tokens | {:.1} tok/s | {:.2} ms/pass | {:.1} layers]",
            tel.tokens_generated,
            tel.tokens_per_sec,
            (tel.elapsed_secs / tel.forward_passes.max(1) as f64) * 1e3,
            tel.avg_layers_per_pass
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        cmd_bench();
        return;
    }

    match args[1].as_str() {
        "bench" => cmd_bench(),
        "convert" => cmd_convert(&args[2..]),
        "inspect" => {
            if args.len() < 3 {
                eprintln!("Usage: runny inspect <file.rny>");
                std::process::exit(1);
            }
            cmd_inspect(&args[2]);
        }
        "run" => cmd_run(&args[2..]),
        "the1" => cmd_the1(&args[2..]),
        "compare" => cmd_compare(&args[2..]),
        "terminal" | "repl" => cmd_terminal(),
        "serve" => {
            let mut port = 8420u16;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(8420);
                        i += 2;
                    }
                    "--host" if i + 1 < args.len() => {
                        env::set_var("RUNNY_HOST", &args[i + 1]);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let root = env::current_dir().unwrap();
            if let Err(e) = run_http_server(root, port) {
                eprintln!("Server error: {e}");
                std::process::exit(1);
            }
        }
        "version" | "-V" | "--version" => {
            println!(
                "runny {} ({}/{})",
                env!("CARGO_PKG_VERSION"),
                env::consts::OS,
                env::consts::ARCH
            );
        }
        "help" | "-h" | "--help" => print_help(),
        other => {
            eprintln!("Unknown command: {other}");
            print_help();
            std::process::exit(1);
        }
    }
}
