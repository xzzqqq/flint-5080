use clap::Parser;
use serde_json::{Value, json};
use server::config::Options;
use std::{fs, time::Duration};

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    options: Options,
}

#[test]
fn toml_cli_environment_and_engine_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("mini");
    fs::create_dir(&model).unwrap();
    let file = dir.path().join("server.toml");
    fs::write(&file,format!("model_dir = '{}'\ndraft_dir='draft'\napi_key='file'\nno_cuda_graph=true\nno_spec=true\nrequest_timeout_sec=0\nbind='localhost:1234'",model.display())).unwrap();
    let parse = |args: &[&str]| {
        Cli::parse_from(
            ["server", "--config", file.to_str().unwrap()]
                .into_iter()
                .chain(args.iter().copied()),
        )
        .options
    };
    let config = parse(&[]).resolve(None).unwrap();
    assert_eq!(config.api_key.as_deref(), Some("file"));
    assert_eq!(config.model_name, "mini");
    assert_eq!(config.temperature, 1.0);
    assert_eq!(config.default_max_tokens, 16384);
    assert_eq!(config.request_timeout, None);
    assert_eq!(
        serde_json::from_str::<Value>(&config.engine_json()).unwrap(),
        json!({"model_dir":model,"draft_model_dir":"draft","host_cache_bytes":4294967296u64,"host_cache_min_tokens":512,"max_concurrent":2,"max_context":0,"prefix_cache_slots":0,"prefill_chunk_size":2048,"spec_verify_len":8,"use_cuda_graph":false,"use_speculative":false})
    );
    let mut toml = fs::read_to_string(&file).unwrap();
    toml.push_str("\nhost_cache_mib=256\nhost_cache_min_tokens=64\nmax_concurrent=1");
    fs::write(&file, toml).unwrap();
    let cache = |args: &[&str]| {
        let cfg = parse(args).resolve(None).unwrap();
        (
            cfg.host_cache_mib,
            cfg.host_cache_min_tokens,
            cfg.max_concurrent,
        )
    };
    assert_eq!(cache(&[]), (256, 64, 1));
    assert_eq!(
        cache(&[
            "--host-cache-mib",
            "0",
            "--host-cache-min-tokens",
            "80",
            "--max-concurrent",
            "2"
        ]),
        (0, 80, 2)
    );
    for n in ["0", "3"] {
        assert!(parse(&["--max-concurrent", n]).resolve(None).is_err());
    }
    fs::write(
        model.join("generation_config.json"),
        r#"{"temperature":0.7}"#,
    )
    .unwrap();
    assert_eq!(
        parse(&[])
            .resolve(Some("env".into()))
            .unwrap()
            .api_key
            .as_deref(),
        Some("env")
    );
    let config = parse(&[
        "--draft-dir",
        "override",
        "--api-key",
        "cli",
        "--model-name",
        "alias",
        "--no-cuda-graph=false",
        "--no-spec=false",
        "--spec-verify-len",
        "4",
        "--full-kv-format",
        "bf16",
        "--vram-reserve-mib",
        "192",
        "--request-timeout-sec",
        "12",
    ])
    .resolve(Some("env".into()))
    .unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&config.engine_json()).unwrap()["vram_reserve_bytes"],
        192 << 20
    );
    assert_eq!(
        serde_json::from_str::<Value>(&config.engine_json()).unwrap()["full_kv_format"],
        "bf16"
    );
    assert_eq!(config.api_key.as_deref(), Some("cli"));
    assert_eq!(
        config.draft_dir.unwrap(),
        std::path::PathBuf::from("override")
    );
    assert_eq!(config.spec_verify_len, 4);
    assert!(parse(&["--spec-verify-len", "9"]).resolve(None).is_err());
    assert_eq!(config.temperature, 0.7);
    assert_eq!(config.model_name, "alias");
    assert!(config.use_cuda_graph && config.use_speculative);
    let cli = |flags: &[&str]| {
        Cli::parse_from(
            ["server", "--model-dir", model.to_str().unwrap()]
                .into_iter()
                .chain(flags.iter().copied()),
        )
        .options
        .resolve(None)
        .unwrap()
    };
    assert!(cli(&[]).use_speculative);
    assert!(!cli(&["--no-spec"]).use_speculative);
    assert_eq!(config.request_timeout, Some(Duration::from_secs(12)));
    assert_eq!(config.bind, "localhost:1234");
}

#[test]
#[cfg(not(feature = "link-engine"))]
fn smoke_binary() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_server"))
        .arg("--smoke")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["backend"],
        "stub"
    );
}
