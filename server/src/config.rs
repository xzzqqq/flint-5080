use crate::BoxError;
use clap::Args;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, io::ErrorKind, path::PathBuf, time::Duration};

#[derive(Clone, Copy, clap::ValueEnum, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum FullKvFormat {
    Bf16,
    Nvfp4,
}

#[derive(Args, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    #[arg(long)]
    #[serde(skip)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub bind: Option<String>,
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    #[arg(long)]
    pub draft_dir: Option<PathBuf>,
    #[arg(long)]
    pub model_name: Option<String>,
    #[arg(long)]
    pub api_key: Option<String>,
    #[arg(long)]
    pub host_cache_mib: Option<u32>,
    #[arg(long)]
    pub host_cache_min_tokens: Option<u32>,
    #[arg(long)]
    pub max_concurrent: Option<u32>,
    #[arg(long)]
    pub max_context: Option<u32>,
    #[arg(long)]
    pub prefill_chunk_size: Option<u32>,
    #[arg(long)]
    pub prefix_cache_slots: Option<u32>,
    #[arg(long, value_enum)]
    pub full_kv_format: Option<FullKvFormat>,
    #[arg(long)]
    pub spec_verify_len: Option<u32>,
    /// MiB to keep free when sizing the engine KV arena.
    #[arg(long)]
    pub vram_reserve_mib: Option<u32>,
    #[arg(long, num_args=0..=1, require_equals=true, default_missing_value="true")]
    pub no_cuda_graph: Option<bool>,
    #[arg(long, num_args=0..=1, require_equals=true, default_missing_value="true")]
    pub no_spec: Option<bool>,
    #[arg(long)]
    pub default_max_tokens: Option<u32>,
    #[arg(long)]
    pub request_timeout_sec: Option<u64>,
    #[arg(long)]
    pub log_level: Option<String>,
}

pub struct Config {
    pub bind: String,
    pub model_dir: PathBuf,
    pub draft_dir: Option<PathBuf>,
    pub model_name: String,
    pub api_key: Option<String>,
    pub host_cache_mib: u32,
    pub host_cache_min_tokens: u32,
    pub max_concurrent: u32,
    pub max_context: u32,
    pub prefill_chunk_size: u32,
    pub prefix_cache_slots: u32,
    pub full_kv_format: Option<FullKvFormat>,
    pub spec_verify_len: u32,
    pub vram_reserve_mib: Option<u32>,
    pub use_cuda_graph: bool,
    pub use_speculative: bool,
    pub default_max_tokens: u32,
    pub request_timeout: Option<Duration>,
    pub log_level: String,
    pub temperature: f32,
}

impl Options {
    pub fn resolve(self, env_api_key: Option<String>) -> Result<Config, BoxError> {
        let file: Options = match self.config {
            Some(path) => toml::from_str(&fs::read_to_string(path)?)?,
            None => Options::default(),
        };
        let model_dir = self
            .model_dir
            .or(file.model_dir)
            .ok_or("model_dir is required")?;
        let model_name = self
            .model_name
            .or(file.model_name)
            .or_else(|| {
                model_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(String::from)
            })
            .or_else(|| {
                model_dir
                    .canonicalize()
                    .ok()?
                    .file_name()?
                    .to_str()
                    .map(String::from)
            })
            .ok_or("model_dir has no basename; set model_name")?;
        let temperature = match fs::read(model_dir.join("generation_config.json")) {
            Ok(bytes) => serde_json::from_slice::<Value>(&bytes)?["temperature"]
                .as_f64()
                .unwrap_or(1.0) as f32,
            Err(e) if e.kind() == ErrorKind::NotFound => 1.0,
            Err(e) => return Err(e.into()),
        };
        let seconds = self
            .request_timeout_sec
            .or(file.request_timeout_sec)
            .unwrap_or(1800);
        let spec_verify_len = self.spec_verify_len.or(file.spec_verify_len).unwrap_or(8);
        if !(2..=8).contains(&spec_verify_len) {
            return Err("spec_verify_len must be in [2, 8]".into());
        }
        let max_concurrent = self.max_concurrent.or(file.max_concurrent).unwrap_or(2);
        if !(1..=2).contains(&max_concurrent) {
            return Err("max_concurrent must be in [1, 2]".into());
        }
        Ok(Config {
            max_concurrent,
            host_cache_min_tokens: self
                .host_cache_min_tokens
                .or(file.host_cache_min_tokens)
                .unwrap_or(512),
            host_cache_mib: self.host_cache_mib.or(file.host_cache_mib).unwrap_or(4096),
            spec_verify_len,
            full_kv_format: self.full_kv_format.or(file.full_kv_format),
            vram_reserve_mib: self.vram_reserve_mib.or(file.vram_reserve_mib),
            bind: self
                .bind
                .or(file.bind)
                .unwrap_or_else(|| "127.0.0.1:8080".into()),
            model_dir,
            draft_dir: self.draft_dir.or(file.draft_dir),
            model_name,
            temperature,
            api_key: self.api_key.or(env_api_key).or(file.api_key),
            max_context: self.max_context.or(file.max_context).unwrap_or(0),
            prefill_chunk_size: self
                .prefill_chunk_size
                .or(file.prefill_chunk_size)
                .unwrap_or(2048),
            prefix_cache_slots: self
                .prefix_cache_slots
                .or(file.prefix_cache_slots)
                .unwrap_or(0),
            use_speculative: !self.no_spec.or(file.no_spec).unwrap_or(false),
            use_cuda_graph: !self.no_cuda_graph.or(file.no_cuda_graph).unwrap_or(false),
            default_max_tokens: self
                .default_max_tokens
                .or(file.default_max_tokens)
                .unwrap_or(16384),
            request_timeout: (seconds != 0).then(|| Duration::from_secs(seconds)),
            log_level: self
                .log_level
                .or(file.log_level)
                .unwrap_or_else(|| "info".into()),
        })
    }
}

impl Config {
    pub fn engine_json(&self) -> String {
        let mut config = json!({"model_dir": self.model_dir, "draft_model_dir": self.draft_dir.as_deref().unwrap_or(std::path::Path::new("")), "max_context": self.max_context,
            "host_cache_bytes": u64::from(self.host_cache_mib) << 20, "host_cache_min_tokens":self.host_cache_min_tokens, "max_concurrent": self.max_concurrent,
            "prefill_chunk_size": self.prefill_chunk_size, "prefix_cache_slots": self.prefix_cache_slots,
            "spec_verify_len": self.spec_verify_len, "use_speculative": self.use_speculative, "use_cuda_graph": self.use_cuda_graph});
        if let Some(format) = self.full_kv_format {
            config["full_kv_format"] = json!(format);
        }
        if let Some(mib) = self.vram_reserve_mib {
            config["vram_reserve_bytes"] = json!(u64::from(mib) << 20);
        }
        config.to_string()
    }
}
