mod anthropic;
mod blocks;
mod chat;
mod responses;

use crate::{
    config::Config,
    engine_ffi::{Engine, EngineStatus, Telemetry},
    generation::{
        FinishReason, GenerationError, GenerationRequest, GenerationStream, ToolChoice,
        before_deadline, start_with_telemetry,
    },
    metrics::{self, HttpMetrics},
    template::ChatTemplate,
    tokenizer::Tokenizer,
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, FromRequest, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response, sse::Event},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::time::Instant;

pub struct AppState {
    pub responses: ResponseStore,
    pub metrics: HttpMetrics,
    pub config: Config,
    pub engine: Arc<Engine>,
    pub tokenizer: Arc<Tokenizer>,
    pub template: Arc<ChatTemplate>,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let v1 = Router::new()
        .route("/models", get(models))
        .route("/chat/completions", post(chat::chat))
        .route("/responses", post(responses::respond))
        .route("/messages", post(anthropic::messages))
        .route("/messages/count_tokens", post(anthropic::count_tokens))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize));
    Router::new()
        .nest("/v1", v1)
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/ready", get(ready))
        .route("/metrics", get(metrics::scrape))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            metrics::count,
        ))
        .layer(middleware::from_fn(cors))
        .with_state(state)
}

async fn authorize(State(s): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    if let Some(key) = &s.config.api_key {
        let bearer = req
            .headers()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split_once(' '));
        if !bearer
            .is_some_and(|(scheme, token)| scheme.eq_ignore_ascii_case("bearer") && token == key)
            && req
                .headers()
                .get("x-api-key")
                .is_none_or(|v| v.as_bytes() != key.as_bytes())
        {
            if req
                .extensions()
                .get::<axum::extract::OriginalUri>()
                .is_some_and(|uri| uri.path().starts_with("/v1/messages"))
            {
                return anthropic::error_response(StatusCode::UNAUTHORIZED, "Invalid API key");
            }
            let error = json!({
                "message": "Invalid API key",
                "type": "authentication_error",
                "code": "invalid_api_key"
            });
            return (StatusCode::UNAUTHORIZED, Json(json!({"error": error}))).into_response();
        }
    }
    next.run(req).await
}

async fn ready(State(s): State<Arc<AppState>>) -> Response {
    match s
        .engine
        .stats_json()
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
    {
        Some(engine) => Json(json!({"status":"ready","model":s.config.model_name,"engine":engine}))
            .into_response(),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"unavailable"})),
        )
            .into_response(),
    }
}
async fn models(State(s): State<Arc<AppState>>) -> Json<Value> {
    let stats = s
        .engine
        .stats_json()
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok());
    Json(model_list(&s.config.model_name, stats.as_ref()))
}

fn model_list(name: &str, stats: Option<&Value>) -> Value {
    let mut model = json!({"id":name,"object":"model","created":0,"owned_by":"flint-5080"});
    if let Some(n) = stats
        .and_then(|s| s["max_context"].as_u64())
        .filter(|&n| n > 0)
    {
        model["context_window"] = json!(n);
        model["max_model_len"] = json!(n);
    }
    json!({"object":"list","data":[model]})
}

async fn cors(req: Request, next: Next) -> Response {
    let mut response = if req.method() == axum::http::Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let headers = response.headers_mut();
    headers.insert("access-control-allow-origin", "*".parse().unwrap());
    headers.insert("access-control-allow-headers", "*".parse().unwrap());
    headers.insert(
        "access-control-allow-methods",
        "GET, POST, OPTIONS".parse().unwrap(),
    );
    response
}

struct RequestMeta {
    deadline: Option<Instant>,
    telemetry: bool,
    created: u64,
    seq: u64,
}
impl RequestMeta {
    fn new(state: &AppState, request: &Request) -> Self {
        static SEQUENCE: AtomicU64 = AtomicU64::new(1);
        let deadline = state
            .config
            .request_timeout
            .and_then(|d| Instant::now().checked_add(d));
        let telemetry = request
            .headers()
            .get("x-flint-telemetry")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        Self {
            deadline,
            telemetry,
            created,
            seq,
        }
    }
    async fn read<T: serde::de::DeserializeOwned>(
        &self,
        request: Request,
        state: &Arc<AppState>,
    ) -> Result<T, GenerationError> {
        let Json(body) = before_deadline(self.deadline, Json::<T>::from_request(request, state))
            .await?
            .map_err(|e| {
                if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
                    GenerationError::PayloadTooLarge(e.body_text())
                } else {
                    invalid(e.body_text())
                }
            })?;
        Ok(body)
    }
}

struct RequestLog {
    id: String,
    model: String,
    streaming: bool,
    snapshot: Telemetry,
    logged: bool,
}

impl RequestLog {
    fn new(id: String, cfg: &Config) -> Self {
        Self {
            id,
            model: cfg.model_name.clone(),
            streaming: false,
            snapshot: Telemetry::default(),
            logged: false,
        }
    }

    fn record(&mut self, status: u16, reason: Option<FinishReason>, t: Telemetry) {
        self.logged = true;
        tracing::info!(
            req_id = %self.id, model = %self.model, stream = self.streaming,
            prompt_tokens = t.prefill_tokens, cached_tokens = t.cached_prefix_tokens,
            decode_tokens = t.decode_tokens, prefill_ms = t.prefill_ms, decode_ms = t.decode_ms,
            finish_reason = ?reason, status, "generation request"
        );
    }

    fn error(&mut self, error: &GenerationError) {
        let t = match error {
            GenerationError::Engine(e) => e.telemetry,
            _ => self.snapshot,
        };
        self.record(classify_error(error).0.as_u16(), None, t);
    }
}

impl Drop for RequestLog {
    fn drop(&mut self) {
        if !self.logged {
            self.record(499, None, self.snapshot);
        }
    }
}

fn named_choice(object: &Value) -> Result<ToolChoice, GenerationError> {
    object["name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(|s| ToolChoice::Function(s.into()))
        .ok_or_else(|| invalid("invalid tool_choice"))
}

fn openai_choice(value: &Value, function: &Value) -> Result<ToolChoice, GenerationError> {
    match value.as_str() {
        Some("auto") => Ok(ToolChoice::Auto),
        Some("none") => Ok(ToolChoice::None),
        Some("required") => Ok(ToolChoice::Required),
        None if value["type"] == "function" => named_choice(function),
        _ => Err(invalid("invalid tool_choice")),
    }
}

fn invalid(message: impl Into<String>) -> GenerationError {
    GenerationError::Validation(message.into())
}

fn function_call(id: &str, name: &str, args: Value) -> Value {
    json!({"id":id,"type":"function","function":{"name":name,"arguments":args}})
}

fn append_text(value: &mut Value, text: &str) {
    if let Value::String(existing) = value {
        existing.push_str(text);
    } else {
        *value = json!(text);
    }
}

fn text_parts(content: &Value, kinds: &[&str]) -> Result<String, GenerationError> {
    if let Some(text) = content.as_str() {
        return Ok(text.into());
    }
    content
        .as_array()
        .ok_or_else(|| invalid("expected text or content parts"))?
        .iter()
        .map(|part| {
            part["text"]
                .as_str()
                .filter(|_| {
                    part["type"]
                        .as_str()
                        .is_some_and(|kind| kinds.contains(&kind))
                })
                .ok_or_else(|| invalid("expected a text content part"))
        })
        .collect()
}

fn named_event(kind: &str, mut data: Value) -> Event {
    data["type"] = json!(kind);
    Event::default().event(kind).data(data.to_string())
}

pub use responses::ResponseStore;

impl IntoResponse for GenerationError {
    fn into_response(self) -> Response {
        let (status, body) = error_body(&self);
        (status, Json(body)).into_response()
    }
}

fn error_body(error: &GenerationError) -> (StatusCode, Value) {
    let (status, kind, code) = classify_error(error);
    (
        status,
        json!({"error":{"type":kind,"code":code,"message":error.to_string()}}),
    )
}

fn classify_error(error: &GenerationError) -> (StatusCode, &'static str, Option<&'static str>) {
    match error {
        GenerationError::Internal(_) => (StatusCode::INTERNAL_SERVER_ERROR, "server_error", None),
        GenerationError::PayloadTooLarge(_) => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            Some("payload_too_large"),
        ),
        GenerationError::Timeout => (StatusCode::GATEWAY_TIMEOUT, "timeout_error", None),
        GenerationError::Engine(e) if e.status == EngineStatus::ContextOverflow => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("context_length_exceeded"),
        ),
        GenerationError::Engine(e) if e.status != EngineStatus::InvalidInput => {
            (StatusCode::INTERNAL_SERVER_ERROR, "server_error", None)
        }
        _ => (StatusCode::BAD_REQUEST, "invalid_request_error", None),
    }
}

#[cfg(all(test, not(feature = "link-engine")))]
mod tests;

#[derive(Default, Deserialize)]
struct ReasoningOptions {
    reasoning_effort: Option<Value>,
    reasoning: Option<Value>,
    enable_thinking: Option<bool>,
    thinking: Option<Value>,
}

impl ReasoningOptions {
    fn effort(self) -> Option<Value> {
        self.reasoning_effort
            .filter(|v| !v.is_null())
            .or_else(|| {
                self.reasoning?
                    .get("effort")
                    .filter(|v| !v.is_null())
                    .cloned()
            })
            .or_else(|| (self.enable_thinking == Some(false)).then(|| json!("none")))
            .or_else(|| {
                let thinking = self.thinking?;
                Some(json!(match thinking["type"].as_str()? {
                    "disabled" => "none",
                    "enabled" => match thinking["budget_tokens"].as_u64() {
                        Some(0..=1024) => "low",
                        Some(1025..=4096) => "medium",
                        _ => "high",
                    },
                    _ => return None,
                }))
            })
    }
}

#[derive(Default, Deserialize)]
struct Parameters {
    #[serde(flatten)]
    reasoning: ReasoningOptions,
    #[serde(alias = "max_output_tokens")]
    max_completion_tokens: Option<u32>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    seed: Option<u64>,
}
impl Parameters {
    fn generation(
        self,
        cfg: &Config,
        call_id_prefix: String,
        mut messages: Vec<Value>,
        tools: Option<Vec<Value>>,
        tool_choice: Option<ToolChoice>,
    ) -> GenerationRequest {
        for message in &mut messages {
            if message["role"] == "developer" {
                message["role"] = json!("system");
            } else if message["role"] == "assistant"
                && message["reasoning_content"].is_null()
                && message["reasoning"].as_str().is_some_and(|s| !s.is_empty())
            {
                message["reasoning_content"] = message["reasoning"].clone();
            }
        }
        GenerationRequest {
            call_id_prefix,
            messages,
            tools,
            tool_choice,
            reasoning_effort: self.reasoning.effort(),
            max_tokens: self
                .max_completion_tokens
                .or(self.max_tokens)
                .unwrap_or(cfg.default_max_tokens),
            temperature: self.temperature.unwrap_or(cfg.temperature),
            top_p: self.top_p.unwrap_or(1.0),
            top_k: self.top_k.unwrap_or(0),
            seed: self.seed.unwrap_or(0),
            max_stop_strings: 4,
            stop_strings: vec![],
        }
    }
}

impl AppState {
    async fn generate(
        &self,
        req: GenerationRequest,
        deadline: Option<Instant>,
    ) -> Result<(Telemetry, GenerationStream), GenerationError> {
        let (_, snapshot, stream) = start_with_telemetry(
            self.engine.clone(),
            self.tokenizer.clone(),
            self.template.clone(),
            req,
            deadline,
        )
        .await?;
        Ok((snapshot, stream))
    }
}

fn string_field<'a>(object: &'a Value, key: &str) -> Result<&'a str, GenerationError> {
    object[key]
        .as_str()
        .ok_or_else(|| invalid(format!("expected string field {key}")))
}
