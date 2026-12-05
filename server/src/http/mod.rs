mod anthropic;
mod chat;
mod responses;

use crate::{
    config::Config,
    engine_ffi::{Engine, EngineStatus, Telemetry},
    generation::{
        FinishReason, GenerationError, GenerationEvent, GenerationRequest, GenerationStream,
        ReasoningOptions, before_deadline, collect_generation, start_with_telemetry,
    },
    metrics::{self, HttpMetrics},
    parser::{ParseDelta, ToolCallDelta},
    template::ChatTemplate,
    tokenizer::Tokenizer,
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, FromRequest, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::time::Instant;
use tokio_stream::StreamExt;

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
    let (status, kind, code) = match error {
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
    };
    (
        status,
        json!({"error":{"type":kind,"code":code,"message":error.to_string()}}),
    )
}

#[cfg(all(test, not(feature = "link-engine")))]
mod tests;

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
        messages: Vec<Value>,
        tools: Option<Vec<Value>>,
        tool_choice: Option<Value>,
    ) -> GenerationRequest {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Reasoning,
    Text,
    Arguments,
}

struct OutputBlock {
    field: Field,
    call: Option<(String, String)>,
    text: String,
}

enum BlockEvent {
    Start(usize, OutputBlock),
    Delta(usize, Field, String),
    Done(usize, OutputBlock),
    Finished(FinishReason, Telemetry),
}

// Both agent protocols delimit consecutive content blocks. Keep a single
// accumulator so the done payload exactly matches the deltas sent to clients.
fn blocks(
    mut input: GenerationStream,
) -> impl futures_core::Stream<Item = Result<BlockEvent, GenerationError>> {
    async_stream::try_stream! {
        let mut active: Option<OutputBlock> = None;
        let mut index = 0;
        while let Some(event) = input.next().await {
            match event? {
                GenerationEvent::Delta(delta) => {
                    let (field, call, text) = match delta {
                        ParseDelta::Reasoning(s) => (Field::Reasoning, None, s),
                        ParseDelta::Content(s) => (Field::Text, None, s),
                        ParseDelta::ToolCall(c) => {
                            (Field::Arguments, c.id.zip(c.name), c.arguments_delta)
                        }
                    };
                    if active.as_ref().is_none_or(|b| b.field != field) || call.is_some() {
                        if let Some(block) = active.take() {
                            yield BlockEvent::Done(index, block);
                            index += 1;
                        }
                        yield BlockEvent::Start(
                            index,
                            OutputBlock {
                                field,
                                call: call.clone(),
                                text: String::new(),
                            },
                        );
                        active = Some(OutputBlock {
                            field,
                            call,
                            text: String::new(),
                        });
                    }
                    active.as_mut().unwrap().text.push_str(&text);
                    yield BlockEvent::Delta(index, field, text);
                }
                GenerationEvent::Finished {
                    finish_reason,
                    telemetry,
                } => {
                    if let Some(block) = active.take() {
                        yield BlockEvent::Done(index, block);
                    }
                    yield BlockEvent::Finished(finish_reason, telemetry);
                    return;
                }
            }
        }
        Err(GenerationError::Internal("missing terminal event".into()))?;
    }
}

async fn collect_blocks(
    stream: GenerationStream,
) -> Result<(Vec<OutputBlock>, FinishReason, Telemetry), GenerationError> {
    let mut events = Box::pin(blocks(stream));
    let mut output = Vec::new();
    while let Some(event) = events.next().await {
        match event? {
            BlockEvent::Done(_, block) => output.push(block),
            BlockEvent::Finished(reason, t) => return Ok((output, reason, t)),
            _ => {}
        }
    }
    Err(GenerationError::Internal("missing terminal event".into()))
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
