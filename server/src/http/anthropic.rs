use super::{
    AppState, Parameters, RequestLog, RequestMeta, append_text,
    blocks::{BlockEvent, CompletedBlock, Field, blocks, collect_blocks},
    classify_error, function_call, invalid, named_choice, named_event, string_field, text_parts,
};
use crate::{
    engine_ffi::Telemetry,
    generation::{FinishReason, GenerationError, GenerationRequest, ToolChoice, encode_prompt},
};
use axum::{
    Json,
    extract::{Request, State},
    http::StatusCode,
    response::{IntoResponse, Response, Sse},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{convert::Infallible, sync::Arc};
use tokio_stream::StreamExt;

pub(super) struct AnthropicError(GenerationError);

impl From<GenerationError> for AnthropicError {
    fn from(error: GenerationError) -> Self {
        Self(error)
    }
}

fn error_envelope(status: StatusCode, message: &str) -> Value {
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE => "invalid_request_error",
        StatusCode::GATEWAY_TIMEOUT => "timeout_error",
        _ => "api_error",
    };
    json!({"type":"error","error":{"type":kind,"message":message}})
}

pub(super) fn error_response(status: StatusCode, message: &str) -> Response {
    (status, Json(error_envelope(status, message))).into_response()
}

impl IntoResponse for AnthropicError {
    fn into_response(self) -> Response {
        error_response(classify_error(&self.0).0, &self.0.to_string())
    }
}

#[derive(Deserialize)]
struct MessagesRequest {
    system: Option<Value>,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(flatten)]
    params: Parameters,
}

fn translate_message(message: &Value, out: &mut Vec<Value>) -> Result<(), GenerationError> {
    let role = string_field(message, "role")?;
    if !matches!(role, "user" | "assistant" | "developer" | "system") {
        return Err(invalid("invalid message role"));
    }
    if message["content"].is_string() {
        out.push(message.clone());
        return Ok(());
    }
    let blocks = message["content"]
        .as_array()
        .ok_or_else(|| invalid("expected message content blocks"))?;
    let mut current = json!({"role":role});
    for b in blocks {
        match b["type"].as_str() {
            Some("tool_result") if role == "user" => {
                if current.get("content").is_some() {
                    out.push(std::mem::replace(&mut current, json!({"role":role})));
                }
                let content = if b["content"].is_null() {
                    String::new()
                } else {
                    text_parts(&b["content"], &["text"])?
                };
                out.push(json!({"role":"tool","tool_call_id":string_field(b,"tool_use_id")?,"content":content}));
            }
            Some("tool_use") if role == "assistant" => {
                if !b["input"].is_object() {
                    return Err(invalid("expected tool input object"));
                }
                let call = function_call(
                    string_field(b, "id")?,
                    string_field(b, "name")?,
                    b["input"].clone(),
                );
                if current["tool_calls"].is_null() {
                    current["tool_calls"] = json!([]);
                }
                current["tool_calls"].as_array_mut().unwrap().push(call);
            }
            Some("text") | Some("thinking") => {
                let (src, dst) = if b["type"] == "text" {
                    ("text", "content")
                } else {
                    ("thinking", "reasoning_content")
                };
                append_text(&mut current[dst], string_field(b, src)?);
            }
            _ => return Err(invalid("unsupported message block")),
        }
    }
    if blocks.is_empty() || current.as_object().unwrap().len() > 1 {
        out.push(current);
    }
    Ok(())
}

fn translate_tool(tool: Value) -> Result<Value, GenerationError> {
    let name = string_field(&tool, "name")?;
    Ok(
        json!({"type":"function","function":{"name":name,"description":tool["description"],"parameters":tool["input_schema"]}}),
    )
}

pub(super) fn tool_choice(value: &Value) -> Result<ToolChoice, GenerationError> {
    match value["type"].as_str() {
        Some("auto") => Ok(ToolChoice::Auto),
        Some("none") => Ok(ToolChoice::None),
        Some("any") => Ok(ToolChoice::Required),
        Some("tool") => named_choice(value),
        _ => Err(invalid("invalid tool_choice")),
    }
}

impl MessagesRequest {
    fn generation(
        self,
        s: &AppState,
        meta: &RequestMeta,
    ) -> Result<GenerationRequest, GenerationError> {
        let mut messages = Vec::new();
        if self.messages.is_empty() {
            return Err(invalid("messages must be non-empty"));
        }
        if let Some(system) = self.system {
            messages.push(json!({"role":"system","content":text_parts(&system,&["text"])?}));
        }
        for msg in &self.messages {
            translate_message(msg, &mut messages)?;
        }
        let tools = self
            .tools
            .map(|tools| {
                tools
                    .into_iter()
                    .map(translate_tool)
                    .collect::<Result<_, _>>()
            })
            .transpose()?;
        let choice = self.tool_choice.as_ref().map(tool_choice).transpose()?;
        let mut req = self.params.generation(
            &s.config,
            format!("toolu_{}_{}", meta.created, meta.seq),
            messages,
            tools,
            choice,
        );
        req.stop_strings = self.stop_sequences;
        req.max_stop_strings = 16;
        Ok(req)
    }
}

pub(super) async fn count_tokens(
    State(s): State<Arc<AppState>>,
    request: Request,
) -> Result<Json<Value>, AnthropicError> {
    let meta = RequestMeta::new(&s, &request);
    let body: MessagesRequest = meta.read(request, &s).await?;
    let req = body.generation(&s, &meta)?;
    let (_, ids) =
        encode_prompt(s.tokenizer.clone(), s.template.clone(), req, meta.deadline).await?;
    Ok(Json(json!({"input_tokens":ids.len()})))
}

fn usage(t: Telemetry) -> Value {
    json!({"input_tokens":t.prefill_tokens.saturating_sub(t.cached_prefix_tokens),"output_tokens":t.decode_tokens,"cache_read_input_tokens":t.cached_prefix_tokens})
}

fn content(block: CompletedBlock, reason: FinishReason) -> Result<Value, GenerationError> {
    Ok(match block.meta.call {
        Some((id, name)) => {
            let input = match serde_json::from_str::<Value>(&block.text) {
                Ok(value) if value.is_object() => value,
                Err(e) if e.is_eof() && reason == FinishReason::Length => json!({}),
                _ => {
                    return Err(GenerationError::Internal(
                        "model emitted invalid tool input".into(),
                    ));
                }
            };
            json!({"type":"tool_use","id":id,"name":name,"input":input})
        }
        None if block.meta.field == Field::Reasoning => {
            json!({"type":"thinking","thinking":block.text})
        }
        None => json!({"type":"text","text":block.text}),
    })
}

fn stop(reason: FinishReason, sequences: &[String]) -> Value {
    let name = match reason {
        FinishReason::Stop => "end_turn",
        FinishReason::Length => "max_tokens",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::StopSequence(i) => {
            return json!({"stop_reason":"stop_sequence","stop_sequence":sequences[i]});
        }
    };
    json!({"stop_reason":name,"stop_sequence":null})
}

pub(super) async fn messages(
    State(s): State<Arc<AppState>>,
    request: Request,
) -> Result<Response, AnthropicError> {
    let meta = RequestMeta::new(&s, &request);
    let mut log = RequestLog::new(format!("msg_{}_{}", meta.created, meta.seq), &s.config);
    let body: MessagesRequest = meta.read(request, &s).await.inspect_err(|e| log.error(e))?;
    log.streaming = body.stream;
    let req = body.generation(&s, &meta).inspect_err(|e| log.error(e))?;
    let sequences = req.stop_strings.clone();
    let (snapshot, stream) = s
        .generate(req, meta.deadline)
        .await
        .inspect_err(|e| log.error(e))?;
    log.snapshot = snapshot;
    let mut message = json!({"id":log.id,"type":"message","model":s.config.model_name,"role":"assistant","content":[],"stop_reason":null,"stop_sequence":null,"usage":usage(snapshot)});
    if !log.streaming {
        let (blocks, reason, t) = collect_blocks(stream).await.inspect_err(|e| log.error(e))?;
        message["content"] = json!(
            blocks
                .into_iter()
                .map(|block| content(block, reason))
                .collect::<Result<Vec<_>, _>>()
                .inspect_err(|e| log.error(e))?
        );
        let stop = stop(reason, &sequences);
        message["stop_reason"] = stop["stop_reason"].clone();
        message["stop_sequence"] = stop["stop_sequence"].clone();
        message["usage"] = usage(t);
        log.record(200, Some(reason), t);
        return Ok(Json(message).into_response());
    }
    message["usage"]["output_tokens"] = json!(0);
    let events = async_stream::stream! {
        yield Ok::<_, Infallible>(named_event("message_start", json!({"message":message})));
        let mut events = Box::pin(blocks(stream));
        while let Some(event) = events.next().await {
            let (kind, data) = match event {
                Ok(BlockEvent::Start(i, b)) => {
                    let block = match b.call {
                        Some((id, name)) => json!({"type":"tool_use","id":id,"name":name,"input":{}}),
                        None if b.field == Field::Reasoning => json!({"type":"thinking","thinking":""}),
                        None => json!({"type":"text","text":""}),
                    };
                    (
                        "content_block_start",
                        json!({"index":i,"content_block":block}),
                    )
                }
                Ok(BlockEvent::Delta(i, field, s)) => {
                    let delta = match field {
                        Field::Arguments => json!({"type":"input_json_delta","partial_json":s}),
                        Field::Reasoning => json!({"type":"thinking_delta","thinking":s}),
                        Field::Text => json!({"type":"text_delta","text":s}),
                    };
                    ("content_block_delta", json!({"index":i,"delta":delta}))
                }
                Ok(BlockEvent::Done(i, _)) => ("content_block_stop", json!({"index":i})),
                Ok(BlockEvent::Finished(reason, t)) => {
                    log.record(200, Some(reason), t);
                    yield Ok(named_event(
                        "message_delta",
                        json!({"delta":stop(reason,&sequences),"usage":usage(t)}),
                    ));
                    yield Ok(named_event("message_stop", json!({})));
                    break;
                }
                Err(e) => {
                    log.error(&e);
                    yield Ok(named_event(
                        "error",
                        error_envelope(classify_error(&e).0, &e.to_string()),
                    ));
                    break;
                }
            };
            yield Ok(named_event(kind, data));
        }
    };
    Ok(Sse::new(events).into_response())
}
