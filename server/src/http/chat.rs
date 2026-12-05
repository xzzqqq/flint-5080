use super::{AppState, Parameters, RequestLog, RequestMeta, function_call, openai_choice};
use crate::{
    config::Config,
    engine_ffi::Telemetry,
    generation::{
        FinishReason, GenerationError, GenerationEvent, GenerationRequest, GenerationStream,
        ToolChoice, collect_generation,
    },
    parser::{ParseDelta, ToolCallDelta},
};
use axum::{
    Json,
    extract::{Request, State},
    response::{IntoResponse, Response, Sse, sse::Event},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{convert::Infallible, sync::Arc};
use tokio_stream::StreamExt;

impl Serialize for FinishReason {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(match self {
            Self::Stop | Self::StopSequence(_) => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        })
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}
#[derive(Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    #[serde(flatten)]
    params: Parameters,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    stop: Option<Stop>,
    n: Option<u32>,
}
pub(super) fn tool_choice(value: &Value) -> Result<ToolChoice, GenerationError> {
    openai_choice(value, &value["function"])
}

impl ChatRequest {
    fn generation(
        self,
        cfg: &Config,
        call_id_prefix: String,
    ) -> Result<GenerationRequest, GenerationError> {
        if self.model.as_ref().is_some_and(|m| m.trim().is_empty())
            || self.n.is_some_and(|n| n != 1)
        {
            return Err(GenerationError::Validation(
                "model must be non-empty and n must equal 1".into(),
            ));
        }
        let mut req = self.params.generation(
            cfg,
            call_id_prefix,
            self.messages,
            self.tools,
            self.tool_choice.as_ref().map(tool_choice).transpose()?,
        );
        req.stop_strings = match self.stop {
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(v)) => v,
            None => vec![],
        };
        Ok(req)
    }
}

struct Completion {
    log: RequestLog,
    created: u64,
    telemetry: bool,
    include_usage: bool,
}
impl Completion {
    fn frame(&self, choices: Value) -> Value {
        let object = if self.log.streaming {
            "chat.completion.chunk"
        } else {
            "chat.completion"
        };
        json!({"id":self.log.id,"object":object,"model":self.log.model,"created":self.created,"choices":choices})
    }
    fn usage(&self, body: &mut Value, t: Telemetry) {
        body["usage"] = json!({
            "prompt_tokens": t.prefill_tokens,
            "completion_tokens": t.decode_tokens,
            "total_tokens": u64::from(t.prefill_tokens) + u64::from(t.decode_tokens),
            "prompt_tokens_details": {"cached_tokens": t.cached_prefix_tokens}
        });
        if self.telemetry {
            body["x_flint_telemetry"] = json!(t);
        }
    }
    fn chunk(&self, delta: Value, reason: Option<FinishReason>) -> Value {
        self.frame(json!([{"index":0,"delta":delta,"finish_reason":reason}]))
    }
    fn sse(mut self, mut stream: GenerationStream) -> Response {
        let events = async_stream::stream! {
            yield Ok::<_, Infallible>(sse_event(self.chunk(json!({"role": "assistant"}), None)));
            while let Some(event) = stream.next().await {
                match event {
                    Ok(GenerationEvent::Delta(delta)) => {
                        let delta = match delta {
                            ParseDelta::Content(s) => json!({"content": s}),
                            ParseDelta::Reasoning(s) => json!({"reasoning_content": s}),
                            ParseDelta::ToolCall(c) => json!({"tool_calls": [tool_delta(c)]}),
                        };
                        yield Ok(sse_event(self.chunk(delta, None)));
                    }
                    Ok(GenerationEvent::Finished { finish_reason, telemetry }) => {
                        self.log.record(200, Some(finish_reason), telemetry);
                        yield Ok(sse_event(self.chunk(json!({}), Some(finish_reason))));
                        if self.telemetry || self.include_usage {
                            let mut body = self.frame(json!([]));
                            self.usage(&mut body, telemetry);
                            yield Ok(sse_event(body));
                        }
                        break;
                    }
                    Err(e) => {
                        self.log.error(&e);
                        let (_, body) = super::error_body(&e);
                        drop(stream);
                        yield Ok(sse_event(body));
                        break;
                    }
                }
            }
            yield Ok(Event::default().data("[DONE]"));
        };
        Sse::new(events).into_response()
    }
}
fn sse_event(body: Value) -> Event {
    Event::default().data(body.to_string())
}
fn tool_delta(c: ToolCallDelta) -> Value {
    let mut call = json!({"index":c.index,"function":{"arguments":c.arguments_delta}});
    if let Some(id) = c.id {
        call["id"] = json!(id);
        call["type"] = json!("function");
        call["function"]["name"] = json!(c.name);
    }
    call
}

pub(super) async fn chat(State(s): State<Arc<AppState>>, request: Request) -> Response {
    let meta = RequestMeta::new(&s, &request);
    let RequestMeta { created, seq, .. } = meta;
    let mut completion = Completion {
        log: RequestLog::new(format!("chatcmpl-{created}-{seq}"), &s.config),
        created,
        telemetry: meta.telemetry,
        include_usage: false,
    };
    let generate = async {
        let body: ChatRequest = meta.read(request, &s).await?;
        completion.log.streaming = body.stream;
        completion.include_usage = body
            .stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage);
        let req = body.generation(&s.config, format!("call_{created}_{seq}"))?;
        let (snapshot, stream) = s.generate(req, meta.deadline).await?;
        completion.log.snapshot = snapshot;
        Ok::<_, GenerationError>(stream)
    };
    let result = match generate.await {
        Ok(stream) if completion.log.streaming => return completion.sse(stream),
        Ok(stream) => collect_generation(stream).await,
        Err(e) => Err(e),
    };
    match result {
        Ok((msg, reason, t)) => {
            let mut message = json!({"role":"assistant","content":msg.content});
            if let Some(text) = msg.reasoning_content {
                message["reasoning_content"] = json!(text);
            }
            if !msg.tool_calls.is_empty() {
                message["tool_calls"] = json!(
                    msg.tool_calls
                        .into_iter()
                        .map(|c| function_call(&c.id, &c.name, json!(c.arguments)))
                        .collect::<Vec<_>>()
                );
            }
            let mut body =
                completion.frame(json!([{"index":0,"message":message,"finish_reason":reason}]));
            completion.usage(&mut body, t);
            completion.log.record(200, Some(reason), t);
            Json(body).into_response()
        }
        Err(e) => {
            completion.log.error(&e);
            e.into_response()
        }
    }
}
