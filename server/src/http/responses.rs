use super::{
    AppState, Parameters, RequestLog, RequestMeta, append_text,
    blocks::{BlockEvent, BlockMeta, Field, blocks, collect_blocks},
    classify_error, function_call, invalid, named_event, openai_choice, string_field, text_parts,
};
use crate::{
    engine_ffi::Telemetry,
    generation::{FinishReason, GenerationError, GenerationStream, ToolChoice},
};
use axum::{
    Json,
    extract::{Request, State},
    response::{IntoResponse, Response, Sse},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    convert::Infallible,
    io,
    sync::{Arc, Mutex},
};
use tokio_stream::StreamExt;

struct HistoryEntry {
    id: String,
    messages: Arc<Vec<Value>>,
    bytes: usize,
}

#[derive(Default)]
struct Histories {
    entries: VecDeque<HistoryEntry>,
    bytes: usize,
}

pub struct ResponseStore {
    histories: Mutex<Histories>,
    byte_limit: usize,
}

impl Default for ResponseStore {
    fn default() -> Self {
        Self::with_byte_limit(64 * 1024 * 1024)
    }
}

// Measure the wire size without allocating a second copy of the history.
#[derive(Default)]
struct ByteCount(usize);

impl io::Write for ByteCount {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl ResponseStore {
    pub(super) fn with_byte_limit(byte_limit: usize) -> Self {
        Self {
            histories: Mutex::default(),
            byte_limit,
        }
    }

    fn get(&self, id: &str) -> Result<Arc<Vec<Value>>, GenerationError> {
        let mut store = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        let index = store
            .entries
            .iter()
            .position(|entry| entry.id == id)
            .ok_or_else(|| invalid("unknown previous_response_id"))?;
        let entry = store.entries.remove(index).unwrap();
        let messages = entry.messages.clone();
        store.entries.push_back(entry);
        Ok(messages)
    }

    fn insert(&self, id: String, history: Vec<Value>) {
        let mut size = ByteCount::default();
        if serde_json::to_writer(&mut size, &history).is_err() || size.0 > self.byte_limit {
            return;
        }
        let mut store = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        while store.entries.len() >= 128 || store.bytes > self.byte_limit - size.0 {
            let oldest = store.entries.pop_front().unwrap();
            store.bytes -= oldest.bytes;
        }
        store.bytes += size.0;
        store.entries.push_back(HistoryEntry {
            id,
            messages: Arc::new(history),
            bytes: size.0,
        });
    }
}

#[derive(Deserialize)]
struct ResponseRequest {
    input: Value,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    store: Option<bool>,
    #[serde(default)]
    stream: bool,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    #[serde(flatten)]
    params: Parameters,
}

// The wire protocol splits a single assistant turn into reasoning, message
// and function_call items. The template emits an EOS for each assistant turn.
fn append_items(history: &mut Vec<Value>, items: &[Value]) -> Result<(), GenerationError> {
    let mut assistant = json!({"role":"assistant"});
    for item in items {
        match item["type"].as_str() {
            Some("function_call") => {
                let call = function_call(
                    string_field(item, "call_id")?,
                    string_field(item, "name")?,
                    json!(string_field(item, "arguments")?),
                );
                if assistant["tool_calls"].is_null() {
                    assistant["tool_calls"] = json!([]);
                }
                assistant["tool_calls"].as_array_mut().unwrap().push(call);
            }
            Some("reasoning") => {
                for parts in [&item["content"], &item["summary"]] {
                    if parts.is_null() {
                        continue;
                    }
                    let text = text_parts(parts, &["reasoning_text", "summary_text", "text"])?;
                    if !text.is_empty() {
                        append_text(&mut assistant["reasoning_content"], &text);
                        break;
                    }
                }
            }
            Some("message") | None if item["role"] == "assistant" => {
                append_text(
                    &mut assistant["content"],
                    &text_parts(&item["content"], &["input_text", "output_text", "text"])?,
                );
                if let Some(reasoning) = item["reasoning_content"]
                    .as_str()
                    .or_else(|| item["reasoning"].as_str())
                {
                    append_text(&mut assistant["reasoning_content"], reasoning);
                }
            }
            _ => {
                if assistant.as_object().unwrap().len() > 1 {
                    history.push(std::mem::replace(
                        &mut assistant,
                        json!({"role":"assistant"}),
                    ));
                }
                let message = match item["type"].as_str() {
                    Some("message") | None => {
                        json!({"role":string_field(item,"role")?,"content":text_parts(&item["content"],&["input_text","output_text","text"])?})
                    }
                    Some("function_call_output") => {
                        json!({"role":"tool","tool_call_id":string_field(item,"call_id")?,"content":text_parts(&item["output"],&["input_text","output_text","text"])?})
                    }
                    _ => return Err(invalid("unsupported response input item")),
                };
                history.push(message);
            }
        }
    }
    if assistant.as_object().unwrap().len() > 1 {
        history.push(assistant);
    }
    Ok(())
}

struct ResponseOutput {
    state: Arc<AppState>,
    history: Option<Vec<Value>>,
    body: Value,
    telemetry: bool,
}
impl ResponseOutput {
    fn item_id(&self, index: usize, field: Field) -> String {
        let prefix = match field {
            Field::Reasoning => "rs",
            Field::Text => "msg",
            Field::Arguments => "fc",
        };
        format!("{prefix}_{}_{}", self.body["id"].as_str().unwrap(), index)
    }
    fn item(&self, index: usize, block: &BlockMeta, text: Option<&str>) -> Value {
        let id = self.item_id(index, block.field);
        let status = if text.is_some() {
            "completed"
        } else {
            "in_progress"
        };
        match &block.call {
            Some((call_id, name)) => {
                json!({"type":"function_call","id":id,"call_id":call_id,"name":name,"arguments":text.unwrap_or_default(),"status":status})
            }
            None => {
                let mut content = vec![];
                if let Some(text) = text {
                    content.push(part(block.field, text));
                }
                match block.field {
                    Field::Reasoning => {
                        json!({"type":"reasoning","id":id,"summary":[],"content":content,"status":status})
                    }
                    _ => {
                        json!({"type":"message","role":"assistant","id":id,"content":content,"status":status})
                    }
                }
            }
        }
    }
    fn push(&mut self, item: Value) {
        self.body["output"].as_array_mut().unwrap().push(item);
    }
    fn finish(&mut self, reason: FinishReason, t: Telemetry) -> Result<(), GenerationError> {
        let status = if reason == FinishReason::Length {
            self.body["incomplete_details"] = json!({"reason":"max_output_tokens"});
            "incomplete"
        } else {
            "completed"
        };
        self.body["status"] = json!(status);
        self.body["usage"] = json!({"input_tokens":t.prefill_tokens,"output_tokens":t.decode_tokens,
            "total_tokens":u64::from(t.prefill_tokens)+u64::from(t.decode_tokens),"input_tokens_details":{"cached_tokens":t.cached_prefix_tokens}});
        if self.telemetry {
            self.body["x_flint_telemetry"] = json!(t);
        }
        if let Some(mut history) = self.history.take() {
            append_items(&mut history, self.body["output"].as_array().unwrap())?;
            self.state
                .responses
                .insert(self.body["id"].as_str().unwrap().into(), history);
        }
        Ok(())
    }

    fn sse(mut self, stream: GenerationStream, mut log: RequestLog) -> Response {
        let events = async_stream::stream! {
            let mut sequence = 0;
            let mut frame = |kind: &str, mut data: Value| {
                data["sequence_number"] = json!(sequence);
                sequence += 1;
                Ok::<_, Infallible>(named_event(kind, data))
            };
            for kind in ["response.created", "response.in_progress"] {
                yield frame(kind, json!({"response":self.body}));
            }
            let mut events = Box::pin(blocks(stream));
            while let Some(event) = events.next().await {
                match event {
                    Ok(BlockEvent::Start(i, b)) => {
                        let item = self.item(i, &b, None);
                        yield frame(
                            "response.output_item.added",
                            json!({"output_index":i,"item":item}),
                        );
                        if b.field == Field::Text {
                            yield frame(
                                "response.content_part.added",
                                json!({"output_index":i,"item_id":item["id"],"content_index":0,"part":part(b.field,"")}),
                            );
                        }
                    }
                    Ok(BlockEvent::Delta(i, field, text)) => {
                        let (kind, data) = self.text_event(i, field, false, text);
                        yield frame(kind, data);
                    }
                    Ok(BlockEvent::Done(i, b)) => {
                        let item = self.item(i, &b.meta, Some(&b.text));
                        let (kind, mut data) = self.text_event(i, b.meta.field, true, b.text);
                        if b.meta.field == Field::Arguments {
                            data["name"] = item["name"].clone();
                        }
                        yield frame(kind, data);
                        if b.meta.field == Field::Text {
                            yield frame(
                                "response.content_part.done",
                                json!({"output_index":i,"item_id":item["id"],"content_index":0,"part":item["content"][0]}),
                            );
                        }
                        yield frame(
                            "response.output_item.done",
                            json!({"output_index":i,"item":item}),
                        );
                        self.push(item);
                    }
                    Ok(BlockEvent::Finished(reason, t)) => {
                        let kind = match self.finish(reason, t) {
                            Ok(()) => {
                                log.record(200, Some(reason), t);
                                if reason == FinishReason::Length { "response.incomplete" } else { "response.completed" }
                            }
                            Err(e) => self.fail(e, &mut log),
                        };
                        yield frame(kind, json!({"response":self.body}));
                        break;
                    }
                    Err(e) => {
                        let kind = self.fail(e, &mut log);
                        yield frame(kind, json!({"response":self.body}));
                        break;
                    }
                }
            }
        };
        Sse::new(events).into_response()
    }
    fn fail(&mut self, e: GenerationError, log: &mut RequestLog) -> &'static str {
        log.error(&e);
        let (_, kind, detail) = classify_error(&e);
        let code = detail
            .filter(|&d| d == "context_length_exceeded")
            .unwrap_or(kind);
        self.body["status"] = json!("failed");
        self.body["error"] = json!({"code":code,"message":e.to_string()});
        "response.failed"
    }
    fn text_event(
        &self,
        i: usize,
        field: Field,
        done: bool,
        text: String,
    ) -> (&'static str, Value) {
        let mut data = json!({"output_index":i,"item_id":self.item_id(i,field)});
        if field != Field::Arguments {
            data["content_index"] = json!(0);
        }
        let (kind, key) = match (field, done) {
            (Field::Arguments, true) => ("response.function_call_arguments.done", "arguments"),
            (Field::Arguments, false) => ("response.function_call_arguments.delta", "delta"),
            (Field::Text, true) => ("response.output_text.done", "text"),
            (Field::Text, false) => ("response.output_text.delta", "delta"),
            (Field::Reasoning, true) => ("response.reasoning_text.done", "text"),
            (Field::Reasoning, false) => ("response.reasoning_text.delta", "delta"),
        };
        if field == Field::Text {
            data["logprobs"] = json!([]);
        }
        data[key] = json!(text);
        (kind, data)
    }
}
fn part(field: Field, text: &str) -> Value {
    match field {
        Field::Reasoning => json!({"type":"reasoning_text","text":text}),
        _ => json!({"type":"output_text","text":text,"annotations":[],"logprobs":[]}),
    }
}

pub(super) fn tool_choice(value: &Value) -> Result<ToolChoice, GenerationError> {
    let function = value
        .get("function")
        .filter(|f| !f.is_null())
        .unwrap_or(value);
    openai_choice(value, function)
}

async fn prepare(
    s: Arc<AppState>,
    meta: &RequestMeta,
    id: &str,
    body: ResponseRequest,
) -> Result<(ResponseOutput, Telemetry, GenerationStream), GenerationError> {
    let mut history = match &body.previous_response_id {
        Some(id) => s.responses.get(id)?.as_ref().clone(),
        None => vec![],
    };
    match body.input {
        Value::String(text) => history.push(json!({"role":"user","content":text})),
        Value::Array(items) => {
            append_items(&mut history, &items)?;
        }
        _ => return Err(invalid("expected input string or array")),
    }
    let store = body.store.unwrap_or(true);
    let stored = store.then(|| history.clone());
    if let Some(instructions) = &body.instructions {
        history.insert(0, json!({"role":"system","content":instructions}));
    }
    let choice = body.tool_choice.as_ref().map(tool_choice).transpose()?;
    let has_tools = body.tools.is_some();
    let mut flat_tools = Vec::new();
    let mut tools = Vec::new();
    for mut tool in body.tools.unwrap_or_default() {
        if tool["type"] != "function" {
            return Err(invalid("expected function tool"));
        }
        let function = if tool["function"].is_object() {
            tool["function"].take()
        } else {
            tool.as_object_mut().unwrap().remove("type");
            tool
        };
        string_field(&function, "name")?;
        let mut flat = function.clone();
        flat["type"] = json!("function");
        flat_tools.push(flat);
        tools.push(json!({"type":"function","function":function}));
    }
    let req = body.params.generation(
        &s.config,
        format!("call_{}_{}", meta.created, meta.seq),
        history,
        has_tools.then_some(tools),
        choice,
    );
    let temperature = req.temperature;
    let top_p = req.top_p;
    let max_output_tokens = req.max_tokens;
    let reasoning = json!({"effort":req.reasoning_effort});
    let (snapshot, stream) = s.generate(req, meta.deadline).await?;
    let output = ResponseOutput {
        body: json!({"object":"response","id":id,"created_at":meta.created,"model":s.config.model_name,"status":"in_progress",
            "output":[],"error":null,"incomplete_details":null,"instructions":body.instructions,"previous_response_id":body.previous_response_id,
            "store":store,"usage":null,"parallel_tool_calls":true,"tools":flat_tools,"tool_choice":body.tool_choice.unwrap_or(json!("auto")),
            "temperature":temperature,"top_p":top_p,"max_output_tokens":max_output_tokens,"reasoning":reasoning,"metadata":{}}),
        state: s,
        history: stored,
        telemetry: meta.telemetry,
    };
    Ok((output, snapshot, stream))
}

pub(super) async fn respond(
    State(s): State<Arc<AppState>>,
    request: Request,
) -> Result<Response, GenerationError> {
    let meta = RequestMeta::new(&s, &request);
    let mut log = RequestLog::new(format!("resp_{}_{}", meta.created, meta.seq), &s.config);
    let body: ResponseRequest = meta.read(request, &s).await.inspect_err(|e| log.error(e))?;
    log.streaming = body.stream;
    let (mut output, snapshot, stream) = prepare(s, &meta, &log.id, body)
        .await
        .inspect_err(|e| log.error(e))?;
    log.snapshot = snapshot;
    if log.streaming {
        return Ok(output.sse(stream, log));
    }
    let (blocks, reason, t) = collect_blocks(stream).await.inspect_err(|e| log.error(e))?;
    for (i, block) in blocks.iter().enumerate() {
        output.push(output.item(i, &block.meta, Some(&block.text)));
    }
    output.finish(reason, t).inspect_err(|e| log.error(e))?;
    log.record(200, Some(reason), t);
    Ok(Json(output.body).into_response())
}
