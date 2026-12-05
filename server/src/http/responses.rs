use super::*;
use std::{collections::VecDeque, sync::Mutex};

#[derive(Default)]
pub struct ResponseStore(Mutex<VecDeque<(String, Arc<Vec<Value>>)>>);
impl ResponseStore {
    fn get(&self, id: &str) -> Result<Arc<Vec<Value>>, GenerationError> {
        let mut entries = self.0.lock().unwrap();
        let index = entries
            .iter()
            .position(|(key, _)| key == id)
            .ok_or_else(|| invalid("unknown previous_response_id"))?;
        let entry = entries.remove(index).unwrap();
        let messages = entry.1.clone();
        entries.push_back(entry);
        Ok(messages)
    }
    fn insert(&self, id: String, history: Vec<Value>) {
        let mut entries = self.0.lock().unwrap();
        if entries.len() == 128 {
            entries.pop_front();
        }
        entries.push_back((id, Arc::new(history)));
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
                if let Some(parts) = item
                    .get("content")
                    .filter(|v| !v.is_null())
                    .or_else(|| item.get("summary"))
                {
                    append_text(
                        &mut assistant["reasoning_content"],
                        &text_parts(parts, &["reasoning_text", "summary_text", "text"])?,
                    );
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
    fn item(&self, index: usize, block: &OutputBlock, done: bool) -> Value {
        let id = self.item_id(index, block.field);
        let status = if done { "completed" } else { "in_progress" };
        match &block.call {
            Some((call_id, name)) => {
                json!({"type":"function_call","id":id,"call_id":call_id,"name":name,"arguments":block.text,"status":status})
            }
            None => {
                let mut content = vec![];
                if done {
                    content.push(part(block.field, &block.text));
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

    fn sse(mut self, stream: GenerationStream) -> Response {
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
                        let item = self.item(i, &b, false);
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
                        let item = self.item(i, &b, true);
                        let (kind, mut data) = self.text_event(i, b.field, true, b.text);
                        if b.field == Field::Arguments {
                            data["name"] = item["name"].clone();
                        }
                        yield frame(kind, data);
                        if b.field == Field::Text {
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
                            Ok(()) if reason == FinishReason::Length => "response.incomplete",
                            Ok(()) => "response.completed",
                            Err(e) => self.fail(e),
                        };
                        yield frame(kind, json!({"response":self.body}));
                        break;
                    }
                    Err(e) => {
                        let kind = self.fail(e);
                        yield frame(kind, json!({"response":self.body}));
                        break;
                    }
                }
            }
        };
        Sse::new(events).into_response()
    }
    fn fail(&mut self, e: GenerationError) -> &'static str {
        self.body["status"] = json!("failed");
        self.body["error"] = json!({"code":"server_error","message":e.to_string()});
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

pub(super) async fn respond(
    State(s): State<Arc<AppState>>,
    request: Request,
) -> Result<Response, GenerationError> {
    let meta = RequestMeta::new(&s, &request);
    let body: ResponseRequest = meta.read(request, &s).await?;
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
    let choice = body.tool_choice.clone().map(|v| {
        if v["type"] == "function" && v["function"].is_null() {
            json!({"type":"function","function":{"name":v["name"]}})
        } else {
            v
        }
    });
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
    let id = format!("resp_{}_{}", meta.created, meta.seq);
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
    let (_, stream) = s.generate(req, meta.deadline).await?;
    let mut output = ResponseOutput {
        body: json!({"object":"response","id":id,"created_at":meta.created,"model":s.config.model_name,"status":"in_progress",
            "output":[],"error":null,"incomplete_details":null,"instructions":body.instructions,"previous_response_id":body.previous_response_id,
            "store":store,"usage":null,"parallel_tool_calls":true,"tools":flat_tools,"tool_choice":body.tool_choice.unwrap_or(json!("auto")),
            "temperature":temperature,"top_p":top_p,"max_output_tokens":max_output_tokens,"reasoning":reasoning,"metadata":{}}),
        state: s,
        history: stored,
        telemetry: meta.telemetry,
    };
    if body.stream {
        return Ok(output.sse(stream));
    }
    let (blocks, reason, t) = collect_blocks(stream).await?;
    for (i, block) in blocks.iter().enumerate() {
        output.push(output.item(i, block, true));
    }
    output.finish(reason, t)?;
    Ok(Json(output.body).into_response())
}
