use super::*;
use crate::{
    config::Options,
    engine_ffi::{
        EngineError, EngineStopReason, Event as EngineEvent, FLINT_ENGINE_ABI_VERSION,
        Request as EngineRequest,
    },
    tokenizer::tests::byte_tokenizer,
};
use axum::{body::Body, http::Request as HttpRequest};
use http_body_util::BodyExt;
use std::{convert::Infallible, path::PathBuf, sync::Mutex, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::{sleep, timeout},
};
use tower::ServiceExt;

#[path = "../../tests/http/body_limit.rs"]
mod body_limit;

fn state(engine: Engine) -> AppState {
    let config = Options {
        model_dir: Some(PathBuf::from("mini")),
        ..Default::default()
    }
    .resolve(None)
    .unwrap();
    AppState {
        responses: Default::default(),
        metrics: Default::default(),
        engine: Arc::new(engine),
        config,
        tokenizer: Arc::new(byte_tokenizer()),
        template: Arc::new(
            ChatTemplate::from_str("{% if tools %}tools {% endif %}{{ messages[0].content }}")
                .unwrap(),
        ),
    }
}

fn script(text: &str) -> AppState {
    state(script_engine(text, EngineStopReason::Eos))
}

fn script_engine(text: &str, end_reason: EngineStopReason) -> Engine {
    let tokenizer = byte_tokenizer();
    let ids = tokenizer.encode(text).unwrap();
    let eos = tokenizer.special.eos_token_id;
    Engine::with_stub(move |req, tx| {
        let mut t = Telemetry {
            prefill_tokens: req.token_ids.len() as u32,
            cached_prefix_tokens: 2,
            spec_accept_hist: [1, 0, 2, 0, 0, 0, 0, 0],
            prefill_ms: 1.5,
            decode_ms: 2.25,
            ..Default::default()
        };
        let mut reason = end_reason;
        let mut batch = Vec::new();
        for id in ids.iter().copied().take(req.max_tokens as usize) {
            if id == eos && !req.ignore_eos {
                reason = EngineStopReason::Eos;
                break;
            }
            t.decode_tokens += 1;
            batch.push(id);
            if batch.len() == 8 {
                tx.send(Ok(EngineEvent::Tokens(std::mem::take(&mut batch), t)))
                    .unwrap();
            }
        }
        if !batch.is_empty() {
            tx.send(Ok(EngineEvent::Tokens(batch, t))).unwrap();
        }
        if t.decode_tokens >= req.max_tokens {
            reason = EngineStopReason::MaxTokens;
        }
        tx.send(Ok(EngineEvent::Done(t, reason))).unwrap();
    })
}
fn chat_request(extra: Value, telemetry: Option<&str>) -> HttpRequest<Body> {
    let mut body = json!({"messages":[{"role":"user","content":"hello"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let mut request =
        HttpRequest::post("/v1/chat/completions").header("content-type", "application/json");
    if let Some(v) = telemetry {
        request = request.header("X-Flint-Telemetry", v);
    }
    request.body(Body::from(body.to_string())).unwrap()
}
async fn query(router: Router, req: HttpRequest<Body>) -> (StatusCode, String) {
    let res = router.oneshot(req).await.unwrap();
    let status = res.status();
    let body = res.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(body.to_vec()).unwrap())
}
fn chunks(body: &str) -> Vec<Value> {
    let mut data = body
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .collect::<Vec<_>>();
    assert_eq!(data.pop(), Some("[DONE]"));
    data.into_iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}

#[tokio::test]
async fn chat_formats_and_usage_opt_in() {
    let text = "<|content_thinking|>想<|end_message|><|content_text|>你好!";
    let router = build_router(Arc::new(script(text)));
    for header in [None, Some("false"), Some("1"), Some("TrUe")] {
        let opted = matches!(header, Some("1" | "TrUe"));
        let (status, body) = query(
            router.clone(),
            chat_request(json!({"model":"alias"}), header),
        )
        .await;
        assert_eq!(status, 200);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["model"], "mini");
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(
            body["choices"][0]["message"],
            json!({"role":"assistant","content":"你好!","reasoning_content":"想"})
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
        assert_eq!(
            body["usage"]["total_tokens"].as_u64(),
            Some(5 + body["usage"]["completion_tokens"].as_u64().unwrap())
        );
        assert_eq!(body.get("x_flint_telemetry").is_some(), opted);
        if opted {
            assert_eq!(
                body["x_flint_telemetry"]["spec_accept_hist"],
                json!([1, 0, 2, 0, 0, 0, 0, 0])
            );
        }
        for usage in [false, true] {
            let res = router
                .clone()
                .oneshot(chat_request(
                    json!({"stream":true,"stream_options":{"include_usage":usage}}),
                    header,
                ))
                .await
                .unwrap();
            assert_eq!(res.headers()["content-type"], "text/event-stream");
            let bytes = res.into_body().collect().await.unwrap().to_bytes();
            let mut frames = chunks(std::str::from_utf8(&bytes).unwrap());
            if opted || usage {
                let trailer = frames.pop().unwrap();
                assert_eq!(trailer["choices"], json!([]));
                assert_eq!(trailer["usage"], body["usage"]);
                assert_eq!(
                    trailer.get("x_flint_telemetry"),
                    body.get("x_flint_telemetry")
                );
            }
            assert!(
                frames.iter().all(|c| c["object"] == "chat.completion.chunk"
                    && c.get("x_flint_telemetry").is_none())
            );
            assert_eq!(
                frames[0]["choices"][0]["delta"],
                json!({"role":"assistant"})
            );
            assert_eq!(frames.pop().unwrap()["choices"][0]["finish_reason"], "stop");
            let join = |key: &str| {
                frames
                    .iter()
                    .filter_map(|c| c["choices"][0]["delta"][key].as_str())
                    .collect::<String>()
            };
            assert_eq!(join("content"), "你好!");
            assert_eq!(join("reasoning_content"), "想");
        }
    }
}

#[tokio::test]
async fn parallel_tools_and_length_priority() {
    let tokens = r#"<|content_invoke_tool_json|>{"name":"lookup","args":{"s":"你"}}<|end_message|><|content_invoke_tool_json|>{"name":"ping","args":[]}<|end_message|>"#;
    let count = byte_tokenizer().encode(tokens).unwrap().len();
    let router = build_router(Arc::new(script(tokens)));
    for limit in [count, count + 1] {
        let expected = if limit == count {
            "length"
        } else {
            "tool_calls"
        };
        for stream in [false, true] {
            let (status, body) = query(
                router.clone(),
                chat_request(
                    json!({"stream":stream,"max_tokens":1,"max_completion_tokens":limit}),
                    None,
                ),
            )
            .await;
            assert_eq!(status, 200);
            let (frame, calls) = if stream {
                let mut frames = chunks(&body);
                let frame = frames.pop().unwrap();
                let calls = frames
                    .into_iter()
                    .filter_map(|c| {
                        c["choices"][0]["delta"]["tool_calls"]
                            .as_array()
                            .map(|a| a[0].clone())
                    })
                    .collect::<Vec<_>>();
                let mut merged: Vec<Value> = vec![];
                assert!(calls.len() > 2);
                for delta in calls {
                    let i = delta["index"].as_u64().unwrap() as usize;
                    if i == merged.len() {
                        merged.push(delta);
                    } else {
                        assert_eq!(
                            delta,
                            json!({"index":i,"function":{"arguments":delta["function"]["arguments"]}})
                        );
                        let args = &mut merged[i]["function"]["arguments"];
                        *args = json!(format!(
                            "{}{}",
                            args.as_str().unwrap(),
                            delta["function"]["arguments"].as_str().unwrap()
                        ));
                    }
                }
                (frame, merged)
            } else {
                let body: Value = serde_json::from_str(&body).unwrap();
                let calls = body["choices"][0]["message"]["tool_calls"]
                    .as_array()
                    .unwrap()
                    .clone();
                (body, calls)
            };
            assert_eq!(frame["choices"][0]["finish_reason"], expected);
            let (_, seq) = frame["id"].as_str().unwrap().rsplit_once('-').unwrap();
            let created = frame["created"].as_u64().unwrap();
            assert_eq!(calls.len(), 2);
            for (i, call) in calls.iter().enumerate() {
                assert_eq!(call["type"], "function");
                assert_eq!(call["id"], format!("call_{created}_{seq}_{i}"));
                assert_eq!(call["index"].as_u64(), stream.then_some(i as u64));
            }
            assert_eq!(
                calls[0]["function"],
                json!({"name":"lookup","arguments":r#"{"s":"你"}"#})
            );
            assert_eq!(
                calls[1]["function"],
                json!({"name":"ping","arguments":"[]"})
            );
        }
    }
}

#[tokio::test]
async fn stop_truncates_across_tokens_and_uses_terminal_or_latest_telemetry() {
    for terminal in [true, false] {
        let app = state(Engine::with_stub(move |_, tx| {
            for batch in "好了🚀ENDsecret".as_bytes().chunks(8) {
                tx.send(Ok(EngineEvent::Tokens(
                    batch.iter().map(|&b| b.into()).collect(),
                    Telemetry {
                        decode_tokens: 12,
                        decode_ms: 3.0,
                        ..Default::default()
                    },
                )))
                .unwrap();
            }
            if terminal {
                tx.send(Err(EngineError {
                    status: EngineStatus::Cancelled,
                    message: "cancelled".into(),
                    telemetry: Telemetry {
                        decode_tokens: 16,
                        decode_ms: 7.0,
                        ..Default::default()
                    },
                }))
                .unwrap();
            }
        }));
        let engine = app.engine.clone();
        let (_, body) = query(
            build_router(Arc::new(app)),
            chat_request(
                json!({"stream":true,"max_tokens":12,"stop":["END","🚀EN"]}),
                Some("1"),
            ),
        )
        .await;
        let mut frames = chunks(&body);
        let telemetry = frames.pop().unwrap()["x_flint_telemetry"].clone();
        assert_eq!(telemetry["decode_ms"], if terminal { 7.0 } else { 3.0 });
        assert_eq!(frames.pop().unwrap()["choices"][0]["finish_reason"], "stop");
        let text = frames
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
            .collect::<String>();
        assert_eq!(text, "好了");
        assert_eq!(engine.cancelled_ids(), vec![1]);
    }
    let (_, body) = query(
        build_router(Arc::new(script("🚀E"))),
        chat_request(json!({"stop":"🚀END"}), None),
    )
    .await;
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["message"]["content"],
        "🚀E"
    );
}

#[tokio::test]
async fn forwards_sampling_and_tools_to_template() {
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let captured = prompts.clone();
    let engine = Engine::with_stub(move |r: &EngineRequest, tx| {
        captured.lock().unwrap().push((
            r.token_ids.to_vec(),
            r.temperature,
            r.max_tokens,
            r.top_p,
            r.top_k,
            r.seed,
        ));
        tx.send(Ok(EngineEvent::Done(
            Telemetry::default(),
            EngineStopReason::Eos,
        )))
        .unwrap();
    });
    let mut app = state(engine);
    app.config.temperature = 0.4;
    app.config.default_max_tokens = 9;
    let router = build_router(Arc::new(app));
    for choice in [
        json!("none"),
        json!("auto"),
        json!("required"),
        json!({"type":"function","function":{"name":"test"}}),
    ] {
        let (status, _) = query(
            router.clone(),
            chat_request(
                json!({"tool_choice":choice,"tools":[{"type":"function","function":{"name":"test"}}],"seed":8,"top_k":3,"top_p":0.8}),
                None,
            ),
        )
        .await;
        assert_eq!(status, 200);
        let (ids, temp, limit, p, k, seed) = prompts.lock().unwrap().pop().unwrap();
        assert_eq!((temp, limit, p, k, seed), (0.4, 9, 0.8, 3, 8));
        assert_eq!(
            byte_tokenizer().decode(&ids, true).unwrap(),
            if choice == "none" {
                "hello"
            } else {
                "tools hello"
            }
        );
    }
}

#[tokio::test]
async fn auth_probes_and_models() {
    let mut app = script("hello");
    app.config.api_key = Some("test".into());
    let router = build_router(Arc::new(app));
    for (path, status) in [("/health", "ok"), ("/ready", "ready")] {
        let (code, body) = query(
            router.clone(),
            HttpRequest::get(path).body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(code, 200);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["status"], status);
        if path == "/ready" {
            assert_eq!(body["engine"]["abi_version"], FLINT_ENGINE_ABI_VERSION);
            assert_eq!(body["model"], "mini");
        }
    }
    for token in [None, Some("Bearer wrong"), Some("Bearer test")] {
        let mut req = HttpRequest::get("/v1/models");
        if let Some(v) = token {
            req = req.header("authorization", v);
        }
        let (code, body) = query(router.clone(), req.body(Body::empty()).unwrap()).await;
        let body: Value = serde_json::from_str(&body).unwrap();
        if token == Some("Bearer test") {
            assert_eq!(code, 200);
            assert_eq!(body["data"][0]["owned_by"], "flint-5080");
            assert_eq!(body["data"][0]["id"], "mini");
        } else {
            assert_eq!(code, 401);
            assert_eq!(body["error"]["type"], "authentication_error");
        }
    }
    assert_eq!(query(router, chat_request(json!({}), None)).await.0, 401);
}

#[tokio::test]
async fn errors_before_headers() {
    let router = build_router(Arc::new(script("hello")));
    for invalid in [
        json!({"n":2}),
        json!({"model":""}),
        json!({"messages":[]}),
        json!({"messages":null}),
        json!({"top_p":2}),
        json!({"stop":[""]}),
        json!({"stop":["1","2","3","4","5"]}),
        json!({"tool_choice":{"function":{}}}),
        json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"arguments":"bad"}}]}]}),
    ] {
        let (code, body) = query(router.clone(), chat_request(invalid, None)).await;
        assert_eq!(code, 400);
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["error"]["type"],
            "invalid_request_error"
        );
    }
    for (status, http, expected) in [
        (EngineStatus::ContextOverflow, 400, "invalid_request_error"),
        (EngineStatus::InvalidInput, 400, "invalid_request_error"),
        (EngineStatus::Internal, 500, "server_error"),
    ] {
        let app = state(Engine::with_stub(move |_, tx| {
            tx.send(Err(EngineError {
                status,
                message: "failure".into(),
                telemetry: Telemetry::default(),
            }))
            .unwrap();
        }));
        let router = build_router(Arc::new(app));
        for stream in [true, false] {
            let (code, body) =
                query(router.clone(), chat_request(json!({"stream":stream}), None)).await;
            assert_eq!(code, http);
            let error = serde_json::from_str::<Value>(&body).unwrap()["error"].clone();
            assert_eq!(error["type"], expected);
            if status == EngineStatus::ContextOverflow {
                assert_eq!(error["code"], "context_length_exceeded");
            }
        }
    }
}

fn stalled(first: bool) -> AppState {
    state(Engine::with_stub(move |_, tx| {
        if first {
            tx.send(Ok(EngineEvent::Tokens(vec![65], Telemetry::default())))
                .unwrap();
        }
        tokio::spawn(async move {
            tx.closed().await;
        });
    }))
}
#[tokio::test(start_paused = true)]
async fn timeouts_cancel_before_and_after_headers() {
    for stream in [false, true] {
        for first in [false, true] {
            let mut app = stalled(first);
            app.config.request_timeout = Some(Duration::from_secs(1));
            let engine = app.engine.clone();
            let (code, body) = query(
                build_router(Arc::new(app)),
                chat_request(json!({"stream":stream}), None),
            )
            .await;
            let error = if stream && first {
                assert_eq!(code, 200);
                chunks(&body).pop().unwrap()
            } else {
                assert_eq!(code, 504);
                serde_json::from_str(&body).unwrap()
            };
            assert_eq!(error["error"]["type"], "timeout_error");
            assert_eq!(engine.cancelled_ids(), vec![1]);
        }
    }
}

#[tokio::test]
async fn tcp_disconnect_cancels_while_waiting_for_next_token() {
    let app = stalled(true);
    let engine = app.engine.clone();
    let router = build_router(Arc::new(app));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let mut socket = TcpStream::connect(addr).await.unwrap();
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    socket.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",body.len(),body).as_bytes()).await.unwrap();
    let mut received = Vec::new();
    timeout(Duration::from_secs(2), async {
        while !String::from_utf8_lossy(&received).contains("assistant") {
            let mut buf = [0; 1024];
            let n = socket.read(&mut buf).await.unwrap();
            assert_ne!(n, 0);
            received.extend_from_slice(&buf[..n]);
        }
    })
    .await
    .unwrap();
    drop(socket);
    timeout(Duration::from_secs(1), async {
        while engine.cancelled_ids().is_empty() {
            sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(engine.cancelled_ids(), vec![1]);
    server.abort();
}

#[tokio::test(start_paused = true)]
async fn deadline_cancels_when_sse_body_is_not_polled() {
    let mut app = stalled(true);
    app.config.request_timeout = Some(Duration::from_secs(1));
    let engine = app.engine.clone();
    let response = build_router(Arc::new(app))
        .oneshot(chat_request(json!({"stream":true}), None))
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    sleep(Duration::from_secs(2)).await;
    assert_eq!(engine.cancelled_ids(), vec![1]);
    drop(response);
    assert_eq!(engine.cancelled_ids(), vec![1]);
}

#[tokio::test(start_paused = true)]
async fn deadline_includes_reading_request_body() {
    let mut app = script("hello");
    app.config.request_timeout = Some(Duration::from_secs(1));
    let delayed = async_stream::stream! {
        sleep(Duration::from_secs(5)).await;
        yield Ok::<_, Infallible>(axum::body::Bytes::from_static(b"{}"));
    };
    let req = HttpRequest::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from_stream(delayed))
        .unwrap();
    let (code, body) = query(build_router(Arc::new(app)), req).await;
    assert_eq!(code, 504);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["type"],
        "timeout_error"
    );
}

#[tokio::test(start_paused = true)]
async fn stop_waits_for_delayed_cancellation_telemetry() {
    let app = state(Engine::with_stub(|_, tx| {
        tokio::spawn(async move {
            for byte in b"prefix--" {
                sleep(Duration::from_millis(10)).await;
                tx.send(Ok(EngineEvent::Tokens(
                    vec![i32::from(*byte)],
                    Telemetry::default(),
                )))
                .unwrap();
            }
            sleep(Duration::from_secs(2)).await;
            tx.send(Err(EngineError {
                status: EngineStatus::Cancelled,
                message: "cancelled".into(),
                telemetry: Telemetry {
                    decode_tokens: 8,
                    decode_ms: 42.5,
                    ..Default::default()
                },
            }))
            .unwrap();
        });
    }));
    let engine = app.engine.clone();
    let (code, body) = query(
        build_router(Arc::new(app)),
        chat_request(json!({"stop": "--", "max_tokens": 8}), Some("1")),
    )
    .await;
    assert_eq!(code, 200);
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "prefix");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["x_flint_telemetry"]["decode_ms"], 42.5);
    assert_eq!(engine.cancelled_ids(), vec![1]);
}

#[tokio::test]
async fn eos_at_token_limit_finishes_with_stop() {
    let router = build_router(Arc::new(script("a<|content_model_end_sampling|>")));
    let (_, body) = query(router, chat_request(json!({"max_tokens": 2}), None)).await;
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["choices"][0]["message"]["content"], "a");
    assert_eq!(body["usage"]["completion_tokens"], 1);
}

#[tokio::test]
async fn tool_call_ids_resolve_across_turns() {
    let replies = ["lookup", "ping"].map(|name| {
        let call = format!(
            r#"<|content_invoke_tool_json|>{{"name":"{name}","args":{{}}}}<|end_message|>"#
        );
        byte_tokenizer().encode(&call).unwrap()
    });
    let replies = Mutex::new(replies.into_iter());
    let mut app = state(Engine::with_stub(move |_, tx| {
        let ids = replies.lock().unwrap().next().unwrap();
        tx.send(Ok(EngineEvent::Tokens(ids, Telemetry::default())))
            .unwrap();
        tx.send(Ok(EngineEvent::Done(
            Telemetry::default(),
            EngineStopReason::Eos,
        )))
        .unwrap();
    }));
    let golden: Value =
        serde_json::from_str(include_str!("../../../workloads/chat_golden.json")).unwrap();
    let template =
        Arc::new(ChatTemplate::from_str(golden["chat_template"].as_str().unwrap()).unwrap());
    app.template = template.clone();
    let router = build_router(Arc::new(app));
    let mut history = vec![json!({"role":"user","content":"check both"})];
    let mut ids = Vec::new();
    for result in ["found", "pong"] {
        let (status, body) = query(
            router.clone(),
            chat_request(json!({"messages":history}), None),
        )
        .await;
        assert_eq!(status, 200);
        let body: Value = serde_json::from_str(&body).unwrap();
        let message = &body["choices"][0]["message"];
        let id = &message["tool_calls"][0]["id"];
        ids.push(id.as_str().unwrap().to_owned());
        history.push(message.clone());
        history.push(json!({"role":"tool","tool_call_id":id,"content":result}));
    }
    assert_ne!(ids[0], ids[1]);
    let prompt = template.render(&history, None, None).unwrap();
    assert!(prompt.contains("<|message_tool|>lookup<|content_text|>found<|end_message|>"));
    assert!(prompt.contains("<|message_tool|>ping<|content_text|>pong<|end_message|>"));
}

#[tokio::test]
async fn context_window_finish_reason() {
    // Identical token counts can end at the context boundary or at a sampled stop.
    let reply = "ab";
    for (stop_reason, reason) in [
        (EngineStopReason::ContextLimit, "length"),
        (EngineStopReason::Eos, "stop"),
        (EngineStopReason::StopToken, "stop"),
    ] {
        let router = build_router(Arc::new(state(script_engine(reply, stop_reason))));
        let (status, body) = query(router, chat_request(json!({"max_tokens":10}), None)).await;
        assert_eq!(status, 200);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["usage"]["prompt_tokens"], 5);
        assert_eq!(body["usage"]["completion_tokens"], reply.len());
        assert_eq!(body["choices"][0]["finish_reason"], reason);
    }
}

#[tokio::test]
async fn public_metrics_count_completed_responses_by_route_and_status() {
    let mut app = script("hello");
    app.config.api_key = Some("test".into());
    let router = build_router(Arc::new(app));
    let get = |path| HttpRequest::get(path).body(Body::empty()).unwrap();
    for path in ["/ready", "/health", "/health?probe=1", "/metrics"] {
        assert_eq!(query(router.clone(), get(path)).await.0, 200);
    }
    assert_eq!(query(router.clone(), get("/v1/models")).await.0, 401);
    let stream = || {
        let mut request = chat_request(json!({"stream":true}), None);
        request
            .headers_mut()
            .insert("authorization", "Bearer test".parse().unwrap());
        request
    };
    drop(router.clone().oneshot(stream()).await.unwrap());
    assert_eq!(query(router.clone(), stream()).await.0, 200);

    let response = router.oneshot(get("/metrics")).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()["content-type"],
        "text/plain; version=0.0.4; charset=utf-8"
    );
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(
        text.lines()
            .any(|line| line == "flint_spec_async_fallbacks_total 0")
    );
    assert!(text.contains("# TYPE flint_http_requests_total counter\n"));
    for (endpoint, status, count) in [
        ("/v1/chat/completions", "2xx", 1),
        ("/v1/models", "4xx", 1),
        ("/ready", "2xx", 1),
        ("/health", "2xx", 2),
        ("/metrics", "2xx", 1),
    ] {
        let expected = format!(
            "flint_http_requests_total{{endpoint=\"{endpoint}\",status=\"{status}\"}} {count}"
        );
        assert!(text.lines().any(|line| line == expected), "{expected}");
    }
}

fn post_json(path: &str, body: &Value) -> HttpRequest<Body> {
    HttpRequest::post(path)
        .header("content-type", "application/json")
        .header("x-flint-telemetry", "true")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn api(router: &Router, path: &str, input: &Value, status: u16) -> Value {
    let (code, body) = query(router.clone(), post_json(path, input)).await;
    assert_eq!(code, status, "{body}");
    serde_json::from_str(&body).unwrap()
}

async fn events(router: &Router, path: &str, mut input: Value) -> Vec<Value> {
    input["stream"] = json!(true);
    let (status, text) = query(router.clone(), post_json(path, &input)).await;
    assert_eq!(status, 200, "{text}");
    text.trim()
        .split("\n\n")
        .map(|frame| {
            let mut lines = frame.lines();
            let name = lines.next().unwrap().strip_prefix("event: ").unwrap();
            let data: Value =
                serde_json::from_str(lines.next().unwrap().strip_prefix("data: ").unwrap())
                    .unwrap();
            assert_eq!(data["type"], name);
            assert!(lines.next().is_none());
            data
        })
        .collect()
}

#[tokio::test]
async fn cors_keys_and_context_metadata() {
    let mut app = script("ok");
    app.config.api_key = Some("key".into());
    let router = build_router(Arc::new(app));
    for path in [
        "/v1/models",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/responses",
        "/v1/chat/completions",
    ] {
        let res = router
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method("OPTIONS")
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), 204);
        assert_eq!(res.headers()["access-control-allow-origin"], "*");
        assert_eq!(
            res.headers()["access-control-allow-methods"],
            "GET, POST, OPTIONS"
        );
        assert_eq!(res.headers()["access-control-allow-headers"], "*");
    }
    for (key, code) in [("key", 200), ("bad", 401)] {
        let res = router
            .clone()
            .oneshot(
                HttpRequest::get("/v1/models")
                    .header("x-api-key", key)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), code);
        assert_eq!(res.headers()["access-control-allow-origin"], "*");
    }
    for n in [-1, 0, 131072] {
        let list = model_list("mini", Some(&json!({"max_context":n})));
        for key in ["context_window", "max_model_len"] {
            assert_eq!(list["data"][0][key].as_i64(), (n > 0).then_some(n));
        }
    }
}

fn capture_prompts() -> (Router, Arc<Mutex<Vec<String>>>) {
    let prompts = Arc::new(Mutex::new(vec![]));
    let log = prompts.clone();
    let tok = byte_tokenizer();
    let mut app = state(Engine::with_stub(move |req, tx| {
        log.lock()
            .unwrap()
            .push(tok.decode(req.token_ids, false).unwrap());
        tx.send(Ok(EngineEvent::Done(
            Telemetry {
                prefill_tokens: req.token_ids.len() as u32,
                ..Default::default()
            },
            EngineStopReason::Eos,
        )))
        .unwrap();
    }));
    app.template = Arc::new(
        ChatTemplate::from_str(
            "{{ messages | tojson }}\n{{ tools | tojson }}\n{{ reasoning_effort | tojson }}",
        )
        .unwrap(),
    );
    (build_router(Arc::new(app)), prompts)
}
fn prompt_fields(prompts: &Mutex<Vec<String>>) -> Vec<Value> {
    prompts
        .lock()
        .unwrap()
        .pop()
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}

#[tokio::test]
async fn chat_normalizes_history_effort_and_tool_choice() {
    let (router, log) = capture_prompts();
    let tools = json!([{"type":"function","function":{"name":"one"}},{"type":"function","function":{"name":"two"}}]);
    let messages = json!([{"role":"developer","content":"policy"},{"role":"assistant","reasoning":"think","reasoning_content":null},{"role":"assistant","reasoning":"alias","reasoning_content":"original"},{"role":"user","content":"hello"}]);
    for (choice, options, effort) in [
        (
            Value::Null,
            json!({"reasoning":{"effort":"medium"}}),
            "medium",
        ),
        (
            json!("auto"),
            json!({"reasoning_effort":"low","reasoning":{"effort":"high"}}),
            "low",
        ),
        (json!("none"), json!({"enable_thinking":false}), "none"),
        (
            Value::Null,
            json!({"reasoning":{"effort":null},"enable_thinking":false}),
            "none",
        ),
        (
            Value::Null,
            json!({"reasoning_effort":null,"reasoning":{"effort":null},"thinking":{"type":"enabled","budget_tokens":2048}}),
            "medium",
        ),
        (
            json!("required"),
            json!({"thinking":{"type":"enabled","budget_tokens":500}}),
            "low",
        ),
        (
            json!({"type":"function","function":{"name":"two"}}),
            json!({"thinking":{"type":"enabled"}}),
            "high",
        ),
    ] {
        let mut input = json!({"messages":messages,"tools":tools,"tool_choice":choice});
        input
            .as_object_mut()
            .unwrap()
            .extend(options.as_object().unwrap().clone());
        api(&router, "/v1/chat/completions", &input, 200).await;
        let fields = prompt_fields(&log);
        assert_eq!(fields[0][0]["role"], "system");
        assert_eq!(fields[0][1]["reasoning_content"], "think");
        assert_eq!(fields[0][2]["reasoning_content"], "original");
        assert_eq!(fields[0][3], messages[3]);
        assert_eq!(fields[2], effort);
        if choice == "required" || choice.is_object() {
            assert_eq!(fields[0][4]["role"], "system");
            assert!(
                fields[0][4]["content"]
                    .as_str()
                    .unwrap()
                    .contains(if choice == "required" { "Call" } else { "two" })
            );
        } else {
            assert_eq!(fields[0].as_array().unwrap().len(), 4);
        }
        assert_eq!(
            fields[1],
            if choice.is_object() {
                json!([tools[1]])
            } else if choice == "none" {
                Value::Null
            } else {
                tools.clone()
            }
        );
    }
    for choice in [
        json!("required"),
        json!({"type":"function","function":{"name":"missing"}}),
    ] {
        let input = json!({"messages":messages,"tool_choice":choice,"tools":[]});
        assert_eq!(
            api(&router, "/v1/chat/completions", &input, 400).await["error"]["type"],
            "invalid_request_error"
        );
    }
}

const AGENT_REPLY: &str = r#"<|content_thinking|>why<|end_message|><|content_text|>ok<|end_message|><|message_model|>lookup<|content_invoke_tool_json|>{"args":{"city":"北京"}}<|end_message|>"#;

#[tokio::test]
async fn responses_items_stream_reconstruction_and_store() {
    let router = build_router(Arc::new(script(AGENT_REPLY)));
    let path = "/v1/responses";
    let input = json!({"input":"hi","previous_response_id":null});
    let body = api(&router, path, &input, 200).await;
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "completed");
    assert!(body["id"].as_str().unwrap().starts_with("resp_"));
    assert_eq!(
        body["output"][0]["content"][0],
        json!({"type":"reasoning_text","text":"why"})
    );
    assert_eq!(body["output"][1]["content"][0]["text"], "ok");
    assert_eq!(body["output"][2]["name"], "lookup");
    assert_eq!(body["output"][2]["arguments"], r#"{"city":"北京"}"#);
    assert_eq!(body["usage"]["input_tokens_details"]["cached_tokens"], 2);
    assert_eq!(
        body["usage"]["output_tokens"],
        body["x_flint_telemetry"]["decode_tokens"]
    );
    let frames = events(&router, path, input).await;
    let terminal = &frames.last().unwrap()["response"];
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f["sequence_number"], i);
    }
    let names = frames
        .iter()
        .map(|e| e["type"].as_str().unwrap())
        .collect::<Vec<_>>();
    let mut unique = names.clone();
    unique.dedup();
    assert_eq!(
        unique,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_text.delta",
            "response.reasoning_text.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    for (i, kind, expected) in [
        (0, "response.reasoning_text.delta", "why"),
        (1, "response.output_text.delta", "ok"),
        (
            2,
            "response.function_call_arguments.delta",
            r#"{"city":"北京"}"#,
        ),
    ] {
        let parts = frames
            .iter()
            .filter(|f| f["type"] == kind)
            .map(|f| {
                assert_eq!(f["output_index"], i);
                assert_eq!(f["item_id"], terminal["output"][i]["id"]);
                f["delta"].as_str().unwrap()
            })
            .collect::<Vec<_>>();
        assert!(parts.len() > 1);
        assert_eq!(parts.concat(), expected);
    }
    let done_items = frames
        .iter()
        .filter(|f| f["type"] == "response.output_item.done")
        .map(|f| f["item"].clone())
        .collect::<Vec<_>>();
    assert_eq!(terminal["output"], json!(done_items));
    for prev in [&body, terminal] {
        let follow = json!({"previous_response_id":prev["id"],"store":false,"input":[{"type":"function_call_output","call_id":prev["output"][2]["call_id"],"output":"sunny"}]});
        let result = api(&router, path, &follow, 200).await;
        let error = api(
            &router,
            path,
            &json!({"input":"hi","previous_response_id":result["id"]}),
            400,
        )
        .await;
        assert_eq!(error["error"]["type"], "invalid_request_error");
    }
}

#[tokio::test]
async fn responses_empty_reasoning_content_uses_summary_or_skips_turn() {
    let (router, log) = capture_prompts();
    let input = json!({"input":[
        {"type":"reasoning","content":[],"summary":[]},
        {"role":"user","content":"question"},
        {"type":"reasoning","content":[],"summary":[{"type":"summary_text","text":"thought"}]},
        {"role":"assistant","content":"answer"}
    ]});
    api(&router, "/v1/responses", &input, 200).await;
    assert_eq!(
        prompt_fields(&log)[0],
        json!([
            {"role":"user","content":"question"},
            {"role":"assistant","content":"answer","reasoning_content":"thought"}
        ])
    );
}

#[tokio::test]
async fn responses_chains_history_without_reusing_instructions_and_translates_tools() {
    let (router, log) = capture_prompts();
    let input = json!({"instructions":"first","tools":[{"type":"function","name":"get","parameters":{"type":"object"}},{"type":"function","function":{"name":"other"}}],
        "tool_choice":{"type":"function","name":"get"},"reasoning":{"effort":"low"},
        "input":[{"role":"developer","content":[{"type":"input_text","text":"policy"}]},
        {"role":"user","content":"question"},{"type":"reasoning","summary":[{"type":"summary_text","text":"thought"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"checking"}]},
        {"type":"function_call","call_id":"id","name":"get","arguments":"{}"},{"type":"function_call_output","call_id":"id","output":[{"type":"text","text":"result"}]}]});
    let first = api(&router, "/v1/responses", &input, 200).await;
    let fields = prompt_fields(&log);
    let msgs = fields[0].as_array().unwrap();
    assert_eq!(msgs[0]["content"], "first");
    assert_eq!(msgs[1], json!({"role":"system","content":"policy"}));
    assert!(msgs.iter().any(|m| m["reasoning_content"] == "thought"));
    assert!(
        msgs.iter()
            .any(|m| m["tool_calls"][0]["function"]["arguments"] == json!({}))
    );
    assert_eq!(
        msgs[msgs.len() - 2],
        json!({"role":"tool","tool_call_id":"id","content":"result"})
    );
    assert_eq!(
        fields[1],
        json!([{"type":"function","function":{"name":"get","parameters":{"type":"object"}}}])
    );
    assert_eq!(fields[2], "low");
    api(
        &router,
        "/v1/responses",
        &json!({"instructions":"second","previous_response_id":first["id"],"input":"follow"}),
        200,
    )
    .await;
    let msgs = prompt_fields(&log).remove(0);
    assert_eq!(msgs[0]["content"], "second");
    assert!(!msgs.to_string().contains("first"));
    assert_eq!(
        msgs.as_array().unwrap().last().unwrap()["content"],
        "follow"
    );
    assert!(msgs.to_string().contains("question"));
}

#[tokio::test]
async fn anthropic_blocks_token_count_and_stops() {
    let mut app = script(AGENT_REPLY);
    let golden: Value =
        serde_json::from_str(include_str!("../../../workloads/chat_golden.json")).unwrap();
    app.template =
        Arc::new(ChatTemplate::from_str(golden["chat_template"].as_str().unwrap()).unwrap());
    let router = build_router(Arc::new(app));
    let path = "/v1/messages";
    let mut input = json!({"system":[{"type":"text","text":"policy"}],"messages":[
        {"role":"user","content":"first"},{"role":"assistant","content":[{"type":"thinking","thinking":"check"},{"type":"tool_use","id":"a","name":"lookup","input":{"a":1}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"found"}]},{"type":"text","text":"again"}]}],
        "thinking":{"type":"disabled"},"tools":[{"name":"lookup","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"lookup"}});
    let count = api(&router, "/v1/messages/count_tokens", &input, 200).await;
    let res = api(&router, path, &input, 200).await;
    assert_eq!(res["stop_reason"], "tool_use");
    assert!(res["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(
        res["content"][0],
        json!({"type":"thinking","thinking":"why"})
    );
    assert_eq!(res["content"][1], json!({"type":"text","text":"ok"}));
    assert_eq!(res["content"][2]["input"], json!({"city":"北京"}));
    assert_eq!(res["usage"]["cache_read_input_tokens"], 2);
    assert_eq!(
        count["input_tokens"].as_u64().unwrap(),
        res["usage"]["input_tokens"].as_u64().unwrap() + 2
    );
    let frames = events(&router, path, input.clone()).await;
    assert_eq!(frames[0]["type"], "message_start");
    assert_eq!(frames[0]["message"]["usage"]["output_tokens"], 0);
    let mut cursor = 1;
    for (i, (kind, delta, key)) in [
        ("thinking", "thinking_delta", "thinking"),
        ("text", "text_delta", "text"),
        ("tool_use", "input_json_delta", "partial_json"),
    ]
    .into_iter()
    .enumerate()
    {
        let start = &frames[cursor];
        assert_eq!(start["index"], i);
        assert_eq!(start["type"], "content_block_start");
        assert_eq!(start["content_block"]["type"], kind);
        cursor += 1;
        let mut parts = vec![];
        while frames[cursor]["type"] == "content_block_delta" {
            assert_eq!(frames[cursor]["index"], i);
            assert_eq!(frames[cursor]["delta"]["type"], delta);
            parts.push(frames[cursor]["delta"][key].as_str().unwrap());
            cursor += 1;
        }
        assert!(parts.len() > 1);
        if kind == "tool_use" {
            assert_eq!(
                serde_json::from_str::<Value>(&parts.concat()).unwrap(),
                res["content"][i]["input"]
            );
        } else {
            assert_eq!(parts.concat(), res["content"][i][key]);
        }
        assert_eq!(
            frames[cursor],
            json!({"type":"content_block_stop","index":i})
        );
        cursor += 1;
    }
    assert_eq!(frames[cursor]["delta"]["stop_reason"], "tool_use");
    assert_eq!(frames[cursor]["usage"], res["usage"]);
    assert_eq!(frames[cursor + 1]["type"], "message_stop");
    input["max_tokens"] = json!(2);
    assert_eq!(
        api(&router, path, &input, 200).await["stop_reason"],
        "max_tokens"
    );
    input["max_tokens"] = json!(1000);
    input["stop_sequences"] = json!(vec!["ok"; 16]);
    let stopped = api(&router, path, &input, 200).await;
    assert_eq!(stopped["stop_reason"], "stop_sequence");
    assert_eq!(stopped["stop_sequence"], "ok");
    for stops in [json!(vec!["ok"; 17]), json!([""])] {
        input["stop_sequences"] = stops;
        api(&router, path, &input, 400).await;
    }
}

#[tokio::test]
async fn agent_terminal_events_on_length_and_engine_error() {
    let path = "/v1/responses";
    let router = build_router(Arc::new(script("long")));
    let input = json!({"input":"hi","max_output_tokens":2});
    let res = api(&router, path, &input, 200).await;
    assert_eq!(res["status"], "incomplete");
    assert_eq!(res["output"][0]["content"][0]["text"], "lo");
    let terminal = events(&router, path, input).await.pop().unwrap();
    assert_eq!(terminal["type"], "response.incomplete");
    assert_eq!(
        terminal["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    let router = build_router(Arc::new(state(Engine::with_stub(|_, tx| {
        tx.send(Ok(EngineEvent::Tokens(vec![65], Telemetry::default())))
            .unwrap();
        tx.send(Err(EngineError {
            status: EngineStatus::Internal,
            message: "lost".into(),
            telemetry: Telemetry::default(),
        }))
        .unwrap();
    }))));
    let terminal = events(&router, path, json!({"input":"hi"}))
        .await
        .pop()
        .unwrap();
    assert_eq!(terminal["type"], "response.failed");
    assert_eq!(terminal["response"]["status"], "failed");
    let terminal = events(
        &router,
        "/v1/messages",
        json!({"messages":[{"role":"user","content":"hi"}]}),
    )
    .await
    .pop()
    .unwrap();
    assert_eq!(terminal["type"], "error");
}

#[tokio::test]
async fn response_store_evicts_least_recently_used_chain() {
    let router = build_router(Arc::new(script("ok")));
    let path = "/v1/responses";
    let mut ids = Vec::new();
    for _ in 0..128 {
        ids.push(api(&router, path, &json!({"input":"hi"}), 200).await["id"].clone());
    }
    api(
        &router,
        path,
        &json!({"input":"follow","previous_response_id":ids[0]}),
        200,
    )
    .await;
    api(
        &router,
        path,
        &json!({"input":"follow","previous_response_id":ids[1]}),
        400,
    )
    .await;
    api(
        &router,
        path,
        &json!({"input":"follow","previous_response_id":ids[0]}),
        200,
    )
    .await;
}

#[tokio::test]
async fn anthropic_count_uses_translated_prompt_without_submitting() {
    let (router, prompts) = capture_prompts();
    let path = "/v1/messages";
    let count_path = "/v1/messages/count_tokens";
    let mut input = json!({"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"plan"},{"type":"tool_use","name":"lookup","id":"x","input":{"a":1}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"x","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},{"type":"text","text":"continue"}]}],
        "tools":[{"name":"lookup","input_schema":{"type":"object"}}],"system":"policy","thinking":{"type":"enabled","budget_tokens":2048}});
    for (choice, has_tools) in [
        (json!({"type":"auto"}), true),
        (json!({"type":"any"}), true),
        (json!({"type":"none"}), false),
    ] {
        input["tool_choice"] = choice;
        let count = api(&router, count_path, &input, 200).await;
        assert!(prompts.lock().unwrap().is_empty());
        let res = api(&router, path, &input, 200).await;
        assert_eq!(count["input_tokens"], res["usage"]["input_tokens"]);
        assert_eq!(res["stop_reason"], "end_turn");
        let fields = prompt_fields(&prompts);
        assert_eq!(fields[0][0], json!({"role":"system","content":"policy"}));
        assert_eq!(fields[0][1]["reasoning_content"], "plan");
        assert_eq!(
            fields[0][1]["tool_calls"][0]["function"],
            json!({"name":"lookup","arguments":{"a":1}})
        );
        assert_eq!(
            fields[0][2],
            json!({"role":"tool","tool_call_id":"x","content":"ab"})
        );
        assert_eq!(fields[0][3], json!({"role":"user","content":"continue"}));
        assert_eq!(fields[1].is_array(), has_tools);
        if has_tools {
            assert_eq!(
                fields[1][0]["function"]["parameters"],
                json!({"type":"object"})
            );
        }
        assert_eq!(fields[2], "medium");
    }
    input["tool_choice"] = json!({"type":"tool","name":"missing"});
    for path in [path, count_path] {
        api(&router, path, &input, 400).await;
    }
    let metrics = query(
        router,
        HttpRequest::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await
    .1;
    for endpoint in [path, count_path] {
        assert!(metrics.contains(&format!("endpoint=\"{endpoint}\",status=\"2xx\"}} 3")));
        assert!(metrics.contains(&format!("endpoint=\"{endpoint}\",status=\"4xx\"}} 1")));
    }
}

#[tokio::test]
async fn anthropic_missing_and_null_tool_result_content_become_empty_text() {
    let (router, log) = capture_prompts();
    let input = json!({"messages":[{"role":"user","content":[
        {"type":"tool_result","tool_use_id":"a"},
        {"type":"tool_result","tool_use_id":"b","content":null}
    ]}]});
    api(&router, "/v1/messages", &input, 200).await;
    assert_eq!(
        prompt_fields(&log)[0],
        json!([
            {"role":"tool","tool_call_id":"a","content":""},
            {"role":"tool","tool_call_id":"b","content":""}
        ])
    );
}

#[tokio::test]
async fn anthropic_rejects_non_object_tool_input() {
    let reply = r#"<|content_invoke_tool_json|>{"name":"lookup","args":[]}<|end_message|>"#;
    let router = build_router(Arc::new(script(reply)));
    let input = json!({"messages":[{"role":"user","content":"hi"}]});
    let res = api(&router, "/v1/messages", &input, 500).await;
    assert_eq!(res["error"]["type"], "api_error");
}

#[tokio::test]
async fn length_during_anthropic_tool_input_returns_max_tokens() {
    let reply = r#"<|message_model|>f<|content_invoke_tool_json|>{"args":{"a":"long"}}"#;
    let limit = byte_tokenizer().encode(reply).unwrap().len() - 3;
    let router = build_router(Arc::new(script(reply)));
    let res = api(
        &router,
        "/v1/messages",
        &json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":limit}),
        200,
    )
    .await;
    assert_eq!(res["stop_reason"], "max_tokens");
    assert_eq!(res["content"][0]["input"], json!({}));
}

#[test]
fn adapters_parse_native_tool_choices() {
    for (expected, chat, responses, messages) in [
        (
            ToolChoice::Auto,
            json!("auto"),
            json!("auto"),
            json!({"type":"auto"}),
        ),
        (
            ToolChoice::None,
            json!("none"),
            json!("none"),
            json!({"type":"none"}),
        ),
        (
            ToolChoice::Required,
            json!("required"),
            json!("required"),
            json!({"type":"any"}),
        ),
        (
            ToolChoice::Function("lookup".into()),
            json!({"type":"function","function":{"name":"lookup"}}),
            json!({"type":"function","name":"lookup"}),
            json!({"type":"tool","name":"lookup"}),
        ),
    ] {
        assert_eq!(chat::tool_choice(&chat).unwrap(), expected);
        assert_eq!(responses::tool_choice(&responses).unwrap(), expected);
        assert_eq!(anthropic::tool_choice(&messages).unwrap(), expected);
    }
}

#[tokio::test]
async fn anthropic_pre_stream_error_envelopes() {
    let mut app = script("ok");
    app.config.api_key = Some("test".into());
    let protected = build_router(Arc::new(app));
    let router = build_router(Arc::new(script("ok")));
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let input = json!({"messages":[]});
        assert_eq!(
            api(&router, path, &input, 400).await,
            json!({"type":"error","error":{"type":"invalid_request_error","message":"messages must be non-empty"}})
        );
        assert_eq!(
            api(&protected, path, &input, 401).await,
            json!({"type":"error","error":{"type":"authentication_error","message":"Invalid API key"}})
        );
    }
}

#[tokio::test(start_paused = true)]
async fn agent_stream_errors_use_protocol_codes() {
    for (status, code, kind) in [
        (
            Some(EngineStatus::ContextOverflow),
            "context_length_exceeded",
            "invalid_request_error",
        ),
        (
            Some(EngineStatus::InvalidInput),
            "invalid_request_error",
            "invalid_request_error",
        ),
        (Some(EngineStatus::Internal), "server_error", "api_error"),
        (None, "timeout_error", "timeout_error"),
    ] {
        let (app, message) = if let Some(status) = status {
            (
                state(Engine::with_stub(move |_, tx| {
                    tx.send(Ok(EngineEvent::Tokens(vec![65], Telemetry::default())))
                        .unwrap();
                    tx.send(Err(EngineError {
                        status,
                        message: "generation failed".into(),
                        telemetry: Telemetry::default(),
                    }))
                    .unwrap();
                })),
                format!("{status:?}: generation failed"),
            )
        } else {
            let mut app = stalled(true);
            app.config.request_timeout = Some(Duration::from_secs(1));
            (app, "request timed out".to_string())
        };
        let router = build_router(Arc::new(app));
        let response = events(&router, "/v1/responses", json!({"input":"hi"}))
            .await
            .pop()
            .unwrap();
        assert_eq!(response["type"], "response.failed");
        assert_eq!(response["response"]["error"]["code"], code);
        let error = events(
            &router,
            "/v1/messages",
            json!({"messages":[{"role":"user","content":"hi"}]}),
        )
        .await
        .pop()
        .unwrap();
        assert_eq!(
            error,
            json!({"type":"error","error":{"type":kind,"message":message}})
        );
    }
}

#[tokio::test]
async fn response_store_evicts_by_bytes_and_skips_oversized_histories() {
    let mut app = script("ok");
    let size = json!([{"role":"user","content":"x"},{"role":"assistant","content":"ok"}])
        .to_string()
        .len();
    app.responses = ResponseStore::with_byte_limit(3 * size);
    let router = build_router(Arc::new(app));
    let path = "/v1/responses";
    let mut ids = Vec::new();
    for input in ["a", "b", "c"] {
        ids.push(api(&router, path, &json!({"input":input}), 200).await["id"].clone());
    }
    let follow = |id: &Value| json!({"previous_response_id":id, "input":"next", "store":false});
    api(&router, path, &follow(&ids[0]), 200).await;
    // Two small histories must be evicted, leaving the recently accessed one.
    let large = api(&router, path, &json!({"input":"x".repeat(size + 1)}), 200).await;
    let oversized = api(&router, path, &json!({"input":"x".repeat(3 * size)}), 200).await;
    for id in [&ids[1], &ids[2], &oversized["id"]] {
        api(&router, path, &follow(id), 400).await;
    }
    for id in [&ids[0], &large["id"]] {
        api(&router, path, &follow(id), 200).await;
    }
}

#[tokio::test]
async fn each_stream_logs_one_completion_or_disconnect() {
    let capture = tempfile::NamedTempFile::new().unwrap();
    let file = capture.reopen().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_writer(move || file.try_clone().unwrap())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let app = script("ok");
    // Parallel tests can register the shared log callsite on a thread without a
    // subscriber. Refresh its interest on this thread after registration.
    drop(RequestLog::new("warmup".into(), &app.config));
    tracing::callsite::rebuild_interest_cache();
    let router = build_router(Arc::new(app));
    for (path, input) in [
        (
            "/v1/chat/completions",
            json!({"messages":[{"role":"user","content":"hi"}],"stream":true}),
        ),
        ("/v1/responses", json!({"input":"hi","stream":true})),
        (
            "/v1/messages",
            json!({"messages":[{"role":"user","content":"hi"}],"stream":true}),
        ),
    ] {
        let mut body = router
            .clone()
            .oneshot(post_json(path, &input))
            .await
            .unwrap()
            .into_body();
        body.frame().await.unwrap().unwrap();
        drop(body);
        assert_eq!(query(router.clone(), post_json(path, &input)).await.0, 200);
    }
    let logs = std::fs::read_to_string(capture.path()).unwrap();
    for prefix in ["chatcmpl-", "resp_", "msg_"] {
        let records: Vec<_> = logs.lines().filter(|line| line.contains(prefix)).collect();
        assert_eq!(records.len(), 2, "{logs}");
        assert!(records[0].contains("status=499"));
        assert!(records[1].contains("status=200"));
        assert!(records[1].contains("decode_tokens=2"));
    }
}
