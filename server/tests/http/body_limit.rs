use super::*;

async fn chat_with_body_size(bytes: usize) -> (StatusCode, Value) {
    // JSON whitespace exercises the extractor without enlarging the tokenized prompt.
    let mut body = br#"{"messages":[{"role":"user","content":"hello"}]}"#.to_vec();
    body.resize(bytes, b' ');
    let request = HttpRequest::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let (status, body) = query(build_router(Arc::new(script("hello"))), request).await;
    (status, serde_json::from_str(&body).unwrap())
}

#[tokio::test]
async fn accepts_three_mib_chat_body() {
    let (status, body) = chat_with_body_size(3 * 1024 * 1024).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["message"]["content"], "hello");
}

#[tokio::test]
async fn rejects_chat_body_over_32_mib() {
    let (status, body) = chat_with_body_size(32 * 1024 * 1024 + 1).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "payload_too_large");
}
