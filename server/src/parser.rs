use crate::tokenizer::SpecialTokens;
use serde_json::Value;
use std::mem;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments_delta: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCallDelta),
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ParsedMessage {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

impl Extend<ParseDelta> for ParsedMessage {
    fn extend<T: IntoIterator<Item = ParseDelta>>(&mut self, deltas: T) {
        for delta in deltas {
            match delta {
                ParseDelta::Reasoning(s) => self
                    .reasoning_content
                    .get_or_insert_with(String::new)
                    .push_str(&s),
                ParseDelta::Content(s) => self.content.get_or_insert_with(String::new).push_str(&s),
                ParseDelta::ToolCall(delta) => {
                    if let Some(call) = self.tool_calls.iter_mut().find(|c| c.index == delta.index)
                    {
                        call.arguments.push_str(&delta.arguments_delta);
                    } else {
                        self.tool_calls.push(ParsedToolCall {
                            index: delta.index,
                            id: delta.id.unwrap_or_default(),
                            name: delta.name.unwrap_or_default(),
                            arguments: delta.arguments_delta,
                        });
                    }
                }
            }
        }
    }
}

pub trait TokenParser {
    fn push_token(&mut self, token_id: i32, text_delta: &str) -> Vec<ParseDelta>;
    fn finish(&mut self) -> Vec<ParseDelta>;
}

pub fn parse_stream_to_message<'a>(
    parser: &mut dyn TokenParser,
    tokens: impl IntoIterator<Item = (i32, &'a str)>,
) -> ParsedMessage {
    let mut message = ParsedMessage::default();
    for (id, text) in tokens {
        message.extend(parser.push_token(id, text));
    }
    message.extend(parser.finish());
    message
}

#[derive(Default)]
enum State {
    #[default]
    Idle,
    Header(String),
    Reasoning,
    Content,
    ToolCallJson {
        header: String,
        payload: String,
        envelope: Envelope,
    },
    BufferedCall {
        header: String,
        payload: String,
    },
    Arguments(ArgumentScanner),
    AfterArguments,
}

#[derive(Default)]
enum Member {
    #[default]
    Object,
    Key,
    Colon,
    Value,
    Comma,
}

#[derive(Default)]
struct Envelope {
    member: Member,
    key: String,
    offset: usize,
    token: Option<(usize, ArgumentScanner)>,
}

impl Envelope {
    // Scan each byte once. Decode complete keys and skipped values with serde
    // so escaped keys, nested metadata and malformed prefixes behave like JSON.
    fn advance(&mut self, payload: &str, name: &mut String) -> Result<Option<usize>, ()> {
        while self.offset < payload.len() {
            if let Some((start, scanner)) = &mut self.token {
                self.offset += scanner.take(&payload[self.offset..]).len();
                if !scanner.done {
                    return Ok(None);
                }
                let raw = &payload[*start..self.offset];
                match self.member {
                    Member::Key => {
                        self.key = serde_json::from_str(raw).map_err(|_| ())?;
                        self.member = Member::Colon;
                    }
                    Member::Value => {
                        let value: Value = serde_json::from_str(raw).map_err(|_| ())?;
                        if self.key == "name" {
                            *name = value.as_str().ok_or(())?.into();
                        }
                        self.member = Member::Comma;
                    }
                    _ => unreachable!(),
                }
                self.token = None;
                continue;
            }
            match (payload.as_bytes()[self.offset], &self.member) {
                (b' ' | b'\t' | b'\n' | b'\r', _) => {}
                (b'{', Member::Object) | (b',', Member::Comma) => self.member = Member::Key,
                (b':', Member::Colon) => self.member = Member::Value,
                (_, Member::Value) if self.key == "args" => return Ok(Some(self.offset)),
                (b'"', Member::Key) | (_, Member::Value) => {
                    self.token = Some((self.offset, ArgumentScanner::default()));
                    continue;
                }
                _ => return Err(()),
            }
            self.offset += 1;
        }
        Ok(None)
    }
}

#[derive(Default)]
struct ArgumentScanner {
    depth: usize,
    quoted: bool,
    escaped: bool,
    scalar: bool,
    done: bool,
}

impl ArgumentScanner {
    fn take<'a>(&mut self, text: &'a str) -> &'a str {
        for (i, b) in text.bytes().enumerate() {
            if self.quoted {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    self.quoted = false;
                }
            } else if self.scalar {
                if b.is_ascii_whitespace() || matches!(b, b'}' | b',') {
                    self.done = true;
                    return &text[..i];
                }
            } else {
                match b {
                    b'"' => self.quoted = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => self.depth = self.depth.saturating_sub(1),
                    _ if self.depth == 0 => self.scalar = true,
                    _ => {}
                }
            }
            if self.depth == 0 && !self.quoted && !self.scalar {
                self.done = true;
                return &text[..=i];
            }
        }
        text
    }
}

pub struct ResponseParser {
    id_prefix: String,
    special: SpecialTokens,
    state: State,
    next_index: usize,
}

impl ResponseParser {
    pub fn new(special: SpecialTokens) -> Self {
        Self::with_id_prefix(special, "call")
    }

    pub fn with_id_prefix(special: SpecialTokens, id_prefix: impl Into<String>) -> Self {
        Self {
            id_prefix: id_prefix.into(),
            special,
            state: State::Idle,
            next_index: 0,
        }
    }

    fn text(&mut self, text: &str, out: &mut Vec<ParseDelta>) {
        if text.is_empty() {
            return;
        }
        match &mut self.state {
            State::Header(name) => name.push_str(text),
            State::BufferedCall { payload, .. } => payload.push_str(text),
            State::ToolCallJson {
                header,
                payload,
                envelope,
            } => {
                payload.push_str(text);
                let start = match envelope.advance(payload, header) {
                    Ok(None) => return,
                    Ok(Some(start)) if !header.is_empty() => Some(start),
                    _ => None,
                };
                let mut scanner = ArgumentScanner::default();
                let first = start.map(|start| scanner.take(&payload[start..]));
                let Some(first) = first.filter(|slice| {
                    !slice.is_empty()
                        && match serde_json::from_str::<Value>(slice) {
                            Ok(_) => true,
                            Err(e) => e.is_eof() && !scanner.done,
                        }
                }) else {
                    self.state = State::BufferedCall {
                        header: mem::take(header),
                        payload: mem::take(payload),
                    };
                    return;
                };
                let index = self.next_index;
                self.next_index += 1;
                out.push(ParseDelta::ToolCall(ToolCallDelta {
                    index,
                    id: Some(format!("{}_{index}", self.id_prefix)),
                    name: Some(mem::take(header)),
                    arguments_delta: first.into(),
                }));
                self.state = if scanner.done {
                    State::AfterArguments
                } else {
                    State::Arguments(scanner)
                };
            }
            State::Arguments(scanner) => {
                let slice = scanner.take(text);
                if !slice.is_empty() {
                    out.push(ParseDelta::ToolCall(ToolCallDelta {
                        index: self.next_index - 1,
                        id: None,
                        name: None,
                        arguments_delta: slice.into(),
                    }));
                }
                if scanner.done {
                    self.state = State::AfterArguments;
                }
            }
            State::AfterArguments => {}
            State::Reasoning => out.push(ParseDelta::Reasoning(text.into())),
            State::Idle | State::Content => {
                self.state = State::Content;
                out.push(ParseDelta::Content(text.into()));
            }
        }
    }

    pub fn push_token(&mut self, token_id: i32, text_delta: &str) -> Vec<ParseDelta> {
        let mut out = Vec::new();
        // StreamDecoder may flush a trailing incomplete character at a delimiter.
        let awaiting_type = matches!(self.state, State::Idle | State::Header(_));
        self.text(text_delta, &mut out);
        let s = &self.special;
        if token_id == s.end_message || token_id == s.eos_token_id {
            out.extend(self.finish());
        } else if awaiting_type {
            if token_id == s.message_model {
                self.state = State::Header(String::new());
            } else if token_id == s.content_thinking {
                self.state = State::Reasoning;
            } else if [
                s.content_text,
                s.content_tool_error,
                s.content_invoke_tool_text,
            ]
            .contains(&token_id)
            {
                self.state = State::Content;
            } else if token_id == s.content_invoke_tool_json {
                let header = match mem::take(&mut self.state) {
                    State::Header(name) => name,
                    _ => String::new(),
                };
                self.state = State::ToolCallJson {
                    header,
                    payload: String::new(),
                    envelope: Envelope::default(),
                };
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<ParseDelta> {
        let (header, payload) = match mem::take(&mut self.state) {
            State::ToolCallJson {
                header, payload, ..
            }
            | State::BufferedCall { header, payload } => (header, payload),
            _ => return Vec::new(),
        };
        let call = serde_json::from_str::<Value>(&payload)
            .ok()
            .and_then(|value| {
                let name = match value.get("name") {
                    Some(name) => name.as_str()?,
                    None if !header.is_empty() => &header,
                    None => return None,
                };
                let arguments = value.get("args")?.to_string();
                let index = self.next_index;
                Some(ToolCallDelta {
                    index,
                    id: Some(format!("{}_{index}", self.id_prefix)),
                    name: Some(name.into()),
                    arguments_delta: arguments,
                })
            });
        match call {
            Some(call) => {
                self.next_index += 1;
                vec![ParseDelta::ToolCall(call)]
            }
            None => vec![ParseDelta::Content(payload)],
        }
    }
}

impl TokenParser for ResponseParser {
    fn push_token(&mut self, token_id: i32, text_delta: &str) -> Vec<ParseDelta> {
        self.push_token(token_id, text_delta)
    }
    fn finish(&mut self) -> Vec<ParseDelta> {
        self.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::tests::byte_tokenizer;
    use ParseDelta::*;

    #[test]
    fn decoder_flush_at_open_marker() {
        let tok = byte_tokenizer();
        let mut decoder = tok.stream_decoder();
        let mut parser = ResponseParser::new(tok.special.clone());
        let mut message = ParsedMessage::default();
        for id in [
            0xf0,
            tok.special.content_thinking,
            65,
            tok.special.end_message,
        ] {
            message.extend(parser.push_token(id, &decoder.push(id)));
        }
        message.extend(parser.finish());
        assert_eq!(message.content.as_deref(), Some("�"));
        assert_eq!(message.reasoning_content.as_deref(), Some("A"));
    }

    #[test]
    fn arguments_across_every_split_point() {
        let special = byte_tokenizer().special;
        for raw in [
            r#"{"a":[{"brace":"}\"\\["},2], "z":"雪"}"#,
            r#""escaped \" end""#,
            "1.25e-4",
            "false",
            "null",
            "[1, 2]",
        ] {
            let prefix = r#" { "extra": [{"args":3}], "n\u0061me" : "雪", "args" : "#;
            let envelope = format!("{prefix}{raw} , ") + r#""tail":3}"#;
            for (cut, _) in envelope.char_indices() {
                let mut parser = ResponseParser::new(special.clone());
                parser.push_token(special.content_invoke_tool_json, "");
                let mut deltas = parser.push_token(1, &envelope[..cut]);
                assert_eq!(!deltas.is_empty(), cut > prefix.len());
                deltas.extend(parser.push_token(2, &envelope[cut..]));
                assert!(parser.finish().is_empty());
                let mut collected = ParsedMessage::default();
                collected.extend(deltas);
                assert_eq!(
                    collected.tool_calls,
                    [ParsedToolCall {
                        index: 0,
                        id: "call_0".into(),
                        name: "雪".into(),
                        arguments: raw.into()
                    }]
                );
            }
        }
    }

    #[test]
    fn buffered_fallback_and_raw_malformed_prefixes() {
        let special = byte_tokenizer().special;
        for (payload, valid) in [
            (r#"{"args":{"a":1},"name":"last"}"#, true),
            (r#"{"name":0,"args":{}}"#, false),
            (r#"{"name":"f" "args":{}}"#, false),
            (r#"{"extra":{"a":],"args":{}}"#, false),
            (r#"{"name":"f","args":x}"#, false),
        ] {
            let mut parser = ResponseParser::new(special.clone());
            parser.push_token(special.content_invoke_tool_json, "");
            for byte in payload.as_bytes().chunks(1) {
                assert!(
                    parser
                        .push_token(1, std::str::from_utf8(byte).unwrap())
                        .is_empty()
                );
            }
            let delta = parser.finish();
            if valid {
                assert_eq!(
                    delta,
                    [ToolCall(ToolCallDelta {
                        index: 0,
                        id: Some("call_0".into()),
                        name: Some("last".into()),
                        arguments_delta: r#"{"a":1}"#.into()
                    })]
                );
            } else {
                assert_eq!(delta, [Content(payload.into())]);
            }
        }
    }

    #[test]
    fn accumulate_repeated_fields() {
        let s = byte_tokenizer().special;
        let tokens = [
            (s.content_thinking, ""),
            (1, "a"),
            (s.end_message, ""),
            (s.content_text, ""),
            (2, "你"),
            (s.end_message, ""),
            (s.content_thinking, ""),
            (3, "b"),
            (s.eos_token_id, ""),
            (s.content_tool_error, ""),
            (4, "!"),
            (s.end_message, ""),
        ];
        assert_eq!(
            parse_stream_to_message(&mut ResponseParser::new(s), tokens),
            ParsedMessage {
                reasoning_content: Some("ab".into()),
                content: Some("你!".into()),
                tool_calls: Vec::new()
            }
        );
    }

    #[test]
    fn streaming_and_aggregate() {
        let s = byte_tokenizer().special;
        let thought = [
            (s.content_thinking, ""),
            (1, "考"),
            (2, "虑"),
            (s.end_message, ""),
        ];
        let text = [
            (s.message_model, ""),
            (4, "helper"),
            (s.content_text, ""),
            (1, "a"),
            (2, "b"),
            (s.eos_token_id, ""),
        ];
        let first = [
            (s.message_model, ""),
            (1, "lookup"),
            (s.content_invoke_tool_json, ""),
            (2, r#"{"args": "#),
            (3, r#"{"b": "查"}}"#),
            (s.end_message, ""),
        ];
        let second = [
            (s.content_invoke_tool_json, ""),
            (1, r#"{"name":"ping","args":[]}"#),
            (s.eos_token_id, ""),
        ];
        let reasoning = vec![Reasoning("考".into()), Reasoning("虑".into())];
        let content = vec![Content("a".into()), Content("b".into())];
        let lookup = ToolCall(ToolCallDelta {
            index: 0,
            id: Some("call_0".into()),
            name: Some("lookup".into()),
            arguments_delta: r#"{"b": "查"}"#.into(),
        });
        let ping = ToolCall(ToolCallDelta {
            index: 1,
            id: Some("call_1".into()),
            name: Some("ping".into()),
            arguments_delta: "[]".into(),
        });
        let cases = [
            ("thinking", thought.to_vec(), reasoning.clone()),
            ("text", text.to_vec(), content.clone()),
            (
                "thinking_text",
                [&thought[..], &text].concat(),
                [&reasoning[..], &content].concat(),
            ),
            ("single", first.to_vec(), vec![lookup.clone()]),
            (
                "parallel",
                [&first[..], &second].concat(),
                vec![lookup.clone(), ping.clone()],
            ),
            (
                "mixed",
                [&thought[..], &text, &first, &second].concat(),
                [reasoning, content, vec![lookup.clone(), ping]].concat(),
            ),
            (
                "tool_error",
                vec![(s.content_tool_error, ""), (1, "oops")],
                vec![Content("oops".into())],
            ),
            (
                "tool_text",
                vec![(s.content_invoke_tool_text, ""), (1, "call")],
                vec![Content("call".into())],
            ),
            ("headerless", vec![(1, "hi")], vec![Content("hi".into())]),
            (
                "literal",
                vec![(s.content_text, ""), (1, "<|content_thinking|>")],
                vec![Content("<|content_thinking|>".into())],
            ),
            (
                "malformed",
                vec![
                    (s.content_invoke_tool_json, ""),
                    (1, "bad"),
                    (s.end_message, ""),
                ],
                vec![Content("bad".into())],
            ),
            (
                "truncated",
                vec![(s.content_invoke_tool_json, ""), (1, "{")],
                vec![Content("{".into())],
            ),
            (
                "finish_call",
                first[..first.len() - 1].to_vec(),
                vec![lookup],
            ),
        ];
        for (name, tokens, expected) in cases {
            let mut parser = ResponseParser::new(s.clone());
            let mut actual = Vec::new();
            for &(id, text) in &tokens {
                let deltas = parser.push_token(id, text);
                actual.extend(deltas);
            }
            actual.extend(parser.finish());
            assert_eq!(actual, expected, "{name}");
            assert!(parser.finish().is_empty());
            let mut message = ParsedMessage::default();
            message.extend(expected);
            assert_eq!(
                parse_stream_to_message(&mut ResponseParser::new(s.clone()), tokens),
                message,
                "{name}"
            );
        }
    }
}
