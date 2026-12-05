use crate::{
    engine_ffi::Telemetry,
    generation::{FinishReason, GenerationError, GenerationEvent, GenerationStream},
    parser::ParseDelta,
};
use tokio_stream::StreamExt;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Field {
    Reasoning,
    Text,
    Arguments,
}

#[derive(Clone)]
pub(super) struct BlockMeta {
    pub(super) field: Field,
    pub(super) call: Option<(String, String)>,
}

pub(super) struct CompletedBlock {
    pub(super) meta: BlockMeta,
    pub(super) text: String,
}

pub(super) enum BlockEvent {
    Start(usize, BlockMeta),
    Delta(usize, Field, String),
    Done(usize, CompletedBlock),
    Finished(FinishReason, Telemetry),
}

// Both agent protocols delimit consecutive content blocks. Keep a single
// accumulator so the done payload exactly matches the deltas sent to clients.
pub(super) fn blocks(
    mut input: GenerationStream,
) -> impl futures_core::Stream<Item = Result<BlockEvent, GenerationError>> {
    async_stream::try_stream! {
        let mut active: Option<CompletedBlock> = None;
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
                    if active.as_ref().is_none_or(|b| b.meta.field != field) || call.is_some() {
                        if let Some(block) = active.take() {
                            yield BlockEvent::Done(index, block);
                            index += 1;
                        }
                        let meta = BlockMeta { field, call };
                        yield BlockEvent::Start(index, meta.clone());
                        active = Some(CompletedBlock {meta, text: String::new()});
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

pub(super) async fn collect_blocks(
    stream: GenerationStream,
) -> Result<(Vec<CompletedBlock>, FinishReason, Telemetry), GenerationError> {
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
