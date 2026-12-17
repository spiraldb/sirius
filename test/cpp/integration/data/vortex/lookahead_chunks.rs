// Read expected offsets directly from the footer, independently of the segment-hint API.
use std::{path::Path, sync::Arc};
use vortex::VortexSessionDefault;
use vortex::array::{
    IntoArray,
    arrays::{PrimitiveArray, StructArray},
};
use vortex::buffer::ByteBuffer;
use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt};
use vortex::io::{
    runtime::{BlockingRuntime, current::CurrentThreadRuntime},
    session::RuntimeSessionExt,
};
use vortex::layout::layouts::{
    chunked::writer::ChunkedLayoutStrategy, flat::writer::FlatLayoutStrategy, table::TableStrategy,
};
use vortex::session::VortexSession;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).expect("output directory");
    let dir = Path::new(&dir);
    let runtime = CurrentThreadRuntime::new();
    let session = VortexSession::default().with_handle(runtime.handle());
    let make = |start: u64| {
        StructArray::from_fields(&[
            (
                "a.b",
                PrimitiveArray::from_iter((start..start + 10_000).map(|i| (i % 251) as u8))
                    .into_array(),
            ),
            (
                "payload",
                PrimitiveArray::from_iter(start..start + 10_000).into_array(),
            ),
        ])
        .map(IntoArray::into_array)
    };
    let first = make(0)?;
    let mut bytes = Vec::new();
    runtime.block_on(async {
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
        );
        let mut writer = session
            .write_options()
            .with_strategy(Arc::new(strategy))
            .writer(&mut bytes, first.dtype().clone());
        writer.push(first).await?;
        writer.push(make(10_000)?).await?;
        writer.finish().await?;
        vortex::error::VortexResult::Ok(())
    })?;
    let file = session
        .open_options()
        .open_buffer(ByteBuffer::copy_from(&bytes))?;
    assert_eq!(file.footer().row_count(), 20_000);
    let columns = file.footer().layout().children()?;
    assert_eq!(columns.len(), 2);
    for (column, name) in columns.iter().zip(["a.b", "payload"]) {
        let chunks = column.children()?;
        assert_eq!(chunks.len(), 2);
        for (index, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.row_count(), 10_000);
            let ids = chunk.segment_ids();
            assert_eq!(ids.len(), 1);
            let id = *ids[0] as usize;
            let spec = file.footer().segment_map()[id];
            println!("{name} chunk {index}: offset={}, length={}", spec.offset, spec.length);
        }
    }
    std::fs::write(dir.join("lookahead_chunks.vortex"), &bytes)?;
    Ok(())
}
