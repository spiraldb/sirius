// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Sirius contributors
// Synthetic batching and >64MiB serialized-segment qualification fixtures.
use std::{path::Path, sync::Arc};
use vortex::VortexSessionDefault;
use vortex::array::{IntoArray, arrays::{DecimalArray, PrimitiveArray, StructArray, VarBinViewArray}};
use vortex::array::{buffer::BufferHandle, serde::SerializedArray};
use vortex::buffer::ByteBuffer;
use vortex::dtype::{DType, DecimalDType};
use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt};
use vortex::io::{runtime::{BlockingRuntime, current::CurrentThreadRuntime}, session::RuntimeSessionExt};
use vortex::layout::layouts::{chunked::writer::ChunkedLayoutStrategy, flat::{Flat, writer::FlatLayoutStrategy}, table::TableStrategy};
use vortex::session::{VortexSession, registry::ReadContext};

fn encoding_inventory(array: &SerializedArray, ctx: &ReadContext, ids: &mut Vec<String>) {
    let id = ctx.resolve(array.encoding_id()).expect("serialized encoding must resolve").to_string();
    assert!(matches!(id.as_str(), "vortex.primitive" | "vortex.bool" | "vortex.varbinview" | "vortex.decimal"),
        "qualification fixture contains an unapproved encoding: {id}");
    ids.push(id);
    for index in 0..array.nchildren() {
        encoding_inventory(&array.child(index), ctx, ids);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let dir = Path::new(&args[1]);
    std::fs::create_dir_all(dir)?;
    let runtime = CurrentThreadRuntime::new();
    let session = VortexSession::default().with_handle(runtime.handle());
    let make = |start: i32, rows: i32, large: bool| {
        let strings = (start..start + rows).map(|i| {
            if !large && i % 7 == 0 { None }
            else { Some(if large { format!("{i:010}{}", "x".repeat(390)) } else { format!("row={i}") }) }
        }).collect::<Vec<_>>();
        StructArray::from_fields(&[
            ("id", PrimitiveArray::from_iter(start..start + rows).into_array()),
            ("filter_value", PrimitiveArray::from_option_iter((start..start + rows).map(|i| (i % 11 != 0).then_some(i * 7))).into_array()),
            ("payload", VarBinViewArray::from_iter(strings.iter().map(|s| s.as_deref()), DType::Utf8(true.into())).into_array()),
            ("price", DecimalArray::from_option_iter((start..start + rows).map(|i| (i % 13 != 0).then_some(i64::from(i) * 3 - 17)), DecimalDType::new(15, 2)).into_array()),
        ]).map(IntoArray::into_array)
    };
    for large in [false, true] {
        let rows = if large { 200_000 } else { 250_000 };
        let first = make(0, rows, large)?;
        let mut bytes = Vec::new();
        runtime.block_on(async {
            let strategy = TableStrategy::new(Arc::new(FlatLayoutStrategy::default()),
                Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())));
            let mut writer = session.write_options().with_strategy(Arc::new(strategy)).writer(&mut bytes, first.dtype().clone());
            writer.push(first).await?;
            if !large { writer.push(make(rows, rows, false)?).await?; }
            writer.finish().await?;
            vortex::error::VortexResult::Ok(())
        })?;
        let file = session.open_options().open_buffer(ByteBuffer::copy_from(&bytes))?;
        let row_count = if large { 200_000 } else { 500_000 };
        assert_eq!(file.footer().row_count(), row_count);
        let largest = file.footer().segment_map().iter().map(|s| s.length).max().unwrap();
        if large { assert!(largest > 64 * 1024 * 1024, "must test one oversized serialized segment"); }
        else { assert!(largest < 16 * 1024 * 1024, "batch-policy fixture must work with legacy reads"); }
        let columns = file.footer().layout().children()?;
        assert_eq!(columns.len(), 4);
        let mut inventory = Vec::new();
        for (name, column) in ["id", "filter_value", "payload", "price"].iter().zip(columns.iter()) {
            let children = column.children()?;
            // A single chunk is elided by the chunked layout writer.
            let chunks = if large && children.is_empty() { vec![column.clone()] } else { children };
            assert_eq!(chunks.len(), if large {1} else {2});
            for (index, chunk) in chunks.iter().enumerate() {
                assert_eq!(chunk.row_count(), rows as u64);
                let flat = chunk.as_opt::<Flat>().expect("qualification leaves must remain flat");
                assert_eq!(chunk.segment_ids().len(), 1);
                let s = file.footer().segment_map()[*flat.segment_id() as usize];
                let buffer = ByteBuffer::copy_from(&bytes[s.offset as usize..(s.offset + u64::from(s.length)) as usize]);
                let serialized = if let Some(tree) = flat.array_tree() {
                    SerializedArray::from_flatbuffer_and_segment(tree.clone(), BufferHandle::new_host(buffer))?
                } else {
                    SerializedArray::try_from(buffer)?
                };
                let mut encodings = Vec::new();
                encoding_inventory(&serialized, flat.array_ctx(), &mut encodings);
                let expected = match *name {
                    "payload" => "vortex.varbinview",
                    "price" => "vortex.decimal",
                    _ => "vortex.primitive",
                };
                assert_eq!(encodings[0], expected, "serialized root encoding for {name}");
                if large && *name == "payload" {
                    assert!(s.length > 64 * 1024 * 1024, "payload leaf itself must exceed 64 MiB");
                }
                let encoding_json = encodings.iter().map(|id| format!("\"{id}\"")).collect::<Vec<_>>().join(",");
                inventory.push(format!("{{\"field\":\"{name}\",\"begin\":{},\"end\":{},\"offset\":{},\"length\":{},\"encodings\":[{encoding_json}]}}", index * rows as usize, (index + 1) * rows as usize, s.offset, s.length));
            }
        }
        let name = if large { "batch_transport" } else { "batch_policy" };
        std::fs::write(dir.join(format!("{name}.vortex")), &bytes)?;
        std::fs::write(dir.join(format!("{name}.json")), format!("{{\"rows\":{row_count},\"largest_segment\":{largest},\"file_bytes\":{},\"segments\":[{}]}}\n",bytes.len(),inventory.join(",")))?;
        println!("{name}: rows={row_count}, file_bytes={}, largest_segment={largest}", bytes.len());
    }
    Ok(())
}
