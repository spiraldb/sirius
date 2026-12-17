// Regenerate from the Sirius root:
//   SIRIUS_VORTEX_SOURCE_DIR=<vortex checkout> pixi run bash test/cpp/integration/data/vortex/generate_fixtures.sh
// Uses an archive of the selected Vortex checkout. Flat layout preserves names and encodings.

use std::{path::Path, sync::Arc};
use vortex::VortexSessionDefault;
use vortex::array::{
    ArrayRef, IntoArray, VortexSessionExecute,
    arrays::struct_::StructArrayExt,
    arrays::{
        BoolArray, ConstantArray, DecimalArray, DictArray, FixedSizeListArray, ListArray,
        PrimitiveArray, StructArray, UnionArray,
    },
    stream::ArrayStreamExt,
    validity::Validity,
};
use vortex::dtype::{
    DType, DecimalDType, DecimalType, FieldNames, Nullability, PType, UnionVariants,
};
use vortex::encodings::{runend::RunEnd, sparse::Sparse};
use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt, WriteStrategyBuilder};
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::scalar::Scalar;
use vortex::session::VortexSession;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

async fn write(session: &VortexSession, path: &Path, array: ArrayRef, list: bool) -> Result<()> {
    let strategy = if list {
        WriteStrategyBuilder::from_session(session)
            .with_list_layout()
            .build()
    } else {
        Arc::new(FlatLayoutStrategy::default())
    };
    let mut buffer = vortex::buffer::ByteBufferMut::empty();
    session
        .write_options()
        .disable_editions()
        .with_strategy(strategy)
        .write(&mut buffer, array.to_array_stream())
        .await?;
    std::fs::write(path, &buffer[..])?;
    Ok(())
}

async fn write_schema_fixture(session: &VortexSession, path: &Path, array: ArrayRef) -> Result<()> {
    // Union and Variant statistics builders are not implemented; these files
    // exercise bind rejection, so omit file-level statistics.
    let mut buffer = vortex::buffer::ByteBufferMut::empty();
    session
        .write_options()
        .disable_editions()
        .with_file_statistics(vec![])
        .with_strategy(Arc::new(FlatLayoutStrategy::default()))
        .write(&mut buffer, array.to_array_stream())
        .await?;
    std::fs::write(path, &buffer[..])?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let dir = std::env::args().nth(1).expect("output directory");
    let dir = Path::new(&dir);
    let session = VortexSession::default();
    // The default writer narrows small decimals. FlatLayout writes these i128
    // buffers directly, preserving the storage that cuDF must narrow at export.
    let d9 = DecimalArray::from_option_iter(
        [
            Some(0i128),
            Some(999_999_999),
            Some(-999_999_999),
            None,
            Some(12_345),
            Some(-6_789),
        ],
        DecimalDType::new(9, 2),
    );
    let d15 = DecimalArray::from_option_iter(
        [
            Some(0i128),
            Some(999_999_999_999_999),
            Some(-999_999_999_999_999),
            None,
            Some(12_345),
            Some(-6_789),
        ],
        DecimalDType::new(15, 2),
    );
    assert_eq!(d9.values_type(), DecimalType::I128);
    assert_eq!(d15.values_type(), DecimalType::I128);
    let root = StructArray::from_fields(&[
        ("id", PrimitiveArray::from_iter(0..6i32).into_array()),
        ("d9", d9.into_array()),
        ("d15", d15.into_array()),
    ])?;
    write(
        &session,
        &dir.join("decimal_i128.vortex"),
        root.into_array(),
        false,
    )
    .await?;
    let file = session
        .open_options()
        .open_buffer(vortex::buffer::ByteBuffer::copy_from(&std::fs::read(
            dir.join("decimal_i128.vortex"),
        )?))?;
    let stored = file
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?
        .execute::<StructArray>(&mut session.create_execution_ctx())?;
    for field in stored.iter_unmasked_fields() {
        if matches!(field.dtype(), DType::Decimal(..)) {
            let decimal = field
                .clone()
                .execute::<DecimalArray>(&mut session.create_execution_ctx())?;
            assert_eq!(decimal.values_type(), DecimalType::I128);
        }
    }
    let union = UnionArray::try_new(
        PrimitiveArray::from_iter([5u8, 9, 5]).into_array(),
        UnionVariants::try_new(
            ["number", "flag"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Bool(Nullability::NonNullable),
            ],
            vec![5, 9],
        )?,
        vec![
            PrimitiveArray::from_iter([10i32, 0, 30]).into_array(),
            BoolArray::from_iter([false, true, false]).into_array(),
        ],
    )?
    .into_array();
    for (name, array) in [
        ("union_root.vortex", union.clone()),
        (
            "union_column.vortex",
            StructArray::from_fields(&[("u", union.clone())])?.into_array(),
        ),
        (
            "union_list.vortex",
            StructArray::from_fields(&[(
                "u",
                ListArray::try_new(
                    union.clone(),
                    PrimitiveArray::from_iter([0u32, 1, 2, 3]).into_array(),
                    Validity::NonNullable,
                )?
                .into_array(),
            )])?
            .into_array(),
        ),
        (
            "union_array.vortex",
            StructArray::from_fields(&[(
                "u",
                FixedSizeListArray::try_new(union, 1, Validity::NonNullable, 3)?.into_array(),
            )])?
            .into_array(),
        ),
    ] {
        write_schema_fixture(&session, &dir.join(name), array).await?;
    }
    let variant =
        ConstantArray::new(Scalar::null(DType::Variant(Nullability::Nullable)), 3).into_array();
    for (name, array) in [
        (
            "variant_struct.vortex",
            StructArray::from_fields(&[(
                "s",
                StructArray::from_fields(&[
                    ("v", variant.clone()),
                    ("id", PrimitiveArray::from_iter([1i32, 2, 3]).into_array()),
                ])?
                .into_array(),
            )])?
            .into_array(),
        ),
        (
            "variant_list.vortex",
            StructArray::from_fields(&[(
                "v",
                ListArray::try_new(
                    variant.clone(),
                    PrimitiveArray::from_iter([0u32, 1, 2, 3]).into_array(),
                    Validity::NonNullable,
                )?
                .into_array(),
            )])?
            .into_array(),
        ),
        (
            "variant_array.vortex",
            StructArray::from_fields(&[(
                "v",
                FixedSizeListArray::try_new(variant, 1, Validity::NonNullable, 3)?.into_array(),
            )])?
            .into_array(),
        ),
    ] {
        write_schema_fixture(&session, &dir.join(name), array).await?;
    }
    for (name, fields) in [
        ("duplicate_root.vortex", vec!["a", "a"]),
        ("duplicate_root_empty.vortex", vec!["", ""]),
    ] {
        let array = StructArray::try_new(
            FieldNames::from(fields),
            [
                PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array(),
                PrimitiveArray::from_iter([10i32, 20, 30, 40]).into_array(),
            ],
            4,
            Validity::NonNullable,
        )?;
        // Keep the original duplicate-root fixture's edition settings unchanged.
        let mut buffer = vortex::buffer::ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(Arc::new(FlatLayoutStrategy::default()))
            .write(&mut buffer, array.into_array().to_array_stream())
            .await?;
        std::fs::write(dir.join(name), &buffer[..])?;
    }
    let unnamed = StructArray::try_new(
        FieldNames::from(vec!["", ""]),
        [
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(30), Some(40)]).into_array(),
            PrimitiveArray::from_option_iter([Some(100i32), Some(200), None, Some(400)])
                .into_array(),
        ],
        4,
        Validity::from_iter([true, true, false, true]),
    )?;
    let root = StructArray::from_fields(&[
        ("id", PrimitiveArray::from_iter(0..4i32).into_array()),
        ("s", unnamed.into_array()),
    ])?;
    write(
        &session,
        &dir.join("unnamed_struct.vortex"),
        root.into_array(),
        false,
    )
    .await?;

    const N: usize = 30_000;
    let p = PrimitiveArray::from_option_iter((0..N).map(|i| (i % 7 != 0).then_some(i as i32)))
        .into_array();
    let inner = StructArray::try_from_iter_with_validity(
        [("z", p.clone())],
        Validity::from_iter((0..N).map(|i| i % 5 != 0)),
    )?
    .into_array();
    let elements = StructArray::try_from_iter_with_validity(
        [("p", p), ("y", inner)],
        Validity::from_iter((0..N).map(|i| i % 3 != 0)),
    )?
    .into_array();
    let offsets = PrimitiveArray::from_iter(0..=N as u32).into_array();
    let lists =
        ListArray::try_new(elements.clone(), offsets.clone(), Validity::NonNullable)?.into_array();
    let nullable_lists = ListArray::try_new(
        elements,
        offsets,
        Validity::from_iter((0..N).map(|i| i % 11 != 0)),
    )?
    .into_array();
    let root = StructArray::from_fields(&[
        ("id", PrimitiveArray::from_iter(0..N as i32).into_array()),
        ("lns", lists),
        ("nullable_lists", nullable_lists),
    ])?;
    // Exercises a known StructReader limitation: the experimental list
    // layout reads NULL struct elements as all-NULL structs.
    write(
        &session,
        &dir.join("list_nullable_struct.vortex"),
        root.into_array(),
        true,
    )
    .await?;

    let codes =
        PrimitiveArray::from_option_iter((0..N).map(|i| (i % 7 != 0).then_some((i % 4) as u8)))
            .into_array();
    let dict = DictArray::try_new(
        codes,
        PrimitiveArray::from_option_iter([Some(0i32), Some(1), None, Some(3)]).into_array(),
    )?
    .into_array();
    let mut ctx = session.create_execution_ctx();
    let runs = RunEnd::try_new(
        PrimitiveArray::from_iter((1..=300u32).map(|i| i * 100)).into_array(),
        PrimitiveArray::from_option_iter((0..300).map(|i| (i % 5 != 0).then_some((i % 9) as i32)))
            .into_array(),
        &mut ctx,
    )?
    .into_array();
    let sparse = Sparse::try_new(
        PrimitiveArray::from_iter((0..N as u32).step_by(97)).into_array(),
        PrimitiveArray::from_option_iter((0..N as u32).step_by(97).map(|i| Some((i % 13) as i32)))
            .into_array(),
        N,
        Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
    )?
    .into_array();
    let root = StructArray::from_fields(&[
        ("id", PrimitiveArray::from_iter(0..N as i32).into_array()),
        ("dict", dict),
        ("runs", runs),
        ("sparse", sparse),
        ("constant", ConstantArray::new(42i32, N).into_array()),
        (
            "null_constant",
            ConstantArray::new(
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
                N,
            )
            .into_array(),
        ),
    ])?;
    let root = root.into_array();
    let tree = root.display_tree().to_string();
    for encoding in [
        "vortex.dict",
        "vortex.runend",
        "vortex.sparse",
        "vortex.constant",
    ] {
        assert!(tree.contains(encoding), "missing {encoding}: {tree}");
    }
    println!("{tree}");
    write(
        &session,
        &dir.join("encoded_pushdown.vortex"),
        root.into_array(),
        false,
    )
    .await?;
    Ok(())
}
