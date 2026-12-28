//! Deterministic, disjoint train and validation IDs in two formats.
use anyhow::{Result, ensure};
use parquet::{
    basic::Compression,
    data_type::{ByteArray, ByteArrayType, DoubleType, Int32Type, Int64Type},
    file::{properties::WriterProperties, writer::SerializedFileWriter},
    schema::parser::parse_message_type,
};
use std::{
    fs::{self, File},
    path::Path,
    sync::Arc,
};

pub const EXTRA: usize = 32;

fn unused(id: usize, col: usize) -> i32 {
    (id as u32).wrapping_mul(2654435761).rotate_left(col as u32) as i32
}

fn label(id: usize) -> i32 {
    i32::from(id % 5 < 2)
}

fn feature(id: usize) -> Option<f64> {
    (!id.is_multiple_of(7)).then(|| (id % 19) as f64 / 4.)
}

fn site(id: usize) -> Option<&'static str> {
    (!id.is_multiple_of(11)).then_some(["north", "east,west", "café"][id % 3])
}

pub fn names(wide: bool) -> Vec<String> {
    let mut names = ["id", "x", "site", "y"].map(String::from).to_vec();
    if wide {
        names.extend((0..EXTRA).map(|i| format!("unused{i}")));
    }
    names
}

fn write_shard(path: &Path, start: usize, size: usize) -> Result<()> {
    let mut schema = "message readings { REQUIRED INT64 id; OPTIONAL DOUBLE x; OPTIONAL BINARY site (UTF8); REQUIRED INT32 y;".to_owned();
    for i in 0..EXTRA {
        schema.push_str(&format!(" REQUIRED INT32 unused{i};"));
    }
    schema.push('}');
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let mut writer = SerializedFileWriter::new(
        File::create_new(path)?,
        Arc::new(parse_message_type(&schema)?),
        Arc::new(props),
    )?;
    for first in [start, start + size] {
        let ids = first..first + size;
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        column.typed::<Int64Type>().write_batch(
            &ids.clone().map(|i| i as i64).collect::<Vec<_>>(),
            None,
            None,
        )?;
        column.close()?;
        let mut column = group.next_column()?.unwrap();
        let levels: Vec<_> = ids
            .clone()
            .map(|i| i16::from(feature(i).is_some()))
            .collect();
        column.typed::<DoubleType>().write_batch(
            &ids.clone().filter_map(feature).collect::<Vec<_>>(),
            Some(&levels),
            None,
        )?;
        column.close()?;
        let mut column = group.next_column()?.unwrap();
        let levels: Vec<_> = ids.clone().map(|i| i16::from(site(i).is_some())).collect();
        let values = ids
            .clone()
            .filter_map(site)
            .map(ByteArray::from)
            .collect::<Vec<_>>();
        column
            .typed::<ByteArrayType>()
            .write_batch(&values, Some(&levels), None)?;
        column.close()?;
        let mut column = group.next_column()?.unwrap();
        column.typed::<Int32Type>().write_batch(
            &ids.clone().map(label).collect::<Vec<_>>(),
            None,
            None,
        )?;
        column.close()?;
        for i in 0..EXTRA {
            let mut column = group.next_column()?.unwrap();
            let values = ids.clone().map(|id| unused(id, i)).collect::<Vec<_>>();
            column
                .typed::<Int32Type>()
                .write_batch(&values, None, None)?;
            column.close()?;
        }
        ensure!(group.next_column()?.is_none());
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

pub fn generate(dir: &Path, group_size: usize) -> Result<()> {
    ensure!((4..=65536).contains(&group_size));
    fs::create_dir(dir)?;
    for (split, start, shards) in [("train", 0, 2), ("valid", 4 * group_size, 1)] {
        let mut out = csv::Writer::from_path(dir.join(format!("{split}.csv")))?;
        out.write_record(names(true))?;
        let mut paths = Vec::new();
        for index in 0..shards {
            let path = format!("{split}-{index}.parquet");
            let first = start + 2 * index * group_size;
            write_shard(&dir.join(&path), first, group_size)?;
            paths.push(path);
            for id in first..first + 2 * group_size {
                let mut row = vec![
                    id.to_string(),
                    feature(id)
                        .map(|x| ryu::Buffer::new().format(x).to_owned())
                        .unwrap_or_default(),
                    site(id).unwrap_or_default().into(),
                    label(id).to_string(),
                ];
                row.extend((0..EXTRA).map(|i| unused(id, i).to_string()));
                out.write_record(row)?;
            }
        }
        out.flush()?;
        for (prefix, wide) in [("", false), ("wide-", true)] {
            fs::write(
                dir.join(format!("{prefix}{split}.parquet.toml")),
                format!("columns = {:?}\nshards = {paths:?}\n", names(wide)),
            )?;
        }
    }
    for (name, suffix) in [("csv", "csv"), ("parquet", "parquet.toml")] {
        fs::write(
            dir.join(format!("model-{name}.yaml")),
            format!(
                "version: 1
data: {{train: train.{suffix}, validation: valid.{suffix}}}
schema: {{task: binary, target: y, features: [x], categorical: [site]}}
model: {{width: 8, blocks: 1}}
training: {{seed: 19, epochs: 3, batch_size: 3, shuffle_batches: 2, patience: 0, dropout: 0.1}}
"
            ),
        )?;
    }
    Ok(())
}
