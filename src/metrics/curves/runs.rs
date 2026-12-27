//! Bounded external sort shared by the compact and wide binary ranking keys.
//! Compare integers, not their little-endian encodings.
use anyhow::{Result, ensure};
use std::{
    collections::BinaryHeap,
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, Write},
};

pub(crate) trait Key<const N: usize>: Copy + Ord + Into<u128> {
    fn encode(self) -> [u8; N];
    fn decode(bytes: [u8; N]) -> Self;
}

impl Key<8> for u64 {
    fn encode(self) -> [u8; 8] {
        self.to_le_bytes()
    }
    fn decode(bytes: [u8; 8]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

impl Key<16> for u128 {
    fn encode(self) -> [u8; 16] {
        self.to_le_bytes()
    }
    fn decode(bytes: [u8; 16]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

// Keep at most one sorted file per power-of-two number of chunks.
#[derive(Default)]
pub(crate) struct Runs<K, const N: usize, const CHUNK: usize> {
    pub(super) buffer: Vec<K>,
    levels: Vec<Option<File>>,
}

impl<K: Key<N>, const N: usize, const CHUNK: usize> Runs<K, N, CHUNK> {
    pub(super) fn push_key(&mut self, key: K) -> Result<()> {
        if self.buffer.len() == CHUNK {
            self.spill()?;
        }
        self.buffer.push(key);
        Ok(())
    }

    fn spill(&mut self) -> Result<()> {
        self.buffer.sort_unstable();
        let mut run = write_run(|out| {
            for key in self.buffer.drain(..).rev() {
                out.write_all(&key.encode())?;
            }
            Ok(())
        })?;
        for slot in &mut self.levels {
            let Some(old) = slot.take() else {
                *slot = Some(run);
                return Ok(());
            };
            run = write_run(|out| merge([old, run], |key: K| Ok(out.write_all(&key.encode())?)))?;
        }
        self.levels.push(Some(run));
        Ok(())
    }

    // The low bit is the label. Count one complete tie even if it spans
    // multiple runs, read blocks and the in-memory tail.
    pub(super) fn ties(mut self, mut visit: impl FnMut(u128, [u64; 2])) -> Result<()> {
        let mut previous = None;
        let mut counts = [0; 2];
        let mut push = |value: K| {
            let value = value.into();
            let key = value >> 1;
            if let Some(old) = previous.replace(key)
                && key != old
            {
                visit(old, counts);
                counts = [0; 2];
            }
            counts[(value & 1) as usize] += 1;
        };
        self.buffer.sort_unstable();
        if !self.levels.is_empty() {
            // The tail already fits the score buffer. Merge it in place,
            // avoiding one temporary file, its write and its read.
            merge(self.levels.into_iter().flatten(), |key: K| {
                while self.buffer.last().is_some_and(|&last| last >= key) {
                    push(self.buffer.pop().unwrap());
                }
                push(key);
                Ok(())
            })?;
        }
        for key in self.buffer.into_iter().rev() {
            push(key);
        }
        if let Some(key) = previous {
            visit(key, counts);
        }
        Ok(())
    }
}

fn write_run(write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<File> {
    let mut writer = BufWriter::with_capacity(128 << 10, tempfile::tempfile()?);
    write(&mut writer)?;
    let mut file = writer.into_inner().map_err(|e| e.into_error())?;
    file.rewind()?;
    Ok(file)
}

fn merge<K: Key<N>, const N: usize>(
    files: impl IntoIterator<Item = File>,
    mut emit: impl FnMut(K) -> Result<()>,
) -> Result<()> {
    const BLOCK: usize = 64 << 10;
    const { assert!(BLOCK.is_multiple_of(N)) };
    let mut readers = Vec::new();
    let mut heap = BinaryHeap::new();
    let next = |reader: &mut BufReader<File>| -> Result<K> {
        let mut key = [0; N];
        reader.read_exact(&mut key)?;
        Ok(K::decode(key))
    };
    let mut files = files.into_iter().peekable();
    while let Some(mut file) = files.next() {
        let bytes = file.metadata()?.len();
        ensure!(
            bytes > 0 && bytes.is_multiple_of(N as u64),
            "incomplete binary score run"
        );
        if readers.is_empty() && files.peek().is_none() {
            // A single sorted run needs no heap or per-record reads.
            let mut block = vec![0; BLOCK];
            let mut left = bytes;
            while left != 0 {
                let n = left.min(BLOCK as u64) as usize;
                file.read_exact(&mut block[..n])?;
                for &key in block[..n].as_chunks::<N>().0 {
                    emit(K::decode(key))?;
                }
                left -= n as u64;
            }
            return Ok(());
        }
        let mut reader = BufReader::with_capacity(BLOCK, file);
        heap.push((next(&mut reader)?, readers.len()));
        readers.push((reader, bytes / N as u64 - 1));
    }
    while let Some(mut head) = heap.peek_mut() {
        let (key, i) = *head;
        emit(key)?;
        let (reader, remaining) = &mut readers[i];
        if *remaining != 0 {
            head.0 = next(reader)?;
            *remaining -= 1;
        } else {
            std::collections::binary_heap::PeekMut::pop(head);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_auc_spills_one_full_buffer_and_merges_the_tail_in_memory() -> Result<()> {
        let mut scores: super::super::Scores = Runs::default();
        let capacity = 1 << 20;
        for i in 0..capacity {
            scores.push(0., i % 2)?;
        }
        assert!(scores.levels.is_empty());
        scores.push(0., 1)?;
        assert_eq!(scores.buffer.len(), 1);
        let run = scores.levels[0].as_ref().unwrap();
        assert_eq!(run.metadata()?.len(), 8 << 20);
        assert_eq!(scores.finish(|_, _| {})?.0, Some(0.5));
        Ok(())
    }

    #[test]
    fn a_half_written_wide_key_is_not_a_compact_record() -> Result<()> {
        for bytes in [0, 8, 24] {
            let file = tempfile::tempfile()?;
            file.set_len(bytes)?;
            let err = merge([file], |_: u128| panic!("partial run emitted a score")).unwrap_err();
            assert!(err.to_string().contains("incomplete binary score run"));
        }
        Ok(())
    }
}
