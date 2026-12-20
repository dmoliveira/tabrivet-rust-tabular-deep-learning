//! Borrow category strings from the CSV records until the callback returns.
use anyhow::Result;
use std::fs::File;
use tabrivet::Row;

pub fn for_each(
    mut file: csv::Reader<File>,
    cap: usize,
    mut visit: impl FnMut(&[csv::StringRecord], &[Row<'_>]) -> Result<()>,
) -> Result<()> {
    let mut lines = vec![csv::StringRecord::new(); cap];
    let mut numbers = vec![[None; 4]; cap];
    loop {
        let mut n = 0;
        while n < cap && file.read_record(&mut lines[n])? {
            for (j, value) in numbers[n].iter_mut().enumerate() {
                *value = Some(lines[n][5 + j].parse::<f32>()?);
            }
            n += 1;
        }
        if n == 0 {
            return Ok(());
        }
        let pages: Vec<_> = lines[..n]
            .iter()
            .map(|line| [0, 1, 2, 3, 4].map(|i| Some(&line[i])))
            .collect();
        let rows: Vec<_> = (0..n).map(|i| Row::new(&numbers[i], &pages[i])).collect();
        visit(&lines[..n], &rows)?;
    }
}
