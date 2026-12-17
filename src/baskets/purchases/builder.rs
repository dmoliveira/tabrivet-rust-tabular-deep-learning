//! Single-pass ingestion. One backward link per event replaces the repeated
//! 64-bit shopper IDs; the hash table only has one entry per distinct ID.
use super::{PACKED_LAST_DAY, PurchaseHistory, Shoppers, Storage, check_width, compact_row, pack};
use crate::data::Decoder;
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};

struct Link {
    day: u32,
    item: u32,
    previous: u32, // one-based; zero ends this shopper's chain
}

/// Build a [`PurchaseHistory`] as purchases arrive in arbitrary order.
/// `max_events` limits input rows, **including** same-day duplicates.
/// The builder stores 12 bytes per event plus a hash table of shopper
/// IDs and chain heads. Finishing also needs space for the output index.
/// This is a row limit, not a limit on process RAM or spare capacity.
///
/// ```
/// use tabrivet::baskets::PurchaseHistoryBuilder;
/// let mut sales = PurchaseHistoryBuilder::new(3, 4)?;
/// sales.push(4, 7, 1)?;
/// sales.push(5, 8, 0)?;
/// sales.push(2, 7, 1)?;
/// sales.push(2, 7, 1)?;
/// assert_eq!(sales.events(), 4);
/// let log = sales.finish()?;
/// let mut caller = log.history_session(36)?;
/// assert_eq!(caller.row(5, 7), [(1, 2.)]); // two distinct days
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct PurchaseHistoryBuilder {
    items: usize,
    max_events: u32,
    heads: HashMap<u64, u32>,
    links: Vec<Link>,
    last_day: u32,
}

impl PurchaseHistoryBuilder {
    /// Set the full catalog width (2–4,096) and input limit. A limit of
    /// zero accepts only an empty log. No event storage is reserved yet.
    pub fn new(items: usize, max_events: u32) -> Result<Self> {
        check_width(items)?;
        Ok(Self {
            items,
            max_events,
            heads: HashMap::new(),
            links: Vec::new(),
            last_day: 0,
        })
    }

    /// Number of accepted events, before removing duplicates.
    pub fn events(&self) -> u32 {
        self.links.len() as u32
    }

    /// Append a zero-based item ID for one shopper and day. If the item
    /// is invalid or a limit is exceeded, earlier events remain usable.
    pub fn push(&mut self, day: u32, shopper: u64, item: usize) -> Result<()> {
        ensure!(item < self.items, "unknown item index");
        ensure!(
            self.events() < self.max_events,
            "purchase input exceeds {} events",
            self.max_events
        );
        // Reserve before changing a chain head. Grow by half, clipping
        // the last reservation at the declared raw event limit.
        let n = self.links.len();
        if n == self.links.capacity() {
            let extra = (n / 2).max(8).min(self.max_events as usize - n);
            self.links.try_reserve_exact(extra)?;
        }
        if self.heads.len() == self.heads.capacity() && !self.heads.contains_key(&shopper) {
            self.heads.try_reserve(1)?;
        }
        let previous = self.heads.insert(shopper, self.events() + 1).unwrap_or(0);
        self.links.push(Link {
            day,
            item: item as u32,
            previous,
        });
        self.last_day = self.last_day.max(day);
        Ok(())
    }

    /// Sort and deduplicate each shopper's events and release the staging
    /// buffers. Even a late day at or above 2²⁰ selects wide storage for
    /// the whole index, just as in [`PurchaseHistory::new`].
    pub fn finish(self) -> Result<PurchaseHistory> {
        let mut shoppers = Shoppers::new();
        shoppers.try_reserve_exact(self.heads.len())?;
        shoppers.extend(self.heads.into_iter().map(|(id, head)| (id, head as usize)));
        shoppers.sort_unstable_by_key(|s| s.0);
        let visits = if self.last_day <= PACKED_LAST_DAY {
            Storage::Packed(flatten(&self.links, &mut shoppers, pack)?)
        } else {
            Storage::Wide(flatten(&self.links, &mut shoppers, |day, item| {
                (day, item)
            })?)
        };
        Ok(PurchaseHistory {
            items: self.items,
            shoppers,
            visits,
        })
    }
}

// Consume each chain once. Reuse its head slot as the exclusive end in
// the final index. Compact before appending the next shopper's purchases.
fn flatten<T: Copy + Ord>(
    links: &[Link],
    shoppers: &mut [(u64, usize)],
    encode: impl Fn(u32, u32) -> T,
) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(links.len())?;
    for (_, head) in shoppers {
        let start = values.len();
        let mut next = *head;
        while next != 0 {
            let link = &links[next - 1];
            values.push(encode(link.day, link.item));
            next = link.previous as usize;
        }
        let end = values.len();
        *head = compact_row(&mut values, start..end, start);
        values.truncate(*head);
    }
    Ok(values)
}

impl PurchaseHistory {
    /// Read a UTF-8 purchase CSV in one pass using [`PurchaseHistoryBuilder`].
    /// Supply the full catalog width and a limit on raw records, excluding
    /// the header. A header-only file is valid. Require `day` (`u32`),
    /// `shopper` (`u64`) and `item` (zero-based product ID) in any order.
    /// Trim whitespace before parsing. Extra columns are allowed; all rows
    /// must match the header width. Uses the [bounded CSV decoder](crate::data)
    /// with strict quoting. An error never returns a partial index.
    ///
    /// ```no_run
    /// use std::path::Path;
    /// use tabrivet::baskets::PurchaseHistory;
    /// let path = Path::new("examples/retail/events.csv");
    /// let log = PurchaseHistory::from_csv(path, 128, 100_000)?;
    /// assert_eq!(log.purchased_items(297..304)?.len(), 126);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn from_csv(path: &Path, items: usize, max_events: u32) -> Result<Self> {
        let mut builder = PurchaseHistoryBuilder::new(items, max_events)?;
        let (mut csv, columns) = Decoder::open_strict(path, false)?;
        let column = |name: &str| {
            columns
                .get(name)
                .copied()
                .with_context(|| format!("missing CSV column {name}"))
        };
        let (day, shopper, item) = (column("day")?, column("shopper")?, column("item")?);
        let width = columns.len();
        loop {
            let row = u64::from(builder.events()) + 1;
            let Some(fields) = csv.read().with_context(|| format!("purchase row {row}"))? else {
                break;
            };
            ensure!(
                fields.len() == width,
                "purchase row {row}: expected {width} columns, got {}",
                fields.len()
            );
            let invalid = |name: &str| format!("purchase row {row}: invalid {name}");
            builder
                .push(
                    fields.field(day).parse().with_context(|| invalid("day"))?,
                    fields
                        .field(shopper)
                        .parse()
                        .with_context(|| invalid("shopper"))?,
                    fields
                        .field(item)
                        .parse()
                        .with_context(|| invalid("item"))?,
                )
                .with_context(|| format!("purchase row {row}"))?;
        }
        drop(csv);
        builder.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::fs;

    #[test]
    fn rejected_events_do_not_consume_a_slot_or_change_the_encoding() -> Result<()> {
        for items in [0, 1, 4097, usize::MAX] {
            assert!(PurchaseHistoryBuilder::new(items, 4).is_err());
        }
        let mut builder = PurchaseHistoryBuilder::new(4096, 3)?;
        builder.push(2, u64::MAX, 4095)?;
        assert!(builder.push(u32::MAX, 0, 4096).is_err());
        assert_eq!(builder.events(), 1);
        builder.push(2, u64::MAX, 4095)?;
        builder.push(2, 0, 4095)?;
        assert!(builder.push(u32::MAX, 1, 0).is_err());
        assert_eq!(builder.events(), 3);
        let log = builder.finish()?;
        assert_eq!(log.storage_bytes(), 2 * size_of::<(u64, usize)>() + 8);
        let mut caller = log.history_session(4096 * 12)?;
        for id in [u64::MAX, 0] {
            assert_eq!(caller.row(3, id), [(4095, 1.)]);
        }
        assert!(caller.row(3, 1).is_empty());
        Ok(())
    }

    #[test]
    fn named_fields_and_raw_limits_apply_even_to_duplicates() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("sales.csv");
        fs::write(&path, "shopper,other,item,day\n")?;
        let empty = PurchaseHistory::from_csv(&path, 2, 0)?;
        assert_eq!(empty.storage_bytes(), 0);
        fs::write(
            &path,
            "\u{feff}shopper,other,item, day \r\n7,\"a,b\r\nc\", 1,\"2\"\r\n8,雪,0,1048576\r\n7,,1,2",
        )?;
        let log = PurchaseHistory::from_csv(&path, 2, 3)?;
        assert_eq!(log.storage_bytes(), 2 * size_of::<(u64, usize)>() + 16);
        assert_eq!(log.purchased_items(2..1048576)?, [1]);
        assert_eq!(log.purchased_items(1048576..1048577)?, [0]);
        let err = PurchaseHistory::from_csv(&path, 2, 2).err().unwrap();
        assert!(format!("{err:#}").contains("purchase row 3: purchase input exceeds 2 events"));
        Ok(())
    }

    #[test]
    fn bad_headers_and_late_invalid_fields_fail_the_whole_import() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("sales.csv");
        for header in ["", "date,shopper,item", "day,shopper,item, item"] {
            fs::write(&path, header)?;
            assert!(PurchaseHistory::from_csv(&path, 2, 0).is_err());
        }
        for tail in [
            &b"2,0,0"[..],
            b"2,0,0,\xff",
            b"2,0,0,\"unfinished",
            b"2,0,2,",
            b"2,18446744073709551616,0,",
            b"4294967296,0,0,",
            b"0,1,-1,",
        ] {
            let mut data = b"day,shopper,item,note\n1,2,0,ok\n".to_vec();
            data.extend_from_slice(tail);
            fs::write(&path, data)?;
            let err = PurchaseHistory::from_csv(&path, 2, 2).err().unwrap();
            assert!(err.to_string().starts_with("purchase row 2"), "{err:#}");
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn interleaved_chains_match_bulk_indexing(
            events in prop::collection::vec((0u32..21, 0u64..13, 0usize..8), 0..200),
            offset in prop_oneof![Just(0u32), Just(PACKED_LAST_DAY - 10), Just(u32::MAX - 21)],
            stride in prop_oneof![Just(1u64), Just(u64::MAX / 12)],
            cutoff in 0u32..22,
        ) {
            let mut builder = PurchaseHistoryBuilder::new(8, events.len() as u32).unwrap();
            let events = events.into_iter().map(|(d, s, i)| (d + offset, s * stride, i));
            for (day, id, item) in events.clone() {
                builder.push(day, id, item).unwrap();
            }
            let log = builder.finish().unwrap();
            let bulk = PurchaseHistory::new(8, events).unwrap();
            prop_assert_eq!(&log.shoppers, &bulk.shoppers);
            prop_assert_eq!(log.storage_bytes(), bulk.storage_bytes());
            let ids: Vec<_> = (0..=12).rev().map(|k| k * stride).collect();
            prop_assert_eq!(log.history_for(offset + cutoff, &ids, 1024).unwrap(),
                            bulk.history_for(offset + cutoff, &ids, 1024).unwrap());
            let range = offset..offset + cutoff;
            prop_assert_eq!(log.purchased_items(range.clone()).unwrap(),
                            bulk.purchased_items(range).unwrap());
        }
    }
}
