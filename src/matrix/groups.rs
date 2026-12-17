//! First-occurrence grouping without copying row contents into keys.
use super::{CsrMatrix, DenseMatrix};
use anyhow::{Result, ensure};
use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
};

/// First occurrences and the matching group ID for every original row.
/// IDs follow input order, regardless of hash order. Indices are zero-based.
///
/// Build with [`DenseMatrix::row_groups`] or [`CsrMatrix::row_groups`].
/// Group only the features used for scoring. Keep the original labels:
/// two identical inputs can have different outcomes.
///
/// ```
/// use tabrivet::matrix::DenseMatrix;
/// let x = DenseMatrix::from_flat(2, vec![4., 2., 1., 3., 4., 2.])?;
/// let groups = x.row_groups(5 * size_of::<usize>())?;
/// assert_eq!(groups.representatives(), [0, 1]);
/// assert_eq!(groups.inverse(), [0, 1, 0]);
/// let distinct = x.select_rows(groups.representatives(), 16)?;
/// assert_eq!(distinct.select_rows(groups.inverse(), 24)?, x);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowGroups {
    representatives: Vec<usize>,
    inverse: Vec<usize>,
}

/// One result per distinct input, readable in the original order.
/// Both [`Self::get`] and [`Self::iter`] borrow the stored results.
/// No per-row copies are needed, even for large vectors.
#[derive(Debug)]
pub struct GroupedRows<T> {
    groups: Option<RowGroups>,
    unique: Vec<T>,
}

impl<T> GroupedRows<T> {
    /// Borrow the result at an original row index, or `None` past the end.
    pub fn get(&self, row: usize) -> Option<&T> {
        let i = match &self.groups {
            Some(groups) => *groups.inverse.get(row)?,
            None => row,
        };
        self.unique.get(i)
    }

    /// Visit every original row, including repeats, without allocating.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> + DoubleEndedIterator {
        let ids = self.groups.as_ref().map(RowGroups::inverse);
        let n = ids.map_or(self.unique.len(), <[_]>::len);
        (0..n).map(move |i| &self.unique[ids.map_or(i, |g| g[i])])
    }

    /// The stored results, in first-appearance order.
    pub fn unique(&self) -> &[T] {
        &self.unique
    }

    /// The two index arrays, omitted when all rows were distinct.
    pub fn groups(&self) -> Option<&RowGroups> {
        self.groups.as_ref()
    }
}

// Clone a slice iterator, never its backing data. Equality compares every
// word, including the column IDs in sparse rows, even on a hash collision.
struct Key<I>(I);

impl<I: Clone + Iterator<Item: Eq>> PartialEq for Key<I> {
    fn eq(&self, other: &Self) -> bool {
        self.0.clone().eq(other.0.clone())
    }
}

impl<I: Clone + Iterator<Item: Eq>> Eq for Key<I> {}

impl<I: Clone + ExactSizeIterator<Item: Hash>> Hash for Key<I> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for word in self.0.clone() {
            word.hash(state);
        }
    }
}

impl RowGroups {
    /// Original index of the first row in each group. Pass this slice
    /// to `select_rows` to get the distinct inputs.
    pub fn representatives(&self) -> &[usize] {
        &self.representatives
    }

    /// Group ID of each original row. `inverse()[i]` indexes the
    /// representative rows or their predictions, **not** the original rows.
    pub fn inverse(&self) -> &[usize] {
        &self.inverse
    }

    /// Logical size of the two index arrays, excluding temporary workspace.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(self.representatives()) + size_of_val(self.inverse())
    }

    fn build<I: Clone + ExactSizeIterator<Item: Hash + Eq>>(
        rows: impl ExactSizeIterator<Item = I>,
        max_bytes: usize,
    ) -> Result<Self> {
        let n = rows.len();
        let limit = (max_bytes / size_of::<usize>()).saturating_sub(n);
        ensure!(limit > 0, "row groups exceed {max_bytes} bytes");
        let mut inverse = Vec::new();
        inverse.try_reserve_exact(n)?;
        let mut ids = HashMap::new();
        // Reserve one small batch. For long files, grow with distinct rows.
        ids.try_reserve(n.min(limit).min(512))?;
        for row in rows {
            let next = ids.len();
            ids.try_reserve(1)?;
            let id = *ids.entry(Key(row)).or_insert(next);
            ensure!(id < limit, "row groups exceed {max_bytes} bytes");
            inverse.push(id);
        }
        let count = ids.len();
        drop(ids);

        // Keep exactly one index per representative even in a large batch
        // of identical rows. A new ID is always the next consecutive ID.
        let mut representatives = Vec::new();
        representatives.try_reserve_exact(count)?;
        for (row, &id) in inverse.iter().enumerate() {
            if id == representatives.len() {
                representatives.push(row);
            }
        }
        Ok(Self {
            representatives,
            inverse,
        })
    }

    fn apply<M, T>(
        self,
        input: &M,
        max_bytes: usize,
        select: fn(&M, &[usize], usize) -> Result<M>,
        score: impl FnOnce(&M) -> Result<Vec<T>>,
    ) -> Result<GroupedRows<T>> {
        let n = self.representatives.len();
        let (groups, unique) = if n == self.inverse.len() {
            drop(self);
            (None, score(input)?)
        } else {
            let batch = select(
                input,
                &self.representatives,
                max_bytes - self.storage_bytes(),
            )?;
            (Some(self), score(&batch)?)
        };
        ensure!(
            unique.len() == n,
            "expected {n} results for the distinct rows"
        );
        Ok(GroupedRows { groups, unique })
    }
}

impl DenseMatrix {
    /// Group bit-identical rows, distinguishing `-0.0` from `+0.0`.
    /// `max_bytes` bounds the two [index arrays](RowGroups): one `usize`
    /// per input plus one per distinct row. The temporary hash table
    /// borrows rows and uses space proportional to the distinct row count.
    pub fn row_groups(&self, max_bytes: usize) -> Result<RowGroups> {
        RowGroups::build(
            self.rows().map(|r| r.iter().map(|v| v.to_bits())),
            max_bytes,
        )
    }

    /// Call `score` once with the first occurrences from [`Self::row_groups`].
    /// Return exactly one value per row of that batch. Use a deterministic,
    /// row-independent scorer: this changes batch size and row positions.
    ///
    /// `max_bytes` bounds both index arrays plus the selected float32
    /// matrix. If every row is distinct, the arrays are dropped and `score`
    /// receives the original matrix. The temporary hash table, caller input,
    /// scoring work and returned values are separate.
    ///
    /// ```
    /// use tabrivet::matrix::DenseMatrix;
    /// let x = DenseMatrix::from_flat(1, vec![5., 2., 5.])?;
    /// let answers = x.map_unique_rows(128, |batch| {
    ///     Ok(batch.rows().map(|r| r[0] * 2.).collect())
    /// })?;
    /// assert_eq!(answers.unique(), [10., 4.]);
    /// assert!(answers.iter().copied().eq([10., 4., 10.]));
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn map_unique_rows<T>(
        &self,
        max_bytes: usize,
        score: impl FnOnce(&Self) -> Result<Vec<T>>,
    ) -> Result<GroupedRows<T>> {
        self.row_groups(max_bytes)?
            .apply(self, max_bytes, Self::select_rows, score)
    }
}

impl CsrMatrix {
    /// Group rows by their ordered column IDs and exact float32 bits,
    /// without densifying. All empty rows form one group. CSR omits zeros.
    /// `max_bytes` bounds the two [index arrays](RowGroups), as in
    /// [`DenseMatrix::row_groups`]. Temporary hash storage is separate.
    pub fn row_groups(&self, max_bytes: usize) -> Result<RowGroups> {
        let rows = self.offsets.windows(2).map(|pair| {
            self.entries[pair[0]..pair[1]]
                .iter()
                .map(|&(i, v)| (i, v.to_bits()))
        });
        RowGroups::build(rows, max_bytes)
    }

    /// Call a deterministic, row-independent scorer once on the distinct
    /// sparse rows, in first-appearance order. Return one value per distinct
    /// row. Like [`DenseMatrix::map_unique_rows`], this reuses the original
    /// matrix if all rows differ. `max_bytes` bounds the two index arrays
    /// and selected CSR pairs and offsets, excluding temporary hash storage,
    /// input, scoring work and results.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let x = CsrMatrix::from_triplets(4, 20, [(1, 3, 1.), (3, 3, 1.)])?;
    /// let counts = x.map_unique_rows(128, |batch| Ok(batch.row_lengths().collect()))?;
    /// assert_eq!(counts.unique(), [0, 1]);
    /// assert_eq!(counts.get(3), Some(&1));
    /// assert_eq!(counts.get(4), None);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn map_unique_rows<T>(
        &self,
        max_bytes: usize,
        score: impl FnOnce(&Self) -> Result<Vec<T>>,
    ) -> Result<GroupedRows<T>> {
        self.row_groups(max_bytes)?
            .apply(self, max_bytes, Self::select_rows, score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const WORD: usize = size_of::<usize>();

    #[test]
    fn preserve_dense_zero_signs_and_adjacent_values() -> Result<()> {
        let next = f32::from_bits(1);
        let x = DenseMatrix::from_flat(1, vec![-0., 0., next, -0., -next, 0., next])?;
        let exact = 11 * WORD;
        let groups = x.row_groups(exact)?;
        assert_eq!(groups.representatives(), [0, 1, 2, 4]);
        assert_eq!(groups.inverse(), [0, 1, 2, 0, 3, 1, 2]);
        assert!(x.row_groups(exact - 1).is_err());
        let result = x.map_unique_rows(exact + 16, |m| {
            Ok(m.as_flat().iter().map(|x| Box::new(x.to_bits())).collect())
        })?;
        assert_eq!(result.groups(), Some(&groups));
        assert!(
            result
                .iter()
                .map(|v| **v)
                .eq(x.as_flat().iter().map(|v| v.to_bits()))
        );
        assert!(std::ptr::eq(result.get(0).unwrap(), result.get(3).unwrap()));
        assert!(result.get(usize::MAX).is_none());
        assert!(
            x.map_unique_rows::<()>(exact + 15, |_| unreachable!())
                .is_err()
        );
        let csr = x.to_sparse(1024)?;
        assert_eq!(csr.row_groups(10 * WORD)?.inverse(), [0, 0, 1, 0, 2, 0, 1]);
        Ok(())
    }

    #[test]
    fn include_sparse_columns_and_empty_rows_in_a_wide_matrix() -> Result<()> {
        let last = i32::MAX as usize - 1;
        let x = CsrMatrix::from_triplets(
            6,
            i32::MAX as usize,
            [(0, last, 1.), (2, 0, 1.), (3, last, 1.), (4, last, -1.)],
        )?;
        let budget = 10 * WORD + 5 * WORD + 3 * 8;
        let answers = x.map_unique_rows(budget, |m| {
            assert_eq!(m.shape(), (4, i32::MAX as usize));
            Ok((0..4).map(|i| m.row(i).unwrap().to_vec()).collect())
        })?;
        assert_eq!(answers.groups().unwrap().inverse(), [0, 1, 2, 0, 3, 1]);
        for (i, list) in answers.iter().enumerate().rev() {
            assert_eq!(list, x.row(i)?);
        }
        assert!(
            x.map_unique_rows::<()>(budget - 1, |_| unreachable!())
                .is_err()
        );
        let empty = CsrMatrix::from_triplets(513, 1, [])?;
        let result = empty.map_unique_rows(516 * WORD, |m| Ok(m.row_lengths().collect()))?;
        assert_eq!(result.unique(), [0]);
        assert_eq!(result.iter().len(), 513);
        Ok(())
    }

    #[test]
    fn reuse_distinct_input_and_check_the_callback_before_exposing_answers() -> Result<()> {
        let x = DenseMatrix::from_flat(1, vec![3., 5., 1.])?;
        let original = x.map_unique_rows(6 * WORD, |m| {
            assert!(std::ptr::eq(m, &x));
            Ok(m.as_flat().to_vec())
        })?;
        assert_eq!(original.get(2), Some(&1.));
        assert_eq!(original.get(3), None);
        assert!(original.groups().is_none());
        assert!(original.iter().eq(x.as_flat()));
        assert!(x.map_unique_rows::<()>(0, |_| unreachable!()).is_err());
        assert!(x.map_unique_rows(128, |_| Ok(vec![1; 2])).is_err());
        let csr = x.to_sparse(128)?;
        let err = csr.map_unique_rows::<()>(6 * WORD, |m| {
            assert!(std::ptr::eq(m, &csr));
            anyhow::bail!("scoring failed")
        });
        assert_eq!(err.unwrap_err().to_string(), "scoring failed");
        let repeats = x.select_rows(&[1, 0, 1], 12)?;
        assert!(repeats.map_unique_rows(128, |_| Ok(vec![1; 3])).is_err());
        Ok(())
    }

    proptest! {
        #[test]
        fn both_formats_choose_first_representatives(
            cells in prop::collection::vec([(-1i8..=1),(-1i8..=1),(-1i8..=1)], 1..128)
        ) {
            let x = DenseMatrix::from_flat(3, cells.iter().flatten().copied().map(f32::from).collect()).unwrap();
            let g = x.row_groups(usize::MAX).unwrap();
            let sparse = x.to_sparse(8192).unwrap();
            prop_assert_eq!(sparse.row_groups(g.storage_bytes()).unwrap(), g.clone());
            let first: Vec<_> = cells.iter().enumerate().filter_map(|(i,r)| (!cells[..i].contains(r)).then_some(i)).collect();
            prop_assert_eq!(g.representatives(), first.as_slice());
            prop_assert_eq!(g.inverse().len(), cells.len());
            for (i, &id) in g.inverse().iter().enumerate() {
                prop_assert_eq!(first[id], cells.iter().position(|r| r == &cells[i]).unwrap());
            }
        }
    }
}
