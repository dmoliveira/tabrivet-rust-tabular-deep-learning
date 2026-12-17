//! Untimed full sort. Iterate the nonzero coordinates of each *product*
//! in column order. All input weights are nonnegative, so skipping exact
//! zeros cannot affect cancellation, signed zero or a tie.
use super::{
    CosineIndex, Hit, K, Result, Work, active, bits, checksum, ensure, filter,
    schema::{Pair, Row, Window},
};
use tabrivet::matrix::CsrMatrix;

fn packed(row: &[f32]) -> Vec<i32> {
    let max = row.iter().copied().fold(0., f32::max);
    row.iter()
        .map(|&x| (127. * f64::from(x) / f64::from(max)).round() as i32)
        .collect()
}

fn lengths(row: &[f32], codes: &[i32]) -> [f64; 2] {
    let exact = row
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>();
    let quantized = codes.iter().map(|v| v * v).sum::<i32>();
    [exact.sqrt(), f64::from(quantized).sqrt()]
}

struct Product {
    cells: Vec<(usize, f64, i32)>,
    norms: [f64; 2],
}

impl Product {
    fn new(row: &[f32]) -> Self {
        let codes = packed(row);
        let cells = row
            .iter()
            .enumerate()
            .filter(|&(_, &x)| x != 0.)
            .map(|(j, &x)| (j, f64::from(x), codes[j]))
            .collect();
        Self {
            cells,
            norms: lengths(row, &codes),
        }
    }
}

fn exhaustive(items: &[Product], query: &[f32]) -> [Vec<Hit>; 2] {
    let codes = packed(query);
    let norms = lengths(query, &codes);
    let mut scores = std::array::from_fn(|_| Vec::with_capacity(items.len()));
    for (id, item) in items.iter().enumerate() {
        let (mut exact, mut quantized) = (0., 0);
        for &(j, weight, code) in &item.cells {
            exact += weight * f64::from(query[j]);
            quantized += code * codes[j];
        }
        for (p, sum) in [exact, f64::from(quantized)].into_iter().enumerate() {
            let cosine = sum / (item.norms[p] * norms[p]);
            scores[p].push((id, cosine.clamp(-1., 1.)));
        }
    }
    for list in &mut scores {
        list.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable: keep original IDs on ties
    }
    scores
}

pub(super) fn check(work: Work<'_>, labels: CsrMatrix) -> Result<Window> {
    let Work {
        inputs,
        active,
        past,
        products,
        queries,
    } = work;
    let shoppers = past.shoppers();
    let window_sha256 = checksum::digest(past.history(), Some((shoppers, &labels)))?;
    let items: Vec<_> = products.rows().map(Product::new).collect();
    let indexes = [
        CosineIndex::new(products.rows())?,
        CosineIndex::quantized(products.rows())?,
    ];
    let mut rows = Vec::with_capacity(shoppers.len());
    let mut ids = Vec::with_capacity(active.len());
    let mut mask = vec![false; items.len()];
    for (i, &shopper) in shoppers.iter().enumerate() {
        let query = queries.row(i)?;
        let history = past.history().row(i)?;
        active::unseen(&active, history, &mut ids);
        for &id in &active {
            mask[id] = true;
        }
        for &(id, _) in history {
            mask[id as usize] = false;
        }
        let mut ranked: [[Vec<Pair>; 2]; 2] = Default::default();
        for (p, list) in exhaustive(&items, query).into_iter().enumerate() {
            let mut global = indexes[p].search(query, K)?;
            ensure!(
                bits(&global).eq(bits(&list[..K])),
                "global mismatch {shopper}/{p}"
            );
            let within = indexes[p].search_within(query, &ids, K)?;
            let best: Vec<_> = list.into_iter().filter(|&(j, _)| mask[j]).take(K).collect();
            ensure!(
                bits(&within).eq(bits(&best)),
                "eligible mismatch {shopper}/{p}"
            );
            ranked[p] = [bits(&global).collect(), bits(&within).collect()];
            filter(&mut global, &active, history);
            ensure!(
                bits(&global).eq(bits(&best).take(global.len())),
                "prefix mismatch"
            );
        }
        rows.push(Row {
            shopper,
            history: history.iter().map(|&(id, n)| (id, n as u32)).collect(),
            labels: labels.row(i)?.iter().map(|p| p.0).collect(),
            ranked,
        });
    }
    Ok(Window {
        inputs,
        active,
        rows,
        window_sha256,
    })
}
