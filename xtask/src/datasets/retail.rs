//! Project the UCI workbook once, retaining only dated purchases. Fix the
//! product catalog and names before looking at any prediction window.
use anyhow::{Context, Result, ensure};
use calamine::{DataRef, DataType, Reader, Xlsx};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Seek},
    path::Path,
};

const FIRST_CUTOFF: u16 = 121; // 1 April 2011, day zero = 1 December 2010
const PRODUCTS: usize = 128;

#[derive(Default)]
struct Product {
    description: Option<(u16, String)>,
    early_buyers: BTreeSet<u16>,
    purchases: Vec<(u16, u16)>,
}

fn collect(row: &[DataRef<'_>; 8], items: &mut BTreeMap<String, Product>) -> Result<()> {
    let Some(customer) = row[6].as_i64() else {
        return Ok(());
    };
    if row[0].as_i64().is_none() // cancellations start with C
        || row[3].as_i64().context("missing quantity")? <= 0
        || row[5].as_f64().context("missing price")? <= 0.
    {
        return Ok(());
    }
    let sku = row[1].as_string().context("missing stock code")?;
    // Omit service lines such as postage and manual account adjustments.
    if !sku.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        return Ok(());
    }
    let customer = u16::try_from(customer)?;
    let date = row[4].get_datetime().context("missing invoice date")?;
    let day = u16::try_from(date.as_f64() as i32 - 40513)?;
    if day >= 365 {
        return Ok(()); // December 2011 is incomplete
    }
    let item = items.entry(sku).or_default();
    if day < FIRST_CUTOFF {
        item.early_buyers.insert(customer);
        if let Some(description) = row[2].get_string().map(str::trim)
            && !description.is_empty()
            && item.description.as_ref().is_none_or(|(d, _)| day < *d)
        {
            item.description = Some((day, description.to_owned()));
        }
    }
    item.purchases.push((day, customer));
    Ok(())
}

pub fn retail(root: &Path, all_items: bool) -> Result<()> {
    let archive = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
        "RETAIL_ARCHIVE",
        "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b",
    )?;
    let mut zip = zip::ZipArchive::new(archive)?;
    let mut workbook = super::scratch(root)?;
    io::copy(&mut zip.by_name("Online Retail.xlsx")?, &mut workbook)?;
    workbook.rewind()?;
    let mut xlsx = Xlsx::new(workbook)?;
    let mut cells = xlsx.worksheet_cells_reader("Online Retail")?;
    let mut items = BTreeMap::new();
    let mut row = [const { DataRef::Empty }; 8];
    let mut current = 0;
    while let Some(cell) = cells.next_cell()? {
        let (r, c) = cell.get_position();
        if r != current {
            ensure!(r == current + 1, "unexpected gap in retail data");
            if current == 0 {
                ensure!(
                    row.iter().filter_map(DataType::get_string).eq([
                        "InvoiceNo",
                        "StockCode",
                        "Description",
                        "Quantity",
                        "InvoiceDate",
                        "UnitPrice",
                        "CustomerID",
                        "Country"
                    ]),
                    "unexpected retail header"
                );
            } else {
                collect(&row, &mut items)?;
            }
            row.fill(DataRef::Empty);
            current = r;
        }
        *row.get_mut(c as usize).context("extra retail column")? = cell.get_value().clone();
    }
    ensure!(
        current == 541_909,
        "unexpected transaction count: {current}"
    );
    collect(&row, &mut items)?;

    let mut items: Vec<_> = items
        .into_iter()
        .filter(|(_, p)| p.description.is_some())
        .collect();
    ensure!(items.len() >= PRODUCTS, "too few products");
    if !all_items {
        // Stable ties by stock code. Both variants assign IDs in stock code order.
        items.sort_by_key(|(_, p)| Reverse(p.early_buyers.len()));
        items.truncate(PRODUCTS);
        items.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let products = items.len();
    let mut catalog = csv::Writer::from_writer(Vec::new());
    catalog.write_record(["item", "description"])?;
    let mut sales = Vec::new();
    for (id, (_, product)) in items.into_iter().enumerate() {
        catalog.serialize((id, product.description.unwrap().1))?;
        sales.extend(
            product
                .purchases
                .into_iter()
                .map(|(day, buyer)| (day, buyer, id)),
        );
    }
    sales.sort_unstable();
    sales.dedup();
    let purchases = sales.len();
    let mut buyers = BTreeMap::new();
    let mut events = csv::Writer::from_writer(Vec::new());
    events.write_record(["day", "shopper", "item"])?;
    for (day, buyer, item) in sales {
        let next = buyers.len();
        let shopper = *buyers.entry(buyer).or_insert(next);
        events.serialize((day, shopper, item))?;
    }
    let (table, expected) = if all_items {
        ("retail-full", (2877, 302_614, 4277))
    } else {
        ("retail", (128, 79_150, 3977))
    };
    ensure!(
        (products, purchases, buyers.len()) == expected,
        "unexpected product, purchase or shopper count in {table}"
    );
    println!("{products} products, {purchases} shopper–product–day events");
    println!("{} shoppers with a positive purchase", buyers.len());
    fs::create_dir_all(root)?;
    super::save(
        root,
        table,
        ["catalog", "events"],
        [
            String::from_utf8(catalog.into_inner()?)?,
            String::from_utf8(events.into_inner()?)?,
        ],
    )
}
