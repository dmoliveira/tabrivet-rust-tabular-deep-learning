//! One-hour-ahead forecasts of a single ten-minute appliance reading.
use anyhow::{Result, ensure};
use std::{fmt::Write, fs, path::Path};

const HEADER: &str = "target_time,origin_time,now_wh,day_ago_wh,week_ago_wh,mean_hour_wh,mean_day_wh,lights_wh,kitchen_c,kitchen_rh,living_c,living_rh,hour,weekday,appliances_wh\n";
const HOUR: usize = 6;
const DAY: usize = 24 * HOUR;
const WEEK: usize = 7 * DAY;

pub fn energy(root: &Path) -> Result<()> {
    let file = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
        "ENERGY_ARCHIVE",
        "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    )?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut csv = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(zip.by_name("energydata_complete.csv")?);
    ensure!(
        csv.headers()?.iter().take(7).eq([
            "date",
            "Appliances",
            "lights",
            "T1",
            "RH_1",
            "T2",
            "RH_2"
        ]),
        "unexpected energy columns"
    );

    // Every timestamp must match the source's naive clock, including Feb 29.
    // The first reading is Monday, 2016-01-11 at 17:00.
    let mut rows = Vec::with_capacity(19_735);
    let mut wh = Vec::with_capacity(19_735);
    let mut month = 1;
    let mut day = 11;
    for (i, record) in csv.records().enumerate() {
        ensure!(i < 19_735, "extra energy reading");
        let row = record?;
        let slot = (17 * HOUR + i) % DAY;
        if slot == 0 {
            day += 1;
            if day > [31, 29, 31, 30, 31][month - 1] {
                month += 1;
                day = 1;
            }
        }
        let hour = slot / HOUR;
        let minute = (slot % HOUR) * 10;
        let expected = format!("2016-{month:02}-{day:02} {hour:02}:{minute:02}:00");
        ensure!(
            row[0] == expected,
            "expected {expected} at energy index {i}"
        );
        for value in row.iter().skip(2).take(5) {
            ensure!(value.parse::<f64>()?.is_finite(), "invalid sensor at {i}");
        }
        wh.push(row[1].parse::<u32>()?);
        rows.push(row);
    }
    ensure!(rows.len() == 19_735, "unexpected energy row count");

    // Skip five targets at each boundary: the next origin equals the last
    // previous target. History remains observable across split boundaries.
    let mut splits = std::array::from_fn(|_| HEADER.to_owned());
    for (out, range) in splits
        .iter_mut()
        .zip([WEEK..13_677, 13_682..16_706, 16_711..19_735])
    {
        for t in range {
            let origin = t - HOUR;
            let obs = &rows[origin];
            let mean = |n: usize| {
                wh[origin + 1 - n..=origin]
                    .iter()
                    .map(|&v| f64::from(v))
                    .sum::<f64>()
                    / n as f64
            };
            let slot = 17 * HOUR + t;
            let hour = slot / HOUR % 24;
            let weekday = slot / DAY % 7;
            writeln!(
                out,
                "{},{},{},{},{},{},{},{},{},{},{},{},{hour},{weekday},{}",
                &rows[t][0],
                &obs[0],
                wh[origin],
                wh[t - DAY],
                wh[t - WEEK],
                mean(HOUR),
                mean(DAY),
                &obs[2],
                &obs[3],
                &obs[4],
                &obs[5],
                &obs[6],
                wh[t]
            )?;
        }
    }
    fs::create_dir_all(root)?;
    super::save(root, "energy", ["train", "validation", "test"], splits)
}
