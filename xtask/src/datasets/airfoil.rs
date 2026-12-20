//! Brooks, Pope & Marcolini (1989), UCI 291, doi:10.24432/C5VW2C, CC BY 4.0.
//! Preserve each frequency sweep and derive features from one row at a time.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Read, path::Path};

const HEADER: &str = "frequency_hz,angle_deg,chord_m,velocity_m_s,displacement_m,scaled_spl_db,ln_chord,ln_speed,ln_relative,ln_band,band_sq,ln_frequency\n";
const SPLITS: [&str; 3] = ["train", "validation", "test"];

pub fn airfoil(root: &Path) -> Result<()> {
    let file = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip",
        "AIRFOIL_ARCHIVE",
        "5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c",
    )?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut data = String::new();
    zip.by_name("airfoil_self_noise.dat")?
        .read_to_string(&mut data)?;
    ensure!(
        hex::encode(Sha256::digest(data.as_bytes()))
            == "74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3",
        "unexpected airfoil member"
    );

    let mut conditions = BTreeMap::new();
    let mut rows = Vec::with_capacity(1503);
    for line in data.lines() {
        let fields: [&str; 6] = line
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .try_into()
            .ok()
            .context("expected six airfoil columns")?;
        let mut x = [0_f64; 5];
        for (value, text) in x.iter_mut().zip(fields) {
            *value = text.parse()?;
            ensure!(value.is_finite(), "invalid airfoil input");
        }
        let [f, angle, chord, speed, delta] = x;
        ensure!(f > 0.0 && f.fract() == 0.0 && chord > 0.0 && speed > 0.0 && delta > 0.0);
        ensure!(
            fields[5].parse::<f64>().is_ok_and(f64::is_finite),
            "invalid target"
        );
        // Hash distinct physical settings, never the frequency, target or row index.
        let key =
            [chord, angle, speed, delta].map(|v| if v == 0.0 { [0; 8] } else { v.to_le_bytes() });
        conditions.insert(key, 0_usize);
        let band = (f * delta / speed).ln();
        let row = format!(
            "{},{},{},{},{band},{},{}",
            fields.join(","),
            chord.ln(),
            speed.ln(),
            (delta / chord).ln(),
            band * band,
            f.ln()
        );
        rows.push((key, row));
    }
    ensure!(
        rows.len() == 1503 && conditions.len() == 106,
        "unexpected airfoil size"
    );
    let mut keys: Vec<_> = conditions.keys().copied().collect();
    keys.sort_by_cached_key(|key| (Sha256::digest(key.as_flattened()), *key));
    let cuts = [3, 4].map(|k| (k * keys.len() + 2) / 5);
    for (rank, key) in keys.into_iter().enumerate() {
        conditions.insert(key, cuts.partition_point(|&cut| cut <= rank));
    }
    let mut splits = std::array::from_fn(|_| HEADER.to_owned());
    for (key, row) in rows {
        let out = &mut splits[conditions[&key]];
        out.push_str(&row);
        out.push('\n');
    }
    ensure!(splits.each_ref().map(|s| s.lines().count() - 1) == [887, 307, 309]);
    fs::create_dir_all(root)?;
    let dir = root.join("airfoil");
    if dir.try_exists()? {
        // ln() may differ in its last bits across platforms. Still require
        // identical source tokens and identical model inputs, down to f32 bits.
        for (name, split) in SPLITS.into_iter().zip(&splits) {
            let current = fs::read_to_string(dir.join(format!("{name}.csv")))?;
            ensure!(equivalent(&current, split), "modified airfoil: {name}.csv");
            println!(
                "airfoil {name}: {} rows verified",
                split.lines().count() - 1
            );
        }
        return Ok(());
    }
    super::save(root, "airfoil", SPLITS, splits)
}

fn equivalent(current: &str, reference: &str) -> bool {
    let Some((a, b)) = current
        .strip_prefix(HEADER)
        .zip(reference.strip_prefix(HEADER))
    else {
        return false;
    };
    a.lines().count() == b.lines().count()
        && a.lines().zip(b.lines()).all(|(x, y)| {
            let mut fields = x.split(',');
            y.split(',').enumerate().all(|(i, field)| {
                let Some(saved) = fields.next() else {
                    return false;
                };
                saved == field
                    || (i >= 6
                        && saved
                            .parse::<f64>()
                            .ok()
                            .zip(field.parse::<f64>().ok())
                            .is_some_and(|(a, b)| {
                                (a as f32).to_bits() == (b as f32).to_bits()
                                    && (a - b).abs() <= 8. * f64::EPSILON * b.abs().max(1.)
                            }))
            }) && fields.next().is_none()
        })
}
