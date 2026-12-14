//! Read the OS high-water mark, outside the prediction and update loops.

/// Peak resident RAM of the **whole process** since it started, including
/// previous work and libraries. Run separate processes to compare peaks.
/// Unavailable counters serialize as `null`, never as a zero measurement.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct ProcessMemory {
    /// Peak RSS (peak working set on Windows), in bytes.
    pub peak_rss_bytes: Option<u64>,
    /// The same measurement in MiB, rounded to two decimal places.
    pub peak_rss_mib: Option<f64>,
}

impl ProcessMemory {
    /// Read the process counter on Linux, macOS or Windows.
    pub fn capture() -> Self {
        let peak_rss_bytes = proc_memstat::snapshot().peak_rss.filter(|&bytes| bytes > 0);
        Self {
            peak_rss_bytes,
            peak_rss_mib: peak_rss_bytes
                .map(|n| (n as f64 * 100. / 1_048_576.).round_ties_even() / 100.),
        }
    }
}

impl std::fmt::Display for ProcessMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.peak_rss_mib {
            Some(mib) => write!(f, "{mib:.2} MiB peak RAM"),
            None => f.write_str("peak RAM unavailable"),
        }
    }
}
