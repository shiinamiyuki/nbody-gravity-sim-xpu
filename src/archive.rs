use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::scene::{Checkpoint, load_checkpoint, save_checkpoint};
use crate::sim::SimDiagnostics;

/// Metadata row stored in `<archive_dir>/index.csv` for one full-precision checkpoint.
#[derive(Debug, Clone)]
pub struct ArchiveEntry {
    pub step: u64,
    pub time: f64,
    pub dt_hint: f64,
    pub kinetic: f64,
    pub potential: f64,
    pub total: f64,
    pub reason: String,
    pub file: String,
}

/// Directory-backed archive of sparse / adaptive full-precision `.ckpt` snapshots
/// indexed by a human- and Python-readable `index.csv`.
///
/// Designed for ultra-large-scale simulations: save only key dynamical states during
/// the run, then resume from the latest checkpoint or replay any `[t_start, t_end]`
/// time window on demand into a compact compressed `.nbody` visualization file.
#[derive(Debug, Clone)]
pub struct CheckpointArchive {
    dir: PathBuf,
    entries: Vec<ArchiveEntry>,
}

const INDEX_HEADER: &str = "step,time,dt_hint,kinetic,potential,total,reason,file";

impl CheckpointArchive {
    /// Open an existing archive directory or create a new one if it does not exist.
    pub fn open_or_create(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let index_path = dir.join("index.csv");
        let entries = if index_path.exists() {
            read_index_csv(&index_path)?
        } else {
            Vec::new()
        };
        Ok(Self { dir, entries })
    }

    /// Open an existing archive directory (errors if `index.csv` is missing).
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let index_path = dir.join("index.csv");
        if !index_path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("checkpoint archive index not found: {}", index_path.display()),
            ));
        }
        let entries = read_index_csv(&index_path)?;
        Ok(Self { dir, entries })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn entries(&self) -> &[ArchiveEntry] {
        &self.entries
    }

    pub fn latest(&self) -> Option<&ArchiveEntry> {
        self.entries.last()
    }

    /// Find the latest checkpoint whose simulation time is `<= target_time`
    /// (falls back to the earliest checkpoint if all are after `target_time`).
    pub fn find_at_or_before_time(&self, target_time: f64) -> Option<&ArchiveEntry> {
        if self.entries.is_empty() {
            return None;
        }
        let mut best = &self.entries[0];
        for e in &self.entries {
            if e.time <= target_time + 1e-12 {
                best = e;
            } else {
                break;
            }
        }
        Some(best)
    }

    /// Find the latest checkpoint whose `step <= target_step`.
    pub fn find_at_or_before_step(&self, target_step: u64) -> Option<&ArchiveEntry> {
        if self.entries.is_empty() {
            return None;
        }
        let mut best = &self.entries[0];
        for e in &self.entries {
            if e.step <= target_step {
                best = e;
            } else {
                break;
            }
        }
        Some(best)
    }

    pub fn entry_path(&self, entry: &ArchiveEntry) -> PathBuf {
        self.dir.join(&entry.file)
    }

    pub fn load_entry(&self, entry: &ArchiveEntry) -> io::Result<Checkpoint> {
        load_checkpoint(self.entry_path(entry))
    }

    /// Atomically save a checkpoint file inside the archive and append its row to `index.csv`.
    ///
    /// If the latest recorded entry already has the exact same `step`, the write is skipped
    /// to avoid duplicate entries on resume.
    pub fn record(
        &mut self,
        ckpt: &Checkpoint,
        diag: &SimDiagnostics,
        dt_hint: f64,
        reason: &str,
    ) -> io::Result<PathBuf> {
        if let Some(last) = self.entries.last()
            && last.step == ckpt.step_count
        {
            return Ok(self.entry_path(last));
        }

        let file_name = format!("ckpt_{:08}.ckpt", ckpt.step_count);
        let full_path = self.dir.join(&file_name);
        save_checkpoint(&full_path, ckpt)?;

        let clean_reason = reason.replace([',', '\n', '\r'], "_");
        let entry = ArchiveEntry {
            step: ckpt.step_count,
            time: ckpt.time,
            dt_hint,
            kinetic: diag.kinetic_energy,
            potential: diag.potential_energy,
            total: diag.total_energy,
            reason: clean_reason,
            file: file_name,
        };

        append_index_entry(&self.dir.join("index.csv"), &entry)?;
        self.entries.push(entry);
        Ok(full_path)
    }
}

fn read_index_csv(path: &Path) -> io::Result<Vec<ArchiveEntry>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut entries = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("step,") {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{} line {}: expected 8 columns, got {}",
                    path.display(),
                    idx + 1,
                    cols.len()
                ),
            ));
        }
        let parse_f64 = |s: &str, name: &str| {
            s.parse::<f64>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{} line {}: invalid {name} '{s}'", path.display(), idx + 1),
                )
            })
        };
        let step = cols[0].parse::<u64>().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} line {}: invalid step '{}'", path.display(), idx + 1, cols[0]),
            )
        })?;
        entries.push(ArchiveEntry {
            step,
            time: parse_f64(cols[1], "time")?,
            dt_hint: parse_f64(cols[2], "dt_hint")?,
            kinetic: parse_f64(cols[3], "kinetic")?,
            potential: parse_f64(cols[4], "potential")?,
            total: parse_f64(cols[5], "total")?,
            reason: cols[6].to_string(),
            file: cols[7].to_string(),
        });
    }

    entries.sort_by_key(|e| e.step);
    Ok(entries)
}

fn append_index_entry(index_path: &Path, entry: &ArchiveEntry) -> io::Result<()> {
    let need_header = !index_path.exists() || fs::metadata(index_path)?.len() == 0;
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(index_path)?;
    let mut w = BufWriter::new(file);
    if need_header {
        writeln!(w, "{INDEX_HEADER}")?;
    }
    writeln!(
        w,
        "{},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{},{}",
        entry.step,
        entry.time,
        entry.dt_hint,
        entry.kinetic,
        entry.potential,
        entry.total,
        entry.reason,
        entry.file
    )?;
    w.flush()
}
