use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::sim::SimDiagnostics;
use crate::types::Particles;

/// Binary magic header for N-body trajectory files.
pub const NBODY_MAGIC: &[u8; 4] = b"NBOD";
/// Current binary trajectory format version.
pub const NBODY_VERSION: u32 = 2;

/// Compact binary trajectory writer (`NBOD` v2) designed for ultra-large-scale
/// simulation export and zero-copy WebGL2 streaming in the HTML visualizer.
///
/// Header (24 bytes, little-endian):
/// - Magic: `b"NBOD"` (4 bytes)
/// - Version: `u32` = `2` (4 bytes)
/// - Particle count `N`: `u64` (8 bytes)
/// - Frame count `F`: `u64` (8 bytes, patched automatically on `finish()`)
///
/// Each frame (`32 + 16 * N` bytes):
/// - Frame diagnostics header (32 bytes):
///   `time: f64`, `kinetic_energy: f64`, `potential_energy: f64`, `total_energy: f64`
/// - `N` particle records (`16` bytes each, ready for WebGL2 `Float32Array` VBO):
///   `(x: f32, y: f32, z: f32, speed: f32)`
pub struct BinaryTrajectoryWriter {
    writer: BufWriter<File>,
    n_particles: usize,
    frames_written: u64,
    last_frame_time: Option<f64>,
    frame_buf: Vec<u8>,
}

impl BinaryTrajectoryWriter {
    pub fn create(
        path: impl AsRef<Path>,
        n_particles: usize,
        expected_frames: u64,
    ) -> io::Result<Self> {
        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer.write_all(NBODY_MAGIC)?;
        writer.write_all(&NBODY_VERSION.to_le_bytes())?;
        writer.write_all(&(n_particles as u64).to_le_bytes())?;
        writer.write_all(&expected_frames.to_le_bytes())?;
        Ok(Self {
            writer,
            n_particles,
            frames_written: 0,
            last_frame_time: None,
            frame_buf: Vec::with_capacity(32 + n_particles * 16),
        })
    }

    /// Open an existing `NBOD` v2 trajectory file for seamless frame appending.
    ///
    /// Validates magic, version, and particle count, trims any incomplete trailing
    /// frame bytes if a prior run ended mid-frame, and positions the writer right
    /// after the last complete frame.
    pub fn open_append(path: impl AsRef<Path>, expected_n_particles: usize) -> io::Result<Self> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 24 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trajectory file is smaller than 24-byte NBOD header",
            ));
        }

        let mut header = [0u8; 24];
        file.read_exact(&mut header)?;
        if &header[0..4] != NBODY_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid trajectory magic header (expected 'NBOD')",
            ));
        }
        let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
        if version != NBODY_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("cannot append to NBOD v{version} trajectory (expected v{NBODY_VERSION})"),
            ));
        }
        let n_u64 = u64::from_le_bytes(header[8..16].try_into().unwrap());
        if n_u64 != expected_n_particles as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "trajectory particle count mismatch: file has {n_u64}, checkpoint has {expected_n_particles}"
                ),
            ));
        }
        let header_frames = u64::from_le_bytes(header[16..24].try_into().unwrap());
        let frame_bytes = (expected_n_particles as u64)
            .checked_mul(16)
            .and_then(|v| v.checked_add(32))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "frame byte size overflow"))?;

        let complete_frames = (file_len - 24) / frame_bytes;
        let existing_frames = if header_frames == 0 || header_frames > complete_frames {
            complete_frames
        } else {
            header_frames
        };
        let valid_end = 24 + existing_frames * frame_bytes;
        if file_len != valid_end {
            file.set_len(valid_end)?;
        }

        let last_frame_time = if existing_frames > 0 {
            let last_off = 24 + (existing_frames - 1) * frame_bytes;
            file.seek(SeekFrom::Start(last_off))?;
            let mut t_bytes = [0u8; 8];
            file.read_exact(&mut t_bytes)?;
            Some(f64::from_le_bytes(t_bytes))
        } else {
            None
        };

        file.seek(SeekFrom::Start(valid_end))?;
        Ok(Self {
            writer: BufWriter::with_capacity(1 << 20, file),
            n_particles: expected_n_particles,
            frames_written: existing_frames,
            last_frame_time,
            frame_buf: Vec::with_capacity(32 + expected_n_particles * 16),
        })
    }

    pub fn write_frame(&mut self, diag: &SimDiagnostics, particles: &Particles) -> io::Result<()> {
        if particles.len() != self.n_particles {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "particle count mismatch: expected {}, got {}",
                    self.n_particles,
                    particles.len()
                ),
            ));
        }

        self.frame_buf.clear();
        self.frame_buf.extend_from_slice(&diag.time.to_le_bytes());
        self.frame_buf
            .extend_from_slice(&diag.kinetic_energy.to_le_bytes());
        self.frame_buf
            .extend_from_slice(&diag.potential_energy.to_le_bytes());
        self.frame_buf
            .extend_from_slice(&diag.total_energy.to_le_bytes());

        for i in 0..self.n_particles {
            let vx = particles.vx[i];
            let vy = particles.vy[i];
            let vz = particles.vz[i];
            let speed = (vx * vx + vy * vy + vz * vz).sqrt();
            self.frame_buf
                .extend_from_slice(&(particles.x[i] as f32).to_le_bytes());
            self.frame_buf
                .extend_from_slice(&(particles.y[i] as f32).to_le_bytes());
            self.frame_buf
                .extend_from_slice(&(particles.z[i] as f32).to_le_bytes());
            self.frame_buf
                .extend_from_slice(&(speed as f32).to_le_bytes());
        }

        self.writer.write_all(&self.frame_buf)?;
        self.frames_written += 1;
        self.last_frame_time = Some(diag.time);
        Ok(())
    }

    /// Flush buffered bytes and patch the exact frame count into the file header.
    pub fn finish(mut self) -> io::Result<u64> {
        self.writer.flush()?;
        let mut file = self.writer.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(16))?;
        file.write_all(&self.frames_written.to_le_bytes())?;
        file.flush()?;
        Ok(self.frames_written)
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    pub fn last_frame_time(&self) -> Option<f64> {
        self.last_frame_time
    }
}

/// Export a single particle snapshot as CSV (`x,y,z,vx,vy,vz,mass`).
pub fn write_csv_snapshot(path: impl AsRef<Path>, particles: &Particles) -> io::Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    writeln!(w, "x,y,z,vx,vy,vz,mass")?;
    for i in 0..particles.len() {
        writeln!(
            w,
            "{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e}",
            particles.x[i],
            particles.y[i],
            particles.z[i],
            particles.vx[i],
            particles.vy[i],
            particles.vz[i],
            particles.mass[i]
        )?;
    }
    w.flush()
}
