use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::types::Particles;

/// Compact binary trajectory writer (`NBOD` format) designed for large-scale
/// simulation export and direct streaming into an HTML/WebGL viewer.
///
/// Header (24 bytes, little-endian):
/// - Magic: `b"NBOD"` (4 bytes)
/// - Version: `u32` = `1` (4 bytes)
/// - Particle count `N`: `u64` (8 bytes)
/// - Frame count `F`: `u64` (8 bytes, patched or written on finalize; `0` until closed if streaming)
///
/// Each frame:
/// - `time`: `f64` (8 bytes)
/// - `N` records of `(x: f32, y: f32, z: f32, mass: f32)` (16 bytes each)
pub struct BinaryTrajectoryWriter {
    writer: BufWriter<File>,
    n_particles: usize,
    frames_written: u64,
}

impl BinaryTrajectoryWriter {
    pub fn create(path: impl AsRef<Path>, n_particles: usize, expected_frames: u64) -> io::Result<Self> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(b"NBOD")?;
        writer.write_all(&1u32.to_le_bytes())?;
        writer.write_all(&(n_particles as u64).to_le_bytes())?;
        writer.write_all(&expected_frames.to_le_bytes())?;
        Ok(Self {
            writer,
            n_particles,
            frames_written: 0,
        })
    }

    pub fn write_frame(&mut self, time: f64, particles: &Particles) -> io::Result<()> {
        assert_eq!(particles.len(), self.n_particles);
        self.writer.write_all(&time.to_le_bytes())?;
        for i in 0..self.n_particles {
            self.writer.write_all(&(particles.x[i] as f32).to_le_bytes())?;
            self.writer.write_all(&(particles.y[i] as f32).to_le_bytes())?;
            self.writer.write_all(&(particles.z[i] as f32).to_le_bytes())?;
            self.writer.write_all(&(particles.mass[i] as f32).to_le_bytes())?;
        }
        self.frames_written += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_written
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
