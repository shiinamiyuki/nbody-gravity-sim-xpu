use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::sim::SimDiagnostics;
use crate::types::Particles;

/// Binary magic header for N-body trajectory files.
pub const NBODY_MAGIC: &[u8; 4] = b"NBOD";
/// Uncompressed float32 binary trajectory format version.
pub const NBODY_VERSION: u32 = 2;
/// Quantized + GOP delta + BP64 compressed binary trajectory format version.
pub const NBODY_VERSION_COMPRESSED: u32 = 3;

const V3_FRAME_HEADER_BYTES: usize = 48;
const V3_QUANT_HEADER_BYTES: usize = 32;
const BP64_BLOCK: usize = 64;

/// Deterministic stratified subset indices for visualizing ultra-large runs with fewer particles.
///
/// Evenly strided across `[0, total_n)` so multi-component scenes (e.g. bulge + disk galaxies)
/// preserve their exact population ratios.
pub fn viz_sample_indices(total_n: usize, max_particles: Option<usize>) -> Option<Vec<usize>> {
    let cap = max_particles?;
    if cap == 0 || cap >= total_n {
        return None;
    }
    Some((0..cap).map(|j| (j * total_n) / cap).collect())
}

/// Detect the NBOD format version (`1`, `2`, or `3`) of an existing `.nbody` file.
pub fn detect_nbody_version(path: impl AsRef<Path>) -> io::Result<u32> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; 8];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != NBODY_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid trajectory magic header (expected 'NBOD')",
        ));
    }
    Ok(u32::from_le_bytes(hdr[4..8].try_into().unwrap()))
}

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
                format!("cannot append to NBOD v{version} trajectory with v{NBODY_VERSION} writer"),
            ));
        }
        let n_u64 = u64::from_le_bytes(header[8..16].try_into().unwrap());
        if n_u64 != expected_n_particles as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "trajectory particle count mismatch: file has {n_u64}, expected {expected_n_particles}"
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
        self.write_frame_subset(diag, particles, None)
    }

    pub fn write_frame_subset(
        &mut self,
        diag: &SimDiagnostics,
        particles: &Particles,
        indices: Option<&[usize]>,
    ) -> io::Result<()> {
        let count = indices.map_or(particles.len(), |idx| idx.len());
        if count != self.n_particles {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "particle count mismatch: expected {}, got {count}",
                    self.n_particles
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

        let mut push_particle = |i: usize| {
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
        };

        if let Some(idx) = indices {
            for &i in idx {
                push_particle(i);
            }
        } else {
            for i in 0..self.n_particles {
                push_particle(i);
            }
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

// ============================================================================
// NBOD v3: Quantized + GOP 2nd-Order Time-Scaled Delta + BP64 Bit-Packing
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct QuantTransform {
    cx: f32,
    cy: f32,
    cz: f32,
    pos_scale: f32,
    pos_umax: f32,
    vel_scale: f32,
    vel_umax: f32,
}

impl QuantTransform {
    fn fit(particles: &Particles, indices: Option<&[usize]>) -> Self {
        let count = indices.map_or(particles.len(), |idx| idx.len());
        if count == 0 {
            return Self {
                cx: 0.0,
                cy: 0.0,
                cz: 0.0,
                pos_scale: 1.0,
                pos_umax: 1.0,
                vel_scale: 1.0,
                vel_umax: 1.0,
            };
        }

        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sz = 0.0f64;
        if let Some(idx) = indices {
            for &i in idx {
                sx += particles.x[i];
                sy += particles.y[i];
                sz += particles.z[i];
            }
        } else {
            for i in 0..count {
                sx += particles.x[i];
                sy += particles.y[i];
                sz += particles.z[i];
            }
        }
        let inv_n = 1.0 / count as f64;
        let cx = (sx * inv_n) as f32;
        let cy = (sy * inv_n) as f32;
        let cz = (sz * inv_n) as f32;

        // Sample up to 4096 particles for robust median scale (immune to ejected runaway stars).
        let stride = (count / 4096).max(1);
        let mut radii = Vec::with_capacity(count / stride + 1);
        let mut speeds = Vec::with_capacity(count / stride + 1);
        let mut k = 0usize;
        while k < count {
            let i = indices.map_or(k, |idx| idx[k]);
            let dx = particles.x[i] - cx as f64;
            let dy = particles.y[i] - cy as f64;
            let dz = particles.z[i] - cz as f64;
            radii.push((dx * dx + dy * dy + dz * dz).sqrt());
            let vx = particles.vx[i];
            let vy = particles.vy[i];
            let vz = particles.vz[i];
            speeds.push((vx * vx + vy * vy + vz * vz).sqrt());
            k += stride;
        }
        radii.sort_by(|a, b| a.total_cmp(b));
        speeds.sort_by(|a, b| a.total_cmp(b));

        let pos_scale = (radii[radii.len() / 2] as f32).max(1e-4);
        let vel_scale = (speeds[speeds.len() / 2] as f32).max(1e-4);

        let mut max_coord = 0.0f64;
        let mut max_speed = 0.0f64;
        if let Some(idx) = indices {
            for &i in idx {
                let mc = (particles.x[i] - cx as f64)
                    .abs()
                    .max((particles.y[i] - cy as f64).abs())
                    .max((particles.z[i] - cz as f64).abs());
                if mc > max_coord {
                    max_coord = mc;
                }
                let sp = (particles.vx[i] * particles.vx[i]
                    + particles.vy[i] * particles.vy[i]
                    + particles.vz[i] * particles.vz[i])
                    .sqrt();
                if sp > max_speed {
                    max_speed = sp;
                }
            }
        } else {
            for i in 0..count {
                let mc = (particles.x[i] - cx as f64)
                    .abs()
                    .max((particles.y[i] - cy as f64).abs())
                    .max((particles.z[i] - cz as f64).abs());
                if mc > max_coord {
                    max_coord = mc;
                }
                let sp = (particles.vx[i] * particles.vx[i]
                    + particles.vy[i] * particles.vy[i]
                    + particles.vz[i] * particles.vz[i])
                    .sqrt();
                if sp > max_speed {
                    max_speed = sp;
                }
            }
        }

        // Leave 15-20% headroom so subsequent P-frames stay within GOP bounds.
        let pos_umax = ((max_coord * 1.15 / pos_scale as f64).asinh() as f32).max(1e-3);
        let vel_umax = ((max_speed * 1.20 / vel_scale as f64).asinh() as f32).max(1e-3);

        Self {
            cx,
            cy,
            cz,
            pos_scale,
            pos_umax,
            vel_scale,
            vel_umax,
        }
    }

    fn fits_within(&self, particles: &Particles, indices: Option<&[usize]>) -> bool {
        let pos_limit = self.pos_scale as f64 * (self.pos_umax as f64).sinh();
        let vel_limit = self.vel_scale as f64 * (self.vel_umax as f64).sinh();
        let cx = self.cx as f64;
        let cy = self.cy as f64;
        let cz = self.cz as f64;

        let check = |i: usize| -> bool {
            let mc = (particles.x[i] - cx)
                .abs()
                .max((particles.y[i] - cy).abs())
                .max((particles.z[i] - cz).abs());
            if mc > pos_limit {
                return false;
            }
            let sp2 = particles.vx[i] * particles.vx[i]
                + particles.vy[i] * particles.vy[i]
                + particles.vz[i] * particles.vz[i];
            sp2 <= vel_limit * vel_limit
        };

        if let Some(idx) = indices {
            idx.iter().all(|&i| check(i))
        } else {
            (0..particles.len()).all(check)
        }
    }

    #[inline]
    fn quantize_pos(val: f64, center: f32, scale: f32, umax: f32) -> u16 {
        let u = ((val - center as f64) / scale as f64).asinh();
        let norm = (u / umax as f64 * 0.5 + 0.5).clamp(0.0, 1.0);
        (norm * 65535.0).round() as u16
    }

    #[inline]
    fn quantize_speed(val: f64, scale: f32, umax: f32) -> u16 {
        let u = (val.max(0.0) / scale as f64).asinh();
        let norm = (u / umax as f64).clamp(0.0, 1.0);
        (norm * 65535.0).round() as u16
    }

    #[inline]
    fn dequantize_pos(q: u16, center: f32, scale: f32, umax: f32) -> f32 {
        let u = (q as f64 / 65535.0 * 2.0 - 1.0) * umax as f64;
        (center as f64 + scale as f64 * u.sinh()) as f32
    }

    #[inline]
    fn dequantize_speed(q: u16, scale: f32, umax: f32) -> f32 {
        let u = (q as f64 / 65535.0) * umax as f64;
        (scale as f64 * u.sinh()) as f32
    }

    fn write_to(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.cx.to_le_bytes());
        buf.extend_from_slice(&self.cy.to_le_bytes());
        buf.extend_from_slice(&self.cz.to_le_bytes());
        buf.extend_from_slice(&self.pos_scale.to_le_bytes());
        buf.extend_from_slice(&self.pos_umax.to_le_bytes());
        buf.extend_from_slice(&self.vel_scale.to_le_bytes());
        buf.extend_from_slice(&self.vel_umax.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
    }

    fn read_from(bytes: &[u8]) -> Self {
        Self {
            cx: f32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            cy: f32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            cz: f32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            pos_scale: f32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            pos_umax: f32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            vel_scale: f32::from_le_bytes(bytes[20..24].try_into().unwrap()),
            vel_umax: f32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        }
    }
}

#[inline]
fn zigzag_i16(d: i16) -> u16 {
    ((d << 1) ^ (d >> 15)) as u16
}

#[inline]
fn unzigzag_u16(z: u16) -> i16 {
    ((z >> 1) as i16) ^ -((z & 1) as i16)
}

#[inline]
fn predict_u16(q0: u16, q1: u16, ratio_q16: i32) -> u16 {
    if ratio_q16 == 0 {
        return q1;
    }
    let delta = q1 as i64 - q0 as i64;
    let pred = q1 as i64 + ((ratio_q16 as i64 * delta + 32768) >> 16);
    pred.clamp(0, 65535) as u16
}

fn bp64_encode(values: &[u16], out: &mut Vec<u8>) {
    for block in values.chunks(BP64_BLOCK) {
        let max_v = block.iter().copied().max().unwrap_or(0);
        let bits = if max_v == 0 {
            0u32
        } else {
            16 - max_v.leading_zeros()
        };
        out.push(bits as u8);
        if bits == 0 {
            continue;
        }
        if bits == 16 {
            for &v in block {
                out.extend_from_slice(&v.to_le_bytes());
            }
            continue;
        }
        let mut acc: u64 = 0;
        let mut acc_bits: u32 = 0;
        for &v in block {
            acc |= (v as u64) << acc_bits;
            acc_bits += bits;
            while acc_bits >= 8 {
                out.push(acc as u8);
                acc >>= 8;
                acc_bits -= 8;
            }
        }
        if acc_bits > 0 {
            out.push(acc as u8);
        }
    }
}

fn bp64_decode(bytes: &[u8], cursor: &mut usize, count: usize, out: &mut [u16]) -> io::Result<()> {
    let mut i = 0usize;
    while i < count {
        let len = (count - i).min(BP64_BLOCK);
        if *cursor >= bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated BP64 stream header",
            ));
        }
        let bits = bytes[*cursor] as u32;
        *cursor += 1;
        if bits > 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid BP64 bit width {bits}"),
            ));
        }
        if bits == 0 {
            out[i..i + len].fill(0);
        } else if bits == 16 {
            let need = len * 2;
            if *cursor + need > bytes.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated BP64 16-bit block",
                ));
            }
            for j in 0..len {
                let off = *cursor + j * 2;
                out[i + j] = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            }
            *cursor += need;
        } else {
            let need = (len * bits as usize).div_ceil(8);
            if *cursor + need > bytes.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated BP64 packed block",
                ));
            }
            let mask = (1u32 << bits) - 1;
            let mut acc: u32 = 0;
            let mut acc_bits: u32 = 0;
            let end_cursor = *cursor + need;
            for j in 0..len {
                while acc_bits < bits {
                    acc |= (bytes[*cursor] as u32) << acc_bits;
                    *cursor += 1;
                    acc_bits += 8;
                }
                out[i + j] = (acc & mask) as u16;
                acc >>= bits;
                acc_bits -= bits;
            }
            *cursor = end_cursor;
        }
        i += len;
    }
    Ok(())
}

/// Compressed binary trajectory writer (`NBOD` v3):
/// - `asinh`-scaled 16-bit quantization (preserves high core resolution even with runaway outliers)
/// - GOP structure (I-frame every `gop_size` frames, P-frames with time-scaled 2nd-order velocity extrapolation)
/// - BP64 per-channel adaptive bit-packing (zero external dependencies; natively decoded in `web/index.html`)
///
/// Typical compression ratio: **5x-12x** vs raw `NBOD` v2 `f32`, with seamless `open_append`.
pub struct CompressedTrajectoryWriter {
    writer: BufWriter<File>,
    n_particles: usize,
    gop_size: usize,
    frames_written: u64,
    last_frame_time: Option<f64>,
    gop_frame_idx: usize,
    active_quant: Option<QuantTransform>,
    t_prev2: f64,
    t_prev1: f64,
    q_prev2: [Vec<u16>; 4],
    q_prev1: [Vec<u16>; 4],
    q_curr: [Vec<u16>; 4],
    residual: Vec<u16>,
    payload_buf: Vec<u8>,
}

impl CompressedTrajectoryWriter {
    pub fn create(
        path: impl AsRef<Path>,
        n_particles: usize,
        gop_size: usize,
    ) -> io::Result<Self> {
        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer.write_all(NBODY_MAGIC)?;
        writer.write_all(&NBODY_VERSION_COMPRESSED.to_le_bytes())?;
        writer.write_all(&(n_particles as u64).to_le_bytes())?;
        writer.write_all(&0u64.to_le_bytes())?;
        Ok(Self::from_parts(writer, n_particles, gop_size, 0, None))
    }

    /// Open an existing `NBOD` v3 trajectory file for appending (resumed segment starts with a fresh I-frame).
    pub fn open_append(
        path: impl AsRef<Path>,
        expected_n_particles: usize,
        gop_size: usize,
    ) -> io::Result<Self> {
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
        if version != NBODY_VERSION_COMPRESSED {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "cannot append to NBOD v{version} trajectory with v{NBODY_VERSION_COMPRESSED} writer"
                ),
            ));
        }
        let n_u64 = u64::from_le_bytes(header[8..16].try_into().unwrap());
        if n_u64 != expected_n_particles as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "trajectory particle count mismatch: file has {n_u64}, expected {expected_n_particles}"
                ),
            ));
        }

        // Scan frame headers to locate exact end of complete frames.
        let mut offset = 24u64;
        let mut existing_frames = 0u64;
        let mut last_time = None;
        let mut fhdr = [0u8; V3_FRAME_HEADER_BYTES];
        while offset + V3_FRAME_HEADER_BYTES as u64 <= file_len {
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut fhdr)?;
            let payload_len = u64::from_le_bytes(fhdr[40..48].try_into().unwrap());
            let next_off = offset
                .checked_add(V3_FRAME_HEADER_BYTES as u64)
                .and_then(|v| v.checked_add(payload_len))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "frame offset overflow"))?;
            if next_off > file_len {
                break;
            }
            last_time = Some(f64::from_le_bytes(fhdr[0..8].try_into().unwrap()));
            existing_frames += 1;
            offset = next_off;
        }
        if file_len != offset {
            file.set_len(offset)?;
        }
        file.seek(SeekFrom::Start(offset))?;
        Ok(Self::from_parts(
            BufWriter::with_capacity(1 << 20, file),
            expected_n_particles,
            gop_size,
            existing_frames,
            last_time,
        ))
    }

    fn from_parts(
        writer: BufWriter<File>,
        n_particles: usize,
        gop_size: usize,
        frames_written: u64,
        last_frame_time: Option<f64>,
    ) -> Self {
        Self {
            writer,
            n_particles,
            gop_size: gop_size.max(1),
            frames_written,
            last_frame_time,
            gop_frame_idx: 0,
            active_quant: None,
            t_prev2: 0.0,
            t_prev1: 0.0,
            q_prev2: [
                vec![0; n_particles],
                vec![0; n_particles],
                vec![0; n_particles],
                vec![0; n_particles],
            ],
            q_prev1: [
                vec![0; n_particles],
                vec![0; n_particles],
                vec![0; n_particles],
                vec![0; n_particles],
            ],
            q_curr: [
                vec![0; n_particles],
                vec![0; n_particles],
                vec![0; n_particles],
                vec![0; n_particles],
            ],
            residual: vec![0; n_particles],
            payload_buf: Vec::with_capacity(V3_QUANT_HEADER_BYTES + n_particles * 8),
        }
    }

    pub fn write_frame(&mut self, diag: &SimDiagnostics, particles: &Particles) -> io::Result<()> {
        self.write_frame_subset(diag, particles, None)
    }

    pub fn write_frame_subset(
        &mut self,
        diag: &SimDiagnostics,
        particles: &Particles,
        indices: Option<&[usize]>,
    ) -> io::Result<()> {
        let count = indices.map_or(particles.len(), |idx| idx.len());
        if count != self.n_particles {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "particle count mismatch: expected {}, got {count}",
                    self.n_particles
                ),
            ));
        }

        let need_keyframe = match self.active_quant {
            None => true,
            Some(q) => {
                self.gop_frame_idx >= self.gop_size || !q.fits_within(particles, indices)
            }
        };

        let quant = if need_keyframe {
            let q = QuantTransform::fit(particles, indices);
            self.active_quant = Some(q);
            self.gop_frame_idx = 0;
            q
        } else {
            self.active_quant.unwrap()
        };

        // Quantize current frame into SoA u16 channels.
        for j in 0..self.n_particles {
            let i = indices.map_or(j, |idx| idx[j]);
            self.q_curr[0][j] =
                QuantTransform::quantize_pos(particles.x[i], quant.cx, quant.pos_scale, quant.pos_umax);
            self.q_curr[1][j] =
                QuantTransform::quantize_pos(particles.y[i], quant.cy, quant.pos_scale, quant.pos_umax);
            self.q_curr[2][j] =
                QuantTransform::quantize_pos(particles.z[i], quant.cz, quant.pos_scale, quant.pos_umax);
            let sp = (particles.vx[i] * particles.vx[i]
                + particles.vy[i] * particles.vy[i]
                + particles.vz[i] * particles.vz[i])
                .sqrt();
            self.q_curr[3][j] = QuantTransform::quantize_speed(sp, quant.vel_scale, quant.vel_umax);
        }

        self.payload_buf.clear();
        let (flags, ratio_q16) = if need_keyframe {
            quant.write_to(&mut self.payload_buf);
            for ch in 0..4 {
                bp64_encode(&self.q_curr[ch], &mut self.payload_buf);
            }
            (1u32, 0i32)
        } else {
            let ratio_q16 = if self.gop_frame_idx >= 2 {
                let dt_prev = self.t_prev1 - self.t_prev2;
                let dt_curr = diag.time - self.t_prev1;
                if dt_prev > 1e-15 && dt_curr >= 0.0 {
                    let r = (dt_curr / dt_prev) * 65536.0;
                    (r.round() as i64).clamp(0, 1 << 20) as i32
                } else {
                    0
                }
            } else {
                0
            };

            for ch in 0..4 {
                for j in 0..self.n_particles {
                    let pred = predict_u16(self.q_prev2[ch][j], self.q_prev1[ch][j], ratio_q16);
                    let diff = self.q_curr[ch][j].wrapping_sub(pred) as i16;
                    self.residual[j] = zigzag_i16(diff);
                }
                bp64_encode(&self.residual, &mut self.payload_buf);
            }
            (0u32, ratio_q16)
        };

        let mut fhdr = [0u8; V3_FRAME_HEADER_BYTES];
        fhdr[0..8].copy_from_slice(&diag.time.to_le_bytes());
        fhdr[8..16].copy_from_slice(&diag.kinetic_energy.to_le_bytes());
        fhdr[16..24].copy_from_slice(&diag.potential_energy.to_le_bytes());
        fhdr[24..32].copy_from_slice(&diag.total_energy.to_le_bytes());
        fhdr[32..36].copy_from_slice(&flags.to_le_bytes());
        fhdr[36..40].copy_from_slice(&ratio_q16.to_le_bytes());
        fhdr[40..48].copy_from_slice(&(self.payload_buf.len() as u64).to_le_bytes());

        self.writer.write_all(&fhdr)?;
        self.writer.write_all(&self.payload_buf)?;

        // Rotate history buffers cleanly without allocations.
        self.t_prev2 = self.t_prev1;
        self.t_prev1 = diag.time;
        std::mem::swap(&mut self.q_prev2, &mut self.q_prev1);
        std::mem::swap(&mut self.q_prev1, &mut self.q_curr);

        self.gop_frame_idx += 1;
        self.frames_written += 1;
        self.last_frame_time = Some(diag.time);
        Ok(())
    }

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

/// Decoded frame from an `NBOD` v3 compressed trajectory (for verification and Rust-side analysis).
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub time: f64,
    pub kinetic_energy: f64,
    pub potential_energy: f64,
    pub total_energy: f64,
    pub is_keyframe: bool,
    /// Interleaved `[x, y, z, speed]` floats matching WebGL2 VBO layout (`4 * N` elements).
    pub xyzw: Vec<f32>,
}

/// Decode all frames of an `NBOD` v3 compressed trajectory file.
pub fn read_compressed_trajectory(path: impl AsRef<Path>) -> io::Result<Vec<DecodedFrame>> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1 << 20, file);

    let mut hdr = [0u8; 24];
    reader.read_exact(&mut hdr)?;
    if &hdr[0..4] != NBODY_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid trajectory magic header",
        ));
    }
    let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    if version != NBODY_VERSION_COMPRESSED {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected NBOD v{NBODY_VERSION_COMPRESSED}, got v{version}"),
        ));
    }
    let n = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let n_frames = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;

    let mut frames = Vec::with_capacity(n_frames);
    let mut active_quant: Option<QuantTransform> = None;
    let mut q_prev2 = [vec![0u16; n], vec![0u16; n], vec![0u16; n], vec![0u16; n]];
    let mut q_prev1 = [vec![0u16; n], vec![0u16; n], vec![0u16; n], vec![0u16; n]];
    let mut q_curr = [vec![0u16; n], vec![0u16; n], vec![0u16; n], vec![0u16; n]];
    let mut residual = vec![0u16; n];
    let mut payload = Vec::new();
    let mut fhdr = [0u8; V3_FRAME_HEADER_BYTES];

    for _ in 0..n_frames {
        reader.read_exact(&mut fhdr)?;
        let time = f64::from_le_bytes(fhdr[0..8].try_into().unwrap());
        let kinetic_energy = f64::from_le_bytes(fhdr[8..16].try_into().unwrap());
        let potential_energy = f64::from_le_bytes(fhdr[16..24].try_into().unwrap());
        let total_energy = f64::from_le_bytes(fhdr[24..32].try_into().unwrap());
        let flags = u32::from_le_bytes(fhdr[32..36].try_into().unwrap());
        let ratio_q16 = i32::from_le_bytes(fhdr[36..40].try_into().unwrap());
        let payload_len = u64::from_le_bytes(fhdr[40..48].try_into().unwrap()) as usize;

        payload.resize(payload_len, 0);
        reader.read_exact(&mut payload)?;

        let is_keyframe = (flags & 1) != 0;
        let mut cursor = 0usize;
        let quant = if is_keyframe {
            if payload.len() < V3_QUANT_HEADER_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated NBOD v3 quantization header",
                ));
            }
            let q = QuantTransform::read_from(&payload[..V3_QUANT_HEADER_BYTES]);
            cursor = V3_QUANT_HEADER_BYTES;
            for ch in &mut q_curr {
                bp64_decode(&payload, &mut cursor, n, ch)?;
            }
            active_quant = Some(q);
            q
        } else {
            let q = active_quant.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "NBOD v3 P-frame encountered before first keyframe",
                )
            })?;
            for ch in 0..4 {
                bp64_decode(&payload, &mut cursor, n, &mut residual)?;
                for j in 0..n {
                    let pred = predict_u16(q_prev2[ch][j], q_prev1[ch][j], ratio_q16);
                    let diff = unzigzag_u16(residual[j]);
                    q_curr[ch][j] = pred.wrapping_add(diff as u16);
                }
            }
            q
        };

        let mut xyzw = Vec::with_capacity(n * 4);
        for j in 0..n {
            xyzw.push(QuantTransform::dequantize_pos(
                q_curr[0][j],
                quant.cx,
                quant.pos_scale,
                quant.pos_umax,
            ));
            xyzw.push(QuantTransform::dequantize_pos(
                q_curr[1][j],
                quant.cy,
                quant.pos_scale,
                quant.pos_umax,
            ));
            xyzw.push(QuantTransform::dequantize_pos(
                q_curr[2][j],
                quant.cz,
                quant.pos_scale,
                quant.pos_umax,
            ));
            xyzw.push(QuantTransform::dequantize_speed(
                q_curr[3][j],
                quant.vel_scale,
                quant.vel_umax,
            ));
        }

        std::mem::swap(&mut q_prev2, &mut q_prev1);
        std::mem::swap(&mut q_prev1, &mut q_curr);

        frames.push(DecodedFrame {
            time,
            kinetic_energy,
            potential_energy,
            total_energy,
            is_keyframe,
            xyzw,
        });
    }

    Ok(frames)
}

/// Unified trajectory writer supporting both uncompressed `NBOD` v2 and compressed `NBOD` v3.
pub enum TrajectoryWriter {
    V2(BinaryTrajectoryWriter),
    V3(Box<CompressedTrajectoryWriter>),
}

impl TrajectoryWriter {
    pub fn create(
        path: impl AsRef<Path>,
        n_particles: usize,
        expected_frames: u64,
        compressed: bool,
        gop_size: usize,
    ) -> io::Result<Self> {
        if compressed {
            Ok(Self::V3(Box::new(CompressedTrajectoryWriter::create(
                path,
                n_particles,
                gop_size,
            )?)))
        } else {
            Ok(Self::V2(BinaryTrajectoryWriter::create(
                path,
                n_particles,
                expected_frames,
            )?))
        }
    }

    /// Open an existing `NBOD` v2 or v3 trajectory for appending (auto-detects version from file header).
    pub fn open_append(
        path: impl AsRef<Path>,
        expected_n_particles: usize,
        gop_size: usize,
    ) -> io::Result<Self> {
        match detect_nbody_version(&path)? {
            NBODY_VERSION => Ok(Self::V2(BinaryTrajectoryWriter::open_append(
                path,
                expected_n_particles,
            )?)),
            NBODY_VERSION_COMPRESSED => Ok(Self::V3(Box::new(
                CompressedTrajectoryWriter::open_append(path, expected_n_particles, gop_size)?,
            ))),
            v => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("cannot append to unsupported NBOD v{v} trajectory"),
            )),
        }
    }

    pub fn write_frame_subset(
        &mut self,
        diag: &SimDiagnostics,
        particles: &Particles,
        indices: Option<&[usize]>,
    ) -> io::Result<()> {
        match self {
            Self::V2(w) => w.write_frame_subset(diag, particles, indices),
            Self::V3(w) => w.write_frame_subset(diag, particles, indices),
        }
    }

    pub fn frames_written(&self) -> u64 {
        match self {
            Self::V2(w) => w.frames_written(),
            Self::V3(w) => w.frames_written(),
        }
    }

    pub fn version(&self) -> u32 {
        match self {
            Self::V2(_) => NBODY_VERSION,
            Self::V3(_) => NBODY_VERSION_COMPRESSED,
        }
    }

    pub fn finish(self) -> io::Result<u64> {
        match self {
            Self::V2(w) => w.finish(),
            Self::V3(w) => w.finish(),
        }
    }
}

// ============================================================================
// Physics-Driven Adaptive Sampler (for Adaptive Checkpoints & Adaptive Frames)
// ============================================================================

/// Triggers snapshots adaptively based on physical dynamical activity rather than fixed step counts.
///
/// Fires when `steps_since_last >= min_steps` and any of:
/// - `steps_since_last >= max_steps` (hard upper bound guarantees bounded replay cost),
/// - RMS particle displacement since the last snapshot exceeds `disp_threshold * scale_radius`, or
/// - Relative kinetic energy change `|K - K_ref| / max(K_ref, 1e-30)` exceeds `disp_threshold`.
///
/// Using RMS displacement (sampled over up to 8192 evenly-spaced particles) keeps the trigger
/// O(1) per step and immune to single ejected runaway stars.
pub struct AdaptiveTrigger {
    min_steps: u64,
    max_steps: u64,
    threshold: f64,
    sample_indices: Vec<usize>,
    last_step: u64,
    ref_x: Vec<f64>,
    ref_y: Vec<f64>,
    ref_z: Vec<f64>,
    ref_scale: f64,
    ref_kinetic: f64,
}

impl AdaptiveTrigger {
    pub fn new(
        particles: &Particles,
        step: u64,
        kinetic_energy: f64,
        min_steps: u64,
        max_steps: u64,
        threshold: f64,
    ) -> Self {
        let n = particles.len();
        let sample_count = n.min(8192);
        let sample_indices: Vec<usize> = if sample_count == 0 {
            Vec::new()
        } else {
            (0..sample_count).map(|j| (j * n) / sample_count).collect()
        };
        let mut trigger = Self {
            min_steps: min_steps.max(1),
            max_steps: max_steps.max(min_steps.max(1)),
            threshold: threshold.max(1e-6),
            ref_x: Vec::with_capacity(sample_count),
            ref_y: Vec::with_capacity(sample_count),
            ref_z: Vec::with_capacity(sample_count),
            sample_indices,
            last_step: step,
            ref_scale: 1.0,
            ref_kinetic: kinetic_energy,
        };
        trigger.mark_saved(particles, step, kinetic_energy);
        trigger
    }

    pub fn mark_saved(&mut self, particles: &Particles, step: u64, kinetic_energy: f64) {
        self.last_step = step;
        self.ref_kinetic = kinetic_energy;
        self.ref_x.clear();
        self.ref_y.clear();
        self.ref_z.clear();

        if self.sample_indices.is_empty() {
            self.ref_scale = 1.0;
            return;
        }

        let mut mx = 0.0;
        let mut my = 0.0;
        let mut mz = 0.0;
        for &i in &self.sample_indices {
            let x = particles.x[i];
            let y = particles.y[i];
            let z = particles.z[i];
            self.ref_x.push(x);
            self.ref_y.push(y);
            self.ref_z.push(z);
            mx += x;
            my += y;
            mz += z;
        }
        let inv_m = 1.0 / self.sample_indices.len() as f64;
        mx *= inv_m;
        my *= inv_m;
        mz *= inv_m;

        let mut r2_sum = 0.0;
        for j in 0..self.sample_indices.len() {
            let dx = self.ref_x[j] - mx;
            let dy = self.ref_y[j] - my;
            let dz = self.ref_z[j] - mz;
            r2_sum += dx * dx + dy * dy + dz * dz;
        }
        self.ref_scale = (r2_sum * inv_m).sqrt().max(1e-6);
    }

    /// Returns `Some(reason)` when a new snapshot should be recorded at `step`.
    pub fn should_trigger(
        &self,
        particles: &Particles,
        step: u64,
        kinetic_energy: f64,
    ) -> Option<&'static str> {
        let elapsed = step.saturating_sub(self.last_step);
        if elapsed < self.min_steps {
            return None;
        }
        if elapsed >= self.max_steps {
            return Some("max_steps");
        }
        if self.sample_indices.is_empty() {
            return None;
        }

        let mut d2_sum = 0.0;
        for (j, &i) in self.sample_indices.iter().enumerate() {
            let dx = particles.x[i] - self.ref_x[j];
            let dy = particles.y[i] - self.ref_y[j];
            let dz = particles.z[i] - self.ref_z[j];
            d2_sum += dx * dx + dy * dy + dz * dz;
        }
        let rms_disp = (d2_sum / self.sample_indices.len() as f64).sqrt();
        if rms_disp >= self.threshold * self.ref_scale {
            return Some("adaptive_disp");
        }

        let rel_dk =
            (kinetic_energy - self.ref_kinetic).abs() / self.ref_kinetic.abs().max(1e-30);
        if rel_dk >= self.threshold {
            return Some("adaptive_energy");
        }

        None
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
