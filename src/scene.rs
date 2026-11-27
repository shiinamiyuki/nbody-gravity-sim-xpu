use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::types::{Body, Particles, Vec3};

/// Standard NumPy `.npy` file magic bytes (`\x93NUMPY`).
pub const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
/// Binary checkpoint file magic header (`NBCK`).
pub const CKPT_MAGIC: &[u8; 4] = b"NBCK";
/// Current checkpoint format version.
pub const CKPT_VERSION: u32 = 1;
/// Fixed 64-byte little-endian header size for `NBCK` v1 checkpoints.
pub const CKPT_HEADER_LEN: usize = 64;

const MAX_NPY_HEADER_LEN: usize = 1 << 20;
const IO_CHUNK_ROWS: usize = 65_536;

/// Full-precision simulation checkpoint for exact trajectory resumption.
///
/// Binary layout (`NBCK` v1, little-endian):
/// - Header (64 bytes):
///   - `[0..4]`   magic `b"NBCK"`
///   - `[4..8]`   version `u32` = `1`
///   - `[8..16]`  particle count `N: u64`
///   - `[16..24]` `step_count: u64`
///   - `[24..32]` `time: f64`
///   - `[32..40]` gravitational constant `g: f64`
///   - `[40..48]` softening length `softening: f64`
///   - `[48..64]` reserved zeros (16 bytes)
/// - Payload (`56 * N` bytes):
///   - `N` C-contiguous rows of `[x, y, z, vx, vy, vz, mass]` as `f64` little-endian
///     (readable in Python via `np.fromfile(path, dtype=np.float64, offset=64).reshape(-1, 7)`).
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub particles: Particles,
    pub time: f64,
    pub step_count: u64,
    pub g: f64,
    pub softening: f64,
}

/// Default companion checkpoint path for a trajectory file (e.g. `sim.nbody` -> `sim.nbody.ckpt`).
/// If `path` already ends with `.ckpt`, it is returned unchanged.
pub fn default_checkpoint_path(path: impl AsRef<Path>) -> PathBuf {
    let p = path.as_ref();
    if p.extension().and_then(|s| s.to_str()) == Some("ckpt") {
        return p.to_path_buf();
    }
    let mut os = p.as_os_str().to_os_string();
    os.push(".ckpt");
    PathBuf::from(os)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NpyDtype {
    F64Le,
    F64Be,
    F32Le,
    F32Be,
}

impl NpyDtype {
    const fn elem_size(self) -> usize {
        match self {
            Self::F64Le | Self::F64Be => 8,
            Self::F32Le | Self::F32Be => 4,
        }
    }

    #[inline]
    fn decode(self, bytes: &[u8]) -> f64 {
        match self {
            Self::F64Le => f64::from_le_bytes(bytes[..8].try_into().unwrap()),
            Self::F64Be => f64::from_be_bytes(bytes[..8].try_into().unwrap()),
            Self::F32Le => f32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
            Self::F32Be => f32::from_be_bytes(bytes[..4].try_into().unwrap()) as f64,
        }
    }
}

struct NpyHeader {
    dtype: NpyDtype,
    fortran_order: bool,
    n_particles: usize,
    data_offset: u64,
}

fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn validate_particle_row(row: [f64; 7], idx: usize) -> io::Result<Body> {
    for (col, &val) in row.iter().enumerate() {
        if !val.is_finite() {
            return Err(invalid_data(format!(
                "non-finite value at particle {idx}, column {col}"
            )));
        }
    }
    if row[6] < 0.0 {
        return Err(invalid_data(format!(
            "negative mass ({}) at particle {idx}",
            row[6]
        )));
    }
    Ok(Body::new(
        Vec3::new(row[0], row[1], row[2]),
        Vec3::new(row[3], row[4], row[5]),
        row[6],
    ))
}

/// Split top-level entries inside a Python dict literal (respecting quotes and parentheses).
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
        } else {
            match b {
                b'\'' | b'"' => quote = Some(b),
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    parts.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if start < s.len() {
        parts.push(&s[start..]);
    }
    parts
}

fn strip_quotes(s: &str) -> Option<&str> {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('\'') && s.ends_with('\'')) || (s.starts_with('"') && s.ends_with('"')))
    {
        Some(&s[1..s.len() - 1])
    } else {
        None
    }
}

fn parse_npy_header(reader: &mut impl Read) -> io::Result<NpyHeader> {
    let mut prefix = [0u8; 8];
    reader.read_exact(&mut prefix)?;
    if &prefix[0..6] != NPY_MAGIC {
        return Err(invalid_data("invalid .npy magic header (expected \\x93NUMPY)"));
    }
    let major = prefix[6];
    let (header_len, len_bytes) = match major {
        1 => {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b)?;
            (u16::from_le_bytes(b) as usize, 2u64)
        }
        2 | 3 => {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b)?;
            (u32::from_le_bytes(b) as usize, 4u64)
        }
        _ => {
            return Err(invalid_data(format!(
                "unsupported .npy format version {major}.{}",
                prefix[7]
            )));
        }
    };
    if header_len == 0 || header_len > MAX_NPY_HEADER_LEN {
        return Err(invalid_data(format!("invalid .npy header length: {header_len}")));
    }

    let mut header_bytes = vec![0u8; header_len];
    reader.read_exact(&mut header_bytes)?;
    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|_| invalid_data(".npy header is not valid UTF-8"))?
        .trim();

    let inner = header_str
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| invalid_data("malformed .npy header dictionary"))?;

    let mut descr: Option<NpyDtype> = None;
    let mut fortran_order: Option<bool> = None;
    let mut shape: Option<Vec<usize>> = None;

    for entry in split_top_level_commas(inner) {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let Some((raw_key, raw_val)) = entry.split_once(':') else {
            return Err(invalid_data(format!("malformed .npy header entry: '{entry}'")));
        };
        let key = strip_quotes(raw_key)
            .ok_or_else(|| invalid_data(format!("invalid .npy header key: '{raw_key}'")))?;
        let val = raw_val.trim();
        match key {
            "descr" => {
                let d = strip_quotes(val)
                    .ok_or_else(|| invalid_data(format!("invalid .npy descr: '{val}'")))?;
                descr = Some(match d {
                    "<f8" | "=f8" | "f8" => NpyDtype::F64Le,
                    ">f8" => NpyDtype::F64Be,
                    "<f4" | "=f4" | "f4" => NpyDtype::F32Le,
                    ">f4" => NpyDtype::F32Be,
                    other => {
                        return Err(invalid_data(format!(
                            "unsupported .npy dtype '{other}'; expected float64 ('<f8') or float32 ('<f4') — convert with arr.astype(np.float64)"
                        )));
                    }
                });
            }
            "fortran_order" => {
                fortran_order = Some(match val {
                    "False" => false,
                    "True" => true,
                    other => {
                        return Err(invalid_data(format!(
                            "invalid .npy fortran_order: '{other}'"
                        )));
                    }
                });
            }
            "shape" => {
                let tup = val
                    .strip_prefix('(')
                    .and_then(|s| s.strip_suffix(')'))
                    .ok_or_else(|| invalid_data(format!("invalid .npy shape tuple: '{val}'")))?;
                let mut dims = Vec::new();
                for dim in tup.split(',') {
                    let dim = dim.trim();
                    if dim.is_empty() {
                        continue;
                    }
                    let parsed = dim.parse::<usize>().map_err(|_| {
                        invalid_data(format!("invalid dimension '{dim}' in .npy shape"))
                    })?;
                    dims.push(parsed);
                }
                shape = Some(dims);
            }
            _ => {}
        }
    }

    let dtype = descr.ok_or_else(|| invalid_data("missing 'descr' in .npy header"))?;
    let fortran_order =
        fortran_order.ok_or_else(|| invalid_data("missing 'fortran_order' in .npy header"))?;
    let dims = shape.ok_or_else(|| invalid_data("missing 'shape' in .npy header"))?;

    if dims.len() != 2 || dims[1] != 7 {
        return Err(invalid_data(format!(
            "expected .npy shape (N, 7) with columns [x, y, z, vx, vy, vz, mass], got {dims:?}"
        )));
    }

    Ok(NpyHeader {
        dtype,
        fortran_order,
        n_particles: dims[0],
        data_offset: 8 + len_bytes + header_len as u64,
    })
}

/// Load particles from a NumPy `.npy` file with shape `(N, 7)` and columns `[x, y, z, vx, vy, vz, mass]`.
///
/// Supports `float64` and `float32` (little-endian and big-endian), in both C-order and Fortran-order.
/// Export directly from Python via `np.save("scene.npy", arr)` where `arr.shape == (N, 7)`.
pub fn load_particles_npy(path: impl AsRef<Path>) -> io::Result<Particles> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let hdr = parse_npy_header(&mut reader)?;

    let elem_size = hdr.dtype.elem_size();
    let expected_payload = (hdr.n_particles as u64)
        .checked_mul(7)
        .and_then(|v| v.checked_mul(elem_size as u64))
        .ok_or_else(|| invalid_data(".npy particle count overflow"))?;
    let expected_total = hdr
        .data_offset
        .checked_add(expected_payload)
        .ok_or_else(|| invalid_data(".npy size overflow"))?;
    if file_len < expected_total {
        return Err(invalid_data(format!(
            ".npy file truncated: expected at least {expected_total} bytes for {} particles, found {file_len}",
            hdr.n_particles
        )));
    }

    let n = hdr.n_particles;
    if n == 0 {
        return Ok(Particles::new());
    }

    if !hdr.fortran_order {
        let mut particles = Particles::with_capacity(n);
        let row_bytes = 7 * elem_size;
        let chunk_rows = IO_CHUNK_ROWS.min(n);
        let mut buf = vec![0u8; chunk_rows * row_bytes];
        let mut loaded = 0usize;
        while loaded < n {
            let take = (n - loaded).min(chunk_rows);
            let slice = &mut buf[..take * row_bytes];
            reader.read_exact(slice)?;
            for r in 0..take {
                let base = r * row_bytes;
                let mut row = [0.0f64; 7];
                for (c, slot) in row.iter_mut().enumerate() {
                    let off = base + c * elem_size;
                    *slot = hdr.dtype.decode(&slice[off..off + elem_size]);
                }
                particles.push(validate_particle_row(row, loaded + r)?);
            }
            loaded += take;
        }
        Ok(particles)
    } else {
        // Column-major (Fortran order): 7 contiguous arrays of length N.
        let mut read_col = |col_idx: usize, require_non_neg: bool| -> io::Result<Vec<f64>> {
            let mut col = Vec::with_capacity(n);
            let chunk_elems = (IO_CHUNK_ROWS * 4).min(n);
            let mut buf = vec![0u8; chunk_elems * elem_size];
            let mut loaded = 0usize;
            while loaded < n {
                let take = (n - loaded).min(chunk_elems);
                let slice = &mut buf[..take * elem_size];
                reader.read_exact(slice)?;
                for i in 0..take {
                    let off = i * elem_size;
                    let v = hdr.dtype.decode(&slice[off..off + elem_size]);
                    if !v.is_finite() {
                        return Err(invalid_data(format!(
                            "non-finite value at particle {}, column {col_idx}",
                            loaded + i
                        )));
                    }
                    if require_non_neg && v < 0.0 {
                        return Err(invalid_data(format!(
                            "negative mass ({v}) at particle {}",
                            loaded + i
                        )));
                    }
                    col.push(v);
                }
                loaded += take;
            }
            Ok(col)
        };

        let x = read_col(0, false)?;
        let y = read_col(1, false)?;
        let z = read_col(2, false)?;
        let vx = read_col(3, false)?;
        let vy = read_col(4, false)?;
        let vz = read_col(5, false)?;
        let mass = read_col(6, true)?;
        Ok(Particles {
            x,
            y,
            z,
            vx,
            vy,
            vz,
            mass,
        })
    }
}

/// Save particles as a standard NumPy `.npy` v1.0 file with shape `(N, 7)` and dtype `<f8`
/// (`[x, y, z, vx, vy, vz, mass]`). Readable in Python with `np.load(path)`.
pub fn save_particles_npy(path: impl AsRef<Path>, particles: &Particles) -> io::Result<()> {
    let n = particles.len();
    let mut header = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({n}, 7), }}");
    // Total header prefix is 6 (magic) + 2 (version) + 2 (u16 len) = 10 bytes.
    // Pad with spaces + trailing '\n' to 64-byte alignment per NumPy NEP-1.
    let unpadded = 10 + header.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');
    let header_len = u16::try_from(header.len())
        .map_err(|_| invalid_data(".npy header exceeds v1.0 length limit"))?;

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(NPY_MAGIC)?;
    w.write_all(&[1u8, 0u8])?;
    w.write_all(&header_len.to_le_bytes())?;
    w.write_all(header.as_bytes())?;

    let mut row_buf = [0u8; 56];
    for i in 0..n {
        row_buf[0..8].copy_from_slice(&particles.x[i].to_le_bytes());
        row_buf[8..16].copy_from_slice(&particles.y[i].to_le_bytes());
        row_buf[16..24].copy_from_slice(&particles.z[i].to_le_bytes());
        row_buf[24..32].copy_from_slice(&particles.vx[i].to_le_bytes());
        row_buf[32..40].copy_from_slice(&particles.vy[i].to_le_bytes());
        row_buf[40..48].copy_from_slice(&particles.vz[i].to_le_bytes());
        row_buf[48..56].copy_from_slice(&particles.mass[i].to_le_bytes());
        w.write_all(&row_buf)?;
    }
    w.flush()
}

/// Load particles from a CSV or whitespace-delimited text file (`x,y,z,vx,vy,vz,mass`).
///
/// Blank lines, `#`-prefixed comments, and an optional header line are ignored automatically.
pub fn load_particles_csv(path: impl AsRef<Path>) -> io::Result<Particles> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(1 << 20, file);
    let mut particles = Particles::new();
    let mut saw_first_row = false;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = if trimmed.contains(',') {
            trimmed.split(',').map(str::trim).collect()
        } else {
            trimmed.split_whitespace().collect()
        };

        if !saw_first_row {
            saw_first_row = true;
            // Skip header row such as `x,y,z,vx,vy,vz,mass`.
            if tokens.first().and_then(|t| t.parse::<f64>().ok()).is_none() {
                continue;
            }
        }

        if tokens.len() != 7 {
            return Err(invalid_data(format!(
                "CSV line {}: expected 7 columns (x,y,z,vx,vy,vz,mass), got {}",
                line_idx + 1,
                tokens.len()
            )));
        }

        let mut row = [0.0f64; 7];
        for (c, tok) in tokens.iter().enumerate() {
            row[c] = tok.parse::<f64>().map_err(|_| {
                invalid_data(format!(
                    "CSV line {}, column {}: invalid float '{tok}'",
                    line_idx + 1,
                    c + 1
                ))
            })?;
        }
        particles.push(validate_particle_row(row, particles.len())?);
    }

    Ok(particles)
}

/// Atomically save a full-precision `NBCK` v1 simulation checkpoint (write temp file + rename).
pub fn save_checkpoint(path: impl AsRef<Path>, ckpt: &Checkpoint) -> io::Result<()> {
    if !ckpt.time.is_finite() || !ckpt.g.is_finite() || !ckpt.softening.is_finite() || ckpt.softening < 0.0 {
        return Err(invalid_data(
            "checkpoint metadata contains non-finite value or negative softening",
        ));
    }

    let dest = path.as_ref();
    let tmp_path = {
        let mut os = dest.as_os_str().to_os_string();
        os.push(format!(".tmp.{}", std::process::id()));
        PathBuf::from(os)
    };

    let write_result = (|| -> io::Result<()> {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);

        let n = ckpt.particles.len();
        let mut header = [0u8; CKPT_HEADER_LEN];
        header[0..4].copy_from_slice(CKPT_MAGIC);
        header[4..8].copy_from_slice(&CKPT_VERSION.to_le_bytes());
        header[8..16].copy_from_slice(&(n as u64).to_le_bytes());
        header[16..24].copy_from_slice(&ckpt.step_count.to_le_bytes());
        header[24..32].copy_from_slice(&ckpt.time.to_le_bytes());
        header[32..40].copy_from_slice(&ckpt.g.to_le_bytes());
        header[40..48].copy_from_slice(&ckpt.softening.to_le_bytes());
        w.write_all(&header)?;

        let mut row_buf = [0u8; 56];
        for i in 0..n {
            row_buf[0..8].copy_from_slice(&ckpt.particles.x[i].to_le_bytes());
            row_buf[8..16].copy_from_slice(&ckpt.particles.y[i].to_le_bytes());
            row_buf[16..24].copy_from_slice(&ckpt.particles.z[i].to_le_bytes());
            row_buf[24..32].copy_from_slice(&ckpt.particles.vx[i].to_le_bytes());
            row_buf[32..40].copy_from_slice(&ckpt.particles.vy[i].to_le_bytes());
            row_buf[40..48].copy_from_slice(&ckpt.particles.vz[i].to_le_bytes());
            row_buf[48..56].copy_from_slice(&ckpt.particles.mass[i].to_le_bytes());
            w.write_all(&row_buf)?;
        }
        w.flush()?;
        Ok(())
    })();

    if let Err(e) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    fs::rename(&tmp_path, dest)
}

/// Load a full-precision `NBCK` v1 simulation checkpoint.
pub fn load_checkpoint(path: impl AsRef<Path>) -> io::Result<Checkpoint> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < CKPT_HEADER_LEN as u64 {
        return Err(invalid_data("checkpoint file is smaller than 64-byte header"));
    }

    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut header = [0u8; CKPT_HEADER_LEN];
    reader.read_exact(&mut header)?;

    if &header[0..4] != CKPT_MAGIC {
        return Err(invalid_data("invalid checkpoint magic header (expected 'NBCK')"));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != CKPT_VERSION {
        return Err(invalid_data(format!(
            "unsupported checkpoint version {version} (expected {CKPT_VERSION})"
        )));
    }

    let n_u64 = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let step_count = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let time = f64::from_le_bytes(header[24..32].try_into().unwrap());
    let g = f64::from_le_bytes(header[32..40].try_into().unwrap());
    let softening = f64::from_le_bytes(header[40..48].try_into().unwrap());

    if !time.is_finite() || !g.is_finite() || !softening.is_finite() || softening < 0.0 {
        return Err(invalid_data("checkpoint contains invalid physical parameters"));
    }

    let n = usize::try_from(n_u64).map_err(|_| invalid_data("checkpoint particle count overflow"))?;
    let expected_len = (CKPT_HEADER_LEN as u64)
        .checked_add(
            n_u64
                .checked_mul(56)
                .ok_or_else(|| invalid_data("checkpoint byte length overflow"))?,
        )
        .ok_or_else(|| invalid_data("checkpoint byte length overflow"))?;
    if file_len != expected_len {
        return Err(invalid_data(format!(
            "checkpoint size mismatch: expected {expected_len} bytes for {n} particles, found {file_len}"
        )));
    }

    let mut particles = Particles::with_capacity(n);
    if n > 0 {
        let chunk_rows = IO_CHUNK_ROWS.min(n);
        let mut buf = vec![0u8; chunk_rows * 56];
        let mut loaded = 0usize;
        while loaded < n {
            let take = (n - loaded).min(chunk_rows);
            let slice = &mut buf[..take * 56];
            reader.read_exact(slice)?;
            for r in 0..take {
                let base = r * 56;
                let mut row = [0.0f64; 7];
                for (c, slot) in row.iter_mut().enumerate() {
                    let off = base + c * 8;
                    *slot = f64::from_le_bytes(slice[off..off + 8].try_into().unwrap());
                }
                particles.push(validate_particle_row(row, loaded + r)?);
            }
            loaded += take;
        }
    }

    Ok(Checkpoint {
        particles,
        time,
        step_count,
        g,
        softening,
    })
}

/// Auto-detect format (`.npy`, `.ckpt`, or `.csv`/text) and load particles.
pub fn load_particles(path: impl AsRef<Path>) -> io::Result<Particles> {
    let p = path.as_ref();
    if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
        match ext.to_ascii_lowercase().as_str() {
            "npy" => return load_particles_npy(p),
            "ckpt" => return load_checkpoint(p).map(|c| c.particles),
            "csv" | "txt" | "dat" => return load_particles_csv(p),
            "nbody" => {
                return Err(invalid_data(
                    "cannot load .nbody trajectory directly as initial conditions \
                     (it only stores f32 positions and scalar speed); use `resume <solver> <file.nbody>` \
                     to continue from its companion .nbody.ckpt file, or pass a .npy / .csv / .ckpt file",
                ));
            }
            _ => {}
        }
    }

    // Fallback: sniff leading magic bytes.
    let mut f = File::open(p)?;
    let mut magic = [0u8; 6];
    let n = f.read(&mut magic)?;
    if n >= 6 && &magic == NPY_MAGIC {
        load_particles_npy(p)
    } else if n >= 4 && &magic[..4] == CKPT_MAGIC {
        load_checkpoint(p).map(|c| c.particles)
    } else if n >= 4 && &magic[..4] == b"NBOD" {
        Err(invalid_data(
            "cannot load NBOD trajectory directly as initial conditions; \
             use `resume <solver> <file.nbody>` to continue from its companion .ckpt file",
        ))
    } else {
        load_particles_csv(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("nbody_scene_test_{}_{}", std::process::id(), name))
    }

    #[test]
    fn npy_round_trip_f64_and_variants() {
        let particles = ic::plummer_sphere(64, 2.5, 0.8, 1.0, 123);
        let p_f64 = temp_path("plummer_f64.npy");
        save_particles_npy(&p_f64, &particles).unwrap();
        let loaded = load_particles(&p_f64).unwrap();
        let _ = fs::remove_file(&p_f64);

        assert_eq!(loaded.len(), particles.len());
        assert_eq!(loaded.x, particles.x);
        assert_eq!(loaded.y, particles.y);
        assert_eq!(loaded.z, particles.z);
        assert_eq!(loaded.vx, particles.vx);
        assert_eq!(loaded.vy, particles.vy);
        assert_eq!(loaded.vz, particles.vz);
        assert_eq!(loaded.mass, particles.mass);

        // Manually construct a v2.0 big-endian float32 Fortran-order .npy to test all parser branches.
        let p_f32_f = temp_path("f32_fortran.npy");
        {
            let mut f = File::create(&p_f32_f).unwrap();
            let header = "{'shape': (2, 7), 'fortran_order': True, 'descr': '>f4'}   \n";
            f.write_all(NPY_MAGIC).unwrap();
            f.write_all(&[2u8, 0u8]).unwrap();
            f.write_all(&(header.len() as u32).to_le_bytes()).unwrap();
            f.write_all(header.as_bytes()).unwrap();
            // 7 columns x 2 rows (Fortran order):
            // row 0: [1, 2, 3, 4, 5, 6, 7], row 1: [-1, -2, -3, 0.5, 0.25, -0.5, 0.0]
            let cols: [[f32; 2]; 7] = [
                [1.0, -1.0],
                [2.0, -2.0],
                [3.0, -3.0],
                [4.0, 0.5],
                [5.0, 0.25],
                [6.0, -0.5],
                [7.0, 0.0], // massless test particle allowed
            ];
            for col in cols {
                for v in col {
                    f.write_all(&v.to_be_bytes()).unwrap();
                }
            }
        }
        let loaded_f32 = load_particles_npy(&p_f32_f).unwrap();
        let _ = fs::remove_file(&p_f32_f);
        assert_eq!(loaded_f32.len(), 2);
        assert_eq!(loaded_f32.pos(0), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(loaded_f32.vel(0), Vec3::new(4.0, 5.0, 6.0));
        assert_eq!(loaded_f32.mass[0], 7.0);
        assert_eq!(loaded_f32.pos(1), Vec3::new(-1.0, -2.0, -3.0));
        assert_eq!(loaded_f32.vel(1), Vec3::new(0.5, 0.25, -0.5));
        assert_eq!(loaded_f32.mass[1], 0.0);
    }

    #[test]
    fn npy_rejects_bad_shape_and_dtype() {
        let p = temp_path("bad_shape.npy");
        {
            let mut f = File::create(&p).unwrap();
            let header = "{'descr': '<f8', 'fortran_order': False, 'shape': (10, 6), }\n";
            f.write_all(NPY_MAGIC).unwrap();
            f.write_all(&[1u8, 0u8]).unwrap();
            f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
            f.write_all(header.as_bytes()).unwrap();
        }
        let err = load_particles_npy(&p).unwrap_err();
        let _ = fs::remove_file(&p);
        assert!(err.to_string().contains("(N, 7)"));
    }

    #[test]
    fn csv_load_handles_header_comments_and_whitespace() {
        let p = temp_path("custom.csv");
        fs::write(
            &p,
            "# custom scene\n\
             x,y,z,vx,vy,vz,mass\n\
             1.0, 2.0, 3.0, -0.5, 0.25, 0.0, 1.5\n\
             \n\
             -1.0 -2.0 -3.0 0.5 -0.25 0.0 0.5\n",
        )
        .unwrap();
        let loaded = load_particles(&p).unwrap();
        let _ = fs::remove_file(&p);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.pos(0), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(loaded.mass[1], 0.5);
    }

    #[test]
    fn checkpoint_round_trip_and_default_path() {
        assert_eq!(
            default_checkpoint_path("dir/sim.nbody"),
            PathBuf::from("dir/sim.nbody.ckpt")
        );
        assert_eq!(
            default_checkpoint_path("dir/sim.ckpt"),
            PathBuf::from("dir/sim.ckpt")
        );

        let ckpt = Checkpoint {
            particles: ic::figure_eight_three_body(),
            time: 12.3456789,
            step_count: 420,
            g: 1.5,
            softening: 0.025,
        };
        let p = temp_path("state.ckpt");
        save_checkpoint(&p, &ckpt).unwrap();
        let loaded = load_checkpoint(&p).unwrap();
        let _ = fs::remove_file(&p);

        assert_eq!(loaded.time, ckpt.time);
        assert_eq!(loaded.step_count, ckpt.step_count);
        assert_eq!(loaded.g, ckpt.g);
        assert_eq!(loaded.softening, ckpt.softening);
        assert_eq!(loaded.particles.x, ckpt.particles.x);
        assert_eq!(loaded.particles.vx, ckpt.particles.vx);
        assert_eq!(loaded.particles.mass, ckpt.particles.mass);
    }
}
