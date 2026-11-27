use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, UNIX_EPOCH};

const EMBEDDED_INDEX_HTML: &[u8] = include_bytes!("../web/index.html");
const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_REQUEST_LINE_BYTES: usize = 8192;
const MAX_HEADER_LINES: usize = 64;
const MAX_HEADER_BYTES: usize = 32 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(10);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// Metadata for a `.nbody` file discovered on the remote server.
struct NbodyEntry {
    rel_path: String,
    size: u64,
    mtime_secs: u64,
}

enum PathResolveError {
    Forbidden,
    NotFound,
}

enum ReadLineStatus {
    Ok(String),
    Eof,
    TooLarge,
}

struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Start a lightweight, zero-dependency HTTP/1.1 server for the WebGL2 visualizer
/// and remote `.nbody` trajectory browsing (ideal over SSH port forwarding).
///
/// Routes:
/// - `GET /` or `GET /web/index.html` -> serves `web/index.html` (or embedded fallback)
/// - `GET /api/files` -> JSON array of `.nbody` files under `root_dir`
/// - `GET /files/<rel_path>` -> streams a `.nbody` binary file safely inside `root_dir`
pub fn serve(addr: &str, root_dir: impl AsRef<Path>) -> io::Result<()> {
    let root = fs::canonicalize(root_dir)?;
    let listener = TcpListener::bind(addr)?;
    let local_addr = listener.local_addr()?;

    println!("N-Body WebGL2 Visualizer Server listening on http://{local_addr}");
    println!("Serving remote .nbody files from: {}", root.display());
    println!(
        "If connected via SSH, forward port {} (e.g. `ssh -L {}:127.0.0.1:{} <host>`)",
        local_addr.port(),
        local_addr.port(),
        local_addr.port()
    );
    println!("Press Ctrl+C to stop.");

    let active_conns = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        if active_conns
            .try_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                (c < MAX_CONCURRENT_CONNS).then_some(c + 1)
            })
            .is_err()
        {
            let _ = send_text(
                &mut stream,
                "503 Service Unavailable",
                "text/plain",
                "Server busy",
                false,
            );
            continue;
        }
        let guard = ConnGuard(active_conns.clone());
        let root_clone = root.clone();
        thread::spawn(move || {
            let _guard = guard;
            let _ = handle_connection(stream, &root_clone);
        });
    }
    Ok(())
}

fn read_limited_line(reader: &mut impl BufRead, max_bytes: usize) -> io::Result<ReadLineStatus> {
    let mut line = String::new();
    let mut limited = reader.take((max_bytes + 1) as u64);
    let n = limited.read_line(&mut line)?;
    if n == 0 {
        return Ok(ReadLineStatus::Eof);
    }
    if line.len() > max_bytes || (!line.ends_with('\n') && n == max_bytes + 1) {
        return Ok(ReadLineStatus::TooLarge);
    }
    Ok(ReadLineStatus::Ok(line))
}

fn handle_connection(mut stream: std::net::TcpStream, root: &Path) -> io::Result<()> {
    stream.set_read_timeout(Some(READ_TIMEOUT))?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;

    let mut reader = BufReader::new(stream.try_clone()?);
    let request_line = match read_limited_line(&mut reader, MAX_REQUEST_LINE_BYTES)? {
        ReadLineStatus::Ok(l) => l,
        ReadLineStatus::Eof => return Ok(()),
        ReadLineStatus::TooLarge => {
            return send_text(
                &mut stream,
                "414 URI Too Long",
                "text/plain",
                "Request line too large",
                false,
            );
        }
    };

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");
    let head_only = method == "HEAD";

    // Drain request headers with strict bounds.
    let mut total_header_bytes = 0usize;
    let mut header_count = 0usize;
    loop {
        match read_limited_line(&mut reader, MAX_REQUEST_LINE_BYTES)? {
            ReadLineStatus::Ok(h) => {
                if h == "\r\n" || h == "\n" {
                    break;
                }
                header_count += 1;
                total_header_bytes += h.len();
                if header_count > MAX_HEADER_LINES || total_header_bytes > MAX_HEADER_BYTES {
                    return send_text(
                        &mut stream,
                        "431 Request Header Fields Too Large",
                        "text/plain",
                        "Headers too large",
                        head_only,
                    );
                }
            }
            ReadLineStatus::Eof => break,
            ReadLineStatus::TooLarge => {
                return send_text(
                    &mut stream,
                    "431 Request Header Fields Too Large",
                    "text/plain",
                    "Header line too large",
                    head_only,
                );
            }
        }
    }

    if method != "GET" && method != "HEAD" {
        return send_text(
            &mut stream,
            "405 Method Not Allowed",
            "text/plain",
            "Method Not Allowed",
            head_only,
        );
    }

    let path_only = raw_target.split('?').next().unwrap_or("/");

    match path_only {
        "/" | "/index.html" | "/web" | "/web/" | "/web/index.html" => {
            let html_path = root.join("web/index.html");
            match fs::read(&html_path) {
                Ok(bytes) => send_bytes(
                    &mut stream,
                    "200 OK",
                    "text/html; charset=utf-8",
                    &bytes,
                    head_only,
                ),
                Err(_) => send_bytes(
                    &mut stream,
                    "200 OK",
                    "text/html; charset=utf-8",
                    EMBEDDED_INDEX_HTML,
                    head_only,
                ),
            }
        }
        "/api/files" => {
            let entries = list_nbody_files(root);
            let json = format_files_json(&entries);
            send_bytes(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                json.as_bytes(),
                head_only,
            )
        }
        p if p.starts_with("/files/") => {
            let encoded = &p["/files/".len()..];
            let Some(rel) = decode_percent(encoded) else {
                return send_text(
                    &mut stream,
                    "400 Bad Request",
                    "text/plain",
                    "Invalid URL encoding",
                    head_only,
                );
            };
            match resolve_nbody_path_checked(root, &rel) {
                Ok(full_path) => stream_file(&mut stream, &full_path, head_only),
                Err(PathResolveError::NotFound) => send_text(
                    &mut stream,
                    "404 Not Found",
                    "text/plain",
                    "File not found",
                    head_only,
                ),
                Err(PathResolveError::Forbidden) => send_text(
                    &mut stream,
                    "403 Forbidden",
                    "text/plain",
                    "Invalid or forbidden path",
                    head_only,
                ),
            }
        }
        _ => send_text(
            &mut stream,
            "404 Not Found",
            "text/plain",
            "Not Found",
            head_only,
        ),
    }
}

/// Recursively list `.nbody` files under `root` (skipping `.git`, `target`, `node_modules`
/// and symlinks), sorted newest-first.
fn list_nbody_files(root: &Path) -> Vec<NbodyEntry> {
    let mut out = Vec::new();
    collect_nbody(root, root, 0, &mut out);
    out.sort_by(|a, b| {
        b.mtime_secs
            .cmp(&a.mtime_secs)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });
    out
}

fn collect_nbody(root: &Path, dir: &Path, depth: usize, out: &mut Vec<NbodyEntry>) {
    if depth > 4 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if ft.is_dir() {
            if matches!(name, ".git" | "target" | "node_modules") || name.starts_with('.') {
                continue;
            }
            collect_nbody(root, &path, depth + 1, out);
        } else if ft.is_file() && path.extension().and_then(|s| s.to_str()) == Some("nbody") {
            let Ok(meta) = entry.metadata() else { continue };
            let Ok(rel) = path.strip_prefix(root) else { continue };
            let mtime_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            out.push(NbodyEntry {
                rel_path: rel.to_string_lossy().replace('\\', "/"),
                size: meta.len(),
                mtime_secs,
            });
        }
    }
}

fn resolve_nbody_path_checked(root: &Path, rel: &str) -> Result<PathBuf, PathResolveError> {
    if rel.is_empty() || rel.contains('\0') {
        return Err(PathResolveError::Forbidden);
    }
    let rel_path = Path::new(rel);
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) => {}
            _ => return Err(PathResolveError::Forbidden),
        }
    }
    if rel_path.extension().and_then(|s| s.to_str()) != Some("nbody") {
        return Err(PathResolveError::Forbidden);
    }
    let canon_root = fs::canonicalize(root).map_err(|_| PathResolveError::Forbidden)?;
    match fs::canonicalize(canon_root.join(rel_path)) {
        Ok(candidate) => {
            if candidate.starts_with(&canon_root) && candidate.is_file() {
                Ok(candidate)
            } else {
                Err(PathResolveError::Forbidden)
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Err(PathResolveError::NotFound),
        Err(_) => Err(PathResolveError::Forbidden),
    }
}

/// Resolve a user-supplied relative path to a canonical `.nbody` file strictly inside `root`.
pub fn resolve_safe_nbody_path(root: &Path, rel: &str) -> Option<PathBuf> {
    resolve_nbody_path_checked(root, rel).ok()
}

fn decode_percent(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_files_json(entries: &[NbodyEntry]) -> String {
    let mut json = String::from("{\"files\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"path\":{},\"size\":{},\"mtime\":{}}}",
            json_escape(&e.rel_path),
            e.size,
            e.mtime_secs
        ));
    }
    json.push_str("]}");
    json
}

fn send_text(
    stream: &mut std::net::TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
    head_only: bool,
) -> io::Result<()> {
    send_bytes(stream, status, content_type, body.as_bytes(), head_only)
}

fn send_bytes(
    stream: &mut std::net::TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    )?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn stream_file(stream: &mut std::net::TcpStream, path: &Path, head_only: bool) -> io::Result<()> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    write!(
        stream,
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/octet-stream\r\n\
         Content-Length: {len}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n"
    )?;
    if !head_only {
        io::copy(&mut file, stream)?;
    }
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_nbody_path_rejects_traversal_and_non_nbody() {
        let root = fs::canonicalize(".").unwrap();
        assert!(resolve_safe_nbody_path(&root, "../etc/passwd").is_none());
        assert!(resolve_safe_nbody_path(&root, "/etc/passwd").is_none());
        assert!(resolve_safe_nbody_path(&root, "Cargo.toml").is_none());
        assert!(resolve_safe_nbody_path(&root, "src/main.rs").is_none());
        assert!(resolve_safe_nbody_path(&root, "nonexistent.nbody").is_none());
    }

    #[test]
    fn checked_path_distinguishes_not_found_vs_forbidden_and_accepts_relative_root() {
        let dir = std::env::temp_dir().join(format!("nbody_srv_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let valid = dir.join("test.nbody");
        fs::write(&valid, b"NBOD").unwrap();

        // Relative root `.` works for safe_nbody_path_checked.
        assert!(matches!(
            resolve_nbody_path_checked(Path::new("."), "nonexistent_12345.nbody"),
            Err(PathResolveError::NotFound)
        ));
        assert!(matches!(
            resolve_nbody_path_checked(Path::new("."), "../etc/passwd"),
            Err(PathResolveError::Forbidden)
        ));
        assert!(resolve_safe_nbody_path(&dir, "test.nbody").is_some());

        #[cfg(unix)]
        {
            let link = dir.join("link.nbody");
            std::os::unix::fs::symlink(&valid, &link).unwrap();
            let listed = list_nbody_files(&dir);
            assert_eq!(listed.len(), 1);
            assert_eq!(listed[0].rel_path, "test.nbody");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn percent_decode_handles_spaces_and_paths() {
        assert_eq!(
            decode_percent("data/my%20run%201.nbody").as_deref(),
            Some("data/my run 1.nbody")
        );
        assert!(decode_percent("bad%2").is_none());
    }
}
