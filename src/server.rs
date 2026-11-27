use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Component, Path, PathBuf};
use std::thread;
use std::time::UNIX_EPOCH;

/// Metadata for a `.nbody` file discovered on the remote server.
struct NbodyEntry {
    rel_path: String,
    size: u64,
    mtime_secs: u64,
}

/// Start a lightweight, zero-dependency HTTP/1.1 server for the WebGL2 visualizer
/// and remote `.nbody` trajectory browsing (ideal over SSH port forwarding).
///
/// Routes:
/// - `GET /` or `GET /web/index.html` -> serves `web/index.html`
/// - `GET /api/files` -> JSON array of `.nbody` files under `root_dir`
/// - `GET /files/<rel_path>` -> streams a `.nbody` binary file safely inside `root_dir`
pub fn serve(addr: &str, root_dir: impl AsRef<Path>) -> io::Result<()> {
    let root = fs::canonicalize(root_dir)?;
    let listener = TcpListener::bind(addr)?;
    let local_addr = listener.local_addr()?;

    println!("N-Body WebGL2 Visualizer Server listening on http://{local_addr}");
    println!("Serving remote .nbody files from: {}", root.display());
    println!("If connected via SSH, forward port {} (e.g. `ssh -L {}:127.0.0.1:{} <host>`)",
        local_addr.port(), local_addr.port(), local_addr.port());
    println!("Press Ctrl+C to stop.");

    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let root_clone = root.clone();
        thread::spawn(move || {
            let _ = handle_connection(stream, &root_clone);
        });
    }
    Ok(())
}

fn handle_connection(mut stream: std::net::TcpStream, root: &Path) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    // Drain request headers.
    let mut header = String::new();
    while reader.read_line(&mut header)? > 0 {
        if header == "\r\n" || header == "\n" {
            break;
        }
        header.clear();
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");
    if method != "GET" && method != "HEAD" {
        return send_text(&mut stream, "405 Method Not Allowed", "text/plain", "Method Not Allowed");
    }

    let path_only = raw_target.split('?').next().unwrap_or("/");
    let head_only = method == "HEAD";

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
                Err(_) => send_text(
                    &mut stream,
                    "404 Not Found",
                    "text/plain",
                    "web/index.html not found",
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
                return send_text(&mut stream, "400 Bad Request", "text/plain", "Invalid URL encoding");
            };
            let Some(full_path) = resolve_safe_nbody_path(root, &rel) else {
                return send_text(&mut stream, "403 Forbidden", "text/plain", "Invalid or forbidden path");
            };
            stream_file(&mut stream, &full_path, head_only)
        }
        _ => send_text(&mut stream, "404 Not Found", "text/plain", "Not Found"),
    }
}

/// Recursively list `.nbody` files under `root` (skipping `.git`, `target`, `node_modules`),
/// sorted newest-first.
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
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.is_dir() {
            if matches!(name, ".git" | "target" | "node_modules") || name.starts_with('.') {
                continue;
            }
            collect_nbody(root, &path, depth + 1, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("nbody") {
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

/// Resolve a user-supplied relative path to a canonical `.nbody` file strictly inside `root`.
pub fn resolve_safe_nbody_path(root: &Path, rel: &str) -> Option<PathBuf> {
    if rel.is_empty() || rel.contains('\0') {
        return None;
    }
    let rel_path = Path::new(rel);
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) => {}
            _ => return None,
        }
    }
    if rel_path.extension().and_then(|s| s.to_str()) != Some("nbody") {
        return None;
    }
    let candidate = fs::canonicalize(root.join(rel_path)).ok()?;
    if candidate.starts_with(root) && candidate.is_file() {
        Some(candidate)
    } else {
        None
    }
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
) -> io::Result<()> {
    send_bytes(stream, status, content_type, body.as_bytes(), false)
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
    fn percent_decode_handles_spaces_and_paths() {
        assert_eq!(
            decode_percent("data/my%20run%201.nbody").as_deref(),
            Some("data/my run 1.nbody")
        );
        assert!(decode_percent("bad%2").is_none());
    }
}
