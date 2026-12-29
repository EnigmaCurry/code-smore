//! Self-contained static localhost HTTP server hosting Code-Smore's embedded
//! WebAssembly web app (`web/site/` + `code_smore.wasm`).

use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/embedded_web.rs"));
}

/// Whether this binary was compiled with the embedded `code_smore.wasm` payload.
pub const HAS_WASM: bool = embedded::HAS_WASM;

/// Sorted static asset table: `(url_path, content_type, body_bytes)`.
pub const ASSETS: &[(&str, &str, &[u8])] = embedded::ASSETS;

/// Default port tried when `--port` is omitted (falls back to an ephemeral port if in use).
pub const DEFAULT_PORT: u16 = 8080;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const WORKER_THREADS: usize = 8;
const QUEUE_CAPACITY: usize = 64;
const READ_TIMEOUT: Duration = Duration::from_secs(5);
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);

/// Look up an embedded static asset by normalized URL path (e.g. `"/index.html"`).
pub fn lookup_asset(path: &str) -> Option<(&'static str, &'static [u8])> {
    ASSETS
        .binary_search_by_key(&path, |&(p, _, _)| p)
        .ok()
        .map(|idx| (ASSETS[idx].1, ASSETS[idx].2))
}

/// Format the browser-facing URL for a bound socket address.
///
/// Maps `127.0.0.1` to `localhost` so browsers treat the origin as a secure
/// context (enabling microphone capture, AudioWorklet, and Service Workers).
pub fn format_url(addr: SocketAddr) -> String {
    match addr.ip() {
        IpAddr::V4(v4) if v4 == Ipv4Addr::LOCALHOST => format!("http://localhost:{}/", addr.port()),
        IpAddr::V6(v6) if v6 == Ipv6Addr::LOCALHOST => format!("http://[::1]:{}/", addr.port()),
        IpAddr::V4(v4) => format!("http://{v4}:{}/", addr.port()),
        IpAddr::V6(v6) => format!("http://[{v6}]:{}/", addr.port()),
    }
}

/// Format the URL to pass to the local desktop browser.
///
/// Unspecified bind addresses (`0.0.0.0` / `::`) are unroutable in Windows
/// browsers (`cmd /c start`), so map them to `localhost` / `[::1]`.
pub fn format_browser_url(addr: SocketAddr) -> String {
    match addr.ip() {
        IpAddr::V4(v4) if v4.is_unspecified() => format!("http://localhost:{}/", addr.port()),
        IpAddr::V6(v6) if v6.is_unspecified() => format!("http://[::1]:{}/", addr.port()),
        _ => format_url(addr),
    }
}

/// Bind a TCP listener on `bind` and `port`.
///
/// When `port` is `None`, tries [`DEFAULT_PORT`] (`8080`) first and falls back
/// to port `0` (any free OS port) on `AddrInUse`. When `port` is `Some(p)`,
/// binds that exact port (`0` selects an OS-assigned port; an occupied non-zero
/// port returns an error).
pub fn bind_listener(bind: IpAddr, port: Option<u16>) -> io::Result<TcpListener> {
    bind_listener_with_default(bind, port, DEFAULT_PORT)
}

/// Like [`bind_listener`], with an injectable default port for deterministic testing.
pub fn bind_listener_with_default(
    bind: IpAddr,
    port: Option<u16>,
    default_port: u16,
) -> io::Result<TcpListener> {
    match port {
        Some(p) => TcpListener::bind(SocketAddr::new(bind, p)),
        None => match TcpListener::bind(SocketAddr::new(bind, default_port)) {
            Ok(listener) => Ok(listener),
            Err(e) if e.kind() == io::ErrorKind::AddrInUse => {
                TcpListener::bind(SocketAddr::new(bind, 0))
            }
            Err(e) => Err(e),
        },
    }
}

/// Start the self-contained web server, print its URL on stdout, optionally open
/// the default browser, and serve embedded assets until interrupted.
pub fn run(bind: IpAddr, port: Option<u16>, no_open: bool) -> anyhow::Result<()> {
    if !HAS_WASM {
        anyhow::bail!(
            "This code-smore binary was built without the embedded WebAssembly web app.\n\
             Install the wasm32-unknown-unknown target (`rustup target add wasm32-unknown-unknown`) \
             and rebuild (`just build` or `cargo build --release`)."
        );
    }

    let listener = bind_listener(bind, port).map_err(|e| match port {
        Some(p) => anyhow::anyhow!("Cannot serve on {bind}:{p}: {e}"),
        None => anyhow::anyhow!("Cannot bind web server on {bind}: {e}"),
    })?;

    let local_addr = listener.local_addr()?;
    let url = format_url(local_addr);
    let browser_url = format_browser_url(local_addr);

    {
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "{url}")?;
        stdout.flush()?;
    }

    if !local_addr.ip().is_loopback() {
        if local_addr.ip().is_unspecified() {
            eprintln!("Local browser URL: {browser_url}");
        }
        eprintln!(
            "Note: browsers restrict microphone access over plain HTTP outside localhost."
        );
    }

    if !no_open {
        open_browser(&browser_url);
    }

    serve_listener(listener);
    Ok(())
}

/// Accept incoming connections on `listener` and dispatch them across a bounded
/// worker thread pool so slow or idle sockets never block parallel asset fetches.
pub fn serve_listener(listener: TcpListener) {
    let (tx, rx) = mpsc::sync_channel::<TcpStream>(QUEUE_CAPACITY);
    let rx = Arc::new(Mutex::new(rx));

    for _ in 0..WORKER_THREADS {
        let rx = Arc::clone(&rx);
        thread::spawn(move || loop {
            let stream = match rx.lock() {
                Ok(guard) => match guard.recv() {
                    Ok(s) => s,
                    Err(_) => break,
                },
                Err(_) => break,
            };
            handle_connection(stream);
        });
    }

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                if tx.send(stream).is_err() {
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

/// Handle a single HTTP/1.x request on `stream` and close the connection.
pub fn handle_connection(mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));

    let req_bytes = match read_request_headers(&mut stream) {
        ReadResult::Complete(buf) => buf,
        ReadResult::EmptyOrClosed => return,
        ReadResult::TooLarge => {
            let _ = write_error(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                None,
                true,
            );
            return;
        }
    };

    let first_line_end = req_bytes
        .iter()
        .position(|&b| b == b'\n')
        .unwrap_or(req_bytes.len());
    let first_line = req_bytes[..first_line_end]
        .strip_suffix(b"\r")
        .unwrap_or(&req_bytes[..first_line_end]);

    let Ok(line) = std::str::from_utf8(first_line) else {
        let _ = write_error(&mut stream, 400, "Bad Request", None, true);
        return;
    };

    let mut parts = line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        let _ = write_error(&mut stream, 400, "Bad Request", None, true);
        return;
    };

    if !version.starts_with("HTTP/1.") {
        let _ = write_error(&mut stream, 400, "Bad Request", None, true);
        return;
    }

    let send_body = match method {
        "GET" => true,
        "HEAD" => false,
        _ => {
            let _ = write_error(
                &mut stream,
                405,
                "Method Not Allowed",
                Some("Allow: GET, HEAD\r\n"),
                true,
            );
            return;
        }
    };

    if let Some((content_type, body)) = resolve_asset_path(target).and_then(|p| lookup_asset(&p)) {
        let _ = write_ok(&mut stream, content_type, body, send_body);
        return;
    }

    let _ = write_error(&mut stream, 404, "Not Found", None, send_body);
}

enum ReadResult {
    Complete(Vec<u8>),
    EmptyOrClosed,
    TooLarge,
}

fn read_request_headers(stream: &mut TcpStream) -> ReadResult {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];

    loop {
        match stream.read(&mut chunk) {
            Ok(0) => {
                if buf.is_empty() {
                    return ReadResult::EmptyOrClosed;
                }
                return ReadResult::Complete(buf);
            }
            Ok(n) => {
                if buf.len() + n > MAX_HEADER_BYTES {
                    return ReadResult::TooLarge;
                }
                buf.extend_from_slice(&chunk[..n]);
                if has_header_terminator(&buf) {
                    return ReadResult::Complete(buf);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return ReadResult::EmptyOrClosed,
        }
    }
}

fn has_header_terminator(buf: &[u8]) -> bool {
    buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.windows(2).any(|w| w == b"\n\n")
}

/// Normalize an HTTP request target into an embedded asset path.
///
/// Strips fragments and query strings, percent-decodes safely, rejects invalid
/// UTF-8, NUL bytes, backslashes, or any `..` path segment, and maps `/` to
/// `/index.html`.
pub fn resolve_asset_path(target: &str) -> Option<String> {
    let without_fragment = target.split('#').next().unwrap_or("");
    let raw_path = without_fragment.split('?').next().unwrap_or("");
    if !raw_path.starts_with('/') {
        return None;
    }

    let decoded_bytes = percent_decode(raw_path)?;
    let decoded = String::from_utf8(decoded_bytes).ok()?;

    if decoded.contains('\0') || decoded.contains('\\') {
        return None;
    }

    for segment in decoded.split('/') {
        if segment == ".." {
            return None;
        }
    }

    if decoded == "/" {
        Some("/index.html".to_string())
    } else if decoded.ends_with('/') {
        Some(format!("{decoded}index.html"))
    } else {
        Some(decoded)
    }
}

fn percent_decode(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_val(bytes[i + 1])?;
            let lo = hex_val(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Some(out)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn write_ok(
    stream: &mut TcpStream,
    content_type: &str,
    body: &[u8],
    send_body: bool,
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-cache\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Connection: close\r\n\
         \r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if send_body {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn write_error(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    extra_headers: Option<&str>,
    send_body: bool,
) -> io::Result<()> {
    let body = format!("{reason}\n");
    let extra = extra_headers.unwrap_or("");
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         {extra}\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-cache\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Connection: close\r\n\
         \r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if send_body {
        stream.write_all(body.as_bytes())?;
    }
    stream.flush()
}

fn open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(url);
        c
    };

    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/c", "start", "", url]);
        c
    };

    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };

    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    if let Ok(mut child) = cmd.spawn() {
        thread::spawn(move || {
            let _ = child.wait();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_formatting() {
        assert_eq!(
            format_url(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080)),
            "http://localhost:8080/"
        );
        assert_eq!(
            format_url(SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 9000)),
            "http://[::1]:9000/"
        );
        assert_eq!(
            format_url(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080)),
            "http://0.0.0.0:8080/"
        );
        assert_eq!(
            format_url(SocketAddr::new(
                IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)),
                12345
            )),
            "http://192.168.1.10:12345/"
        );
    }

    #[test]
    fn browser_url_formatting() {
        assert_eq!(
            format_browser_url(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080)),
            "http://localhost:8080/"
        );
        assert_eq!(
            format_browser_url(SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 9000)),
            "http://[::1]:9000/"
        );
        assert_eq!(
            format_browser_url(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080)),
            "http://localhost:8080/"
        );
        assert_eq!(
            format_browser_url(SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 8080)),
            "http://[::1]:8080/"
        );
        assert_eq!(
            format_browser_url(SocketAddr::new(
                IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)),
                12345
            )),
            "http://192.168.1.10:12345/"
        );
    }

    #[test]
    fn asset_path_resolution() {
        assert_eq!(resolve_asset_path("/").as_deref(), Some("/index.html"));
        assert_eq!(
            resolve_asset_path("/app.js?v=123#top").as_deref(),
            Some("/app.js")
        );
        assert_eq!(
            resolve_asset_path("/app%2Ejs").as_deref(),
            Some("/app.js")
        );
        assert_eq!(resolve_asset_path("/../etc/passwd"), None);
        assert_eq!(resolve_asset_path("/%2e%2e/secret"), None);
        assert_eq!(resolve_asset_path("/app.js%00.png"), None);
        assert_eq!(resolve_asset_path("/%FF"), None);
        assert_eq!(resolve_asset_path("relative/path"), None);
    }
}
