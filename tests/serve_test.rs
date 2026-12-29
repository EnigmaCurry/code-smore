//! Integration tests for `code-smore serve` (embedded assets, HTTP semantics,
//! concurrency, port fallback, and real CLI subprocess execution).

#![cfg(all(
    not(target_family = "wasm"),
    not(target_os = "android"),
    feature = "serve"
))]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use code_smore::serve::{
    bind_listener_with_default, format_url, lookup_asset, serve_listener, HAS_WASM,
};

struct HttpResponse {
    status_line: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn send_http(addr: SocketAddr, raw_request: &str) -> HttpResponse {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))
        .expect("failed to connect to test HTTP server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream.write_all(raw_request.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();

    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response missing CRLFCRLF header terminator");
    let header_text = std::str::from_utf8(&raw[..header_end]).expect("headers not UTF-8");
    let body = raw[header_end + 4..].to_vec();

    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().expect("missing status line").to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    HttpResponse {
        status_line,
        headers,
        body,
    }
}

fn spawn_test_server() -> SocketAddr {
    let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || serve_listener(listener));
    addr
}

fn parse_sw_files() -> Vec<String> {
    let sw_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("web/site/sw.js");
    let sw = std::fs::read_to_string(&sw_path).expect("failed to read web/site/sw.js");
    let start = sw.find("const FILES = [").expect("FILES array not found in sw.js");
    let rest = &sw[start..];
    let open = rest.find('[').unwrap();
    let close = rest[open..].find(']').unwrap();
    let list_body = &rest[open + 1..open + close];

    let mut files = Vec::new();
    for part in list_body.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let unquoted = trimmed
            .strip_prefix('\'')
            .and_then(|s| s.strip_suffix('\''))
            .unwrap_or_else(|| panic!("unexpected FILES entry in sw.js: {trimmed}"));
        files.push(unquoted.to_string());
    }
    assert!(!files.is_empty(), "sw.js FILES list should not be empty");
    files
}

fn expected_content_type(sw_entry: &str) -> &'static str {
    if sw_entry == "./" || sw_entry.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if sw_entry.ends_with(".js") || sw_entry.ends_with(".mjs") {
        "text/javascript; charset=utf-8"
    } else if sw_entry.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if sw_entry.ends_with(".svg") {
        "image/svg+xml"
    } else if sw_entry.ends_with(".wasm") {
        "application/wasm"
    } else if sw_entry.ends_with(".webmanifest") {
        "application/manifest+json; charset=utf-8"
    } else {
        panic!("unexpected extension in sw.js FILES: {sw_entry}")
    }
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn host_expects_wasm() -> bool {
    if std::env::var("CODE_SMORE_REQUIRE_WASM")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false)
    {
        return true;
    }

    let prebuilt_wasm = Path::new(env!("CARGO_MANIFEST_DIR")).join("web/site/code_smore.wasm");
    if prebuilt_wasm.is_file()
        && std::fs::metadata(&prebuilt_wasm).is_ok_and(|m| m.len() > 0)
    {
        return true;
    }

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let Ok(output) = Command::new(rustc).args(["--print", "sysroot"]).output() else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let Ok(sysroot) = String::from_utf8(output.stdout) else {
        return false;
    };
    Path::new(sysroot.trim())
        .join("lib")
        .join("rustlib")
        .join("wasm32-unknown-unknown")
        .is_dir()
}

#[test]
fn embedded_assets_complete_and_version_stamped() {
    let expects_wasm = host_expects_wasm();
    assert_eq!(
        HAS_WASM, expects_wasm,
        "HAS_WASM ({HAS_WASM}) must match host wasm availability ({expects_wasm})"
    );

    let pkg_version = env!("CARGO_PKG_VERSION");
    let expected_sw_ver = format!("const VERSION = 'v{pkg_version}'");
    let expected_html_ver = format!("data-version=\"v{pkg_version}\"");

    let (html_mime, html_bytes) = lookup_asset("/index.html").expect("missing /index.html");
    assert_eq!(html_mime, "text/html; charset=utf-8");
    let html = std::str::from_utf8(html_bytes).expect("index.html not UTF-8");
    assert!(
        html.contains(&expected_html_ver),
        "index.html missing stamped version {expected_html_ver}"
    );
    assert!(
        !html.contains("data-version=\"dev\""),
        "index.html still contains unstamped dev version"
    );

    let (sw_mime, sw_bytes) = lookup_asset("/sw.js").expect("missing /sw.js");
    assert_eq!(sw_mime, "text/javascript; charset=utf-8");
    let sw = std::str::from_utf8(sw_bytes).expect("sw.js not UTF-8");
    assert!(
        sw.contains(&expected_sw_ver),
        "sw.js missing stamped version {expected_sw_ver}"
    );
    assert!(
        !sw.contains("const VERSION = 'dev'"),
        "sw.js still contains unstamped dev version"
    );

    if HAS_WASM {
        let (wasm_mime, wasm_bytes) =
            lookup_asset("/code_smore.wasm").expect("missing /code_smore.wasm");
        assert_eq!(wasm_mime, "application/wasm");
        assert!(
            wasm_bytes.len() > 500_000,
            "expected code_smore.wasm > 500_000 bytes, got {}",
            wasm_bytes.len()
        );
        assert_eq!(
            &wasm_bytes[..4],
            b"\0asm",
            "code_smore.wasm missing WebAssembly magic header"
        );
    } else {
        assert!(
            lookup_asset("/code_smore.wasm").is_none(),
            "expected /code_smore.wasm to be absent when HAS_WASM is false"
        );
    }

    // Every entry listed in web/site/sw.js FILES (except .wasm when HAS_WASM is false)
    // must be served with 200 OK and its expected Content-Type over real HTTP.
    let addr = spawn_test_server();
    for entry in parse_sw_files() {
        let req_path = if entry == "./" {
            "/".to_string()
        } else {
            format!("/{entry}")
        };
        let resp = send_http(
            addr,
            &format!("GET {req_path} HTTP/1.1\r\nHost: localhost\r\n\r\n"),
        );
        if !HAS_WASM && entry.ends_with(".wasm") {
            assert_eq!(
                resp.status_line, "HTTP/1.1 404 Not Found",
                "expected 404 for {entry} ({req_path}) when HAS_WASM is false"
            );
            continue;
        }
        assert_eq!(
            resp.status_line, "HTTP/1.1 200 OK",
            "sw.js asset {entry} ({req_path}) did not return 200 OK"
        );
        assert_eq!(
            resp.headers.get("content-type").map(String::as_str),
            Some(expected_content_type(&entry)),
            "unexpected Content-Type for {entry}"
        );
        assert_eq!(
            resp.headers.get("cache-control").map(String::as_str),
            Some("no-cache")
        );
        assert_eq!(
            resp.headers.get("x-content-type-options").map(String::as_str),
            Some("nosniff")
        );
        assert_eq!(
            resp.headers
                .get("content-length")
                .and_then(|v| v.parse::<usize>().ok()),
            Some(resp.body.len()),
            "Content-Length mismatch for {entry}"
        );
        assert!(!resp.body.is_empty(), "empty body for {entry}");
        if entry.ends_with(".wasm") {
            assert!(
                resp.body.len() > 500_000,
                "expected HTTP {entry} > 500_000 bytes, got {}",
                resp.body.len()
            );
            assert_eq!(
                &resp.body[..4],
                b"\0asm",
                "HTTP {entry} missing WebAssembly magic header"
            );
        }
    }
}

#[test]
fn http_methods_query_stripping_traversal_and_concurrency() {
    let addr = spawn_test_server();

    // GET vs HEAD on /app.js
    let get_resp = send_http(addr, "GET /app.js HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(get_resp.status_line, "HTTP/1.1 200 OK");
    assert_eq!(
        get_resp.headers.get("content-type").map(String::as_str),
        Some("text/javascript; charset=utf-8")
    );
    assert!(!get_resp.body.is_empty());

    let head_resp = send_http(addr, "HEAD /app.js HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(head_resp.status_line, "HTTP/1.1 200 OK");
    assert_eq!(
        head_resp.headers.get("content-type"),
        get_resp.headers.get("content-type")
    );
    assert_eq!(
        head_resp.headers.get("content-length"),
        get_resp.headers.get("content-length")
    );
    assert!(head_resp.body.is_empty(), "HEAD response must have empty body");

    // Query string stripping
    let qs_resp = send_http(addr, "GET /app.js?v=123 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(qs_resp.status_line, "HTTP/1.1 200 OK");
    assert_eq!(qs_resp.body, get_resp.body);

    // Path traversal & unknown paths -> 404
    for bad_path in [
        "/does-not-exist",
        "/../Cargo.toml",
        "/%2e%2e/Cargo.toml",
        "/%2E%2E%2FCargo.toml",
        "/app.js%00.png",
    ] {
        let resp = send_http(
            addr,
            &format!("GET {bad_path} HTTP/1.1\r\nHost: localhost\r\n\r\n"),
        );
        assert_eq!(
            resp.status_line, "HTTP/1.1 404 Not Found",
            "expected 404 for {bad_path}, got {}",
            resp.status_line
        );
    }

    // Disallowed method -> 405 Method Not Allowed with Allow: GET, HEAD
    let post_resp = send_http(
        addr,
        "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
    );
    assert_eq!(post_resp.status_line, "HTTP/1.1 405 Method Not Allowed");
    assert_eq!(
        post_resp.headers.get("allow").map(String::as_str),
        Some("GET, HEAD")
    );

    // Slow/idle client sockets must NOT block concurrent requests on other sockets.
    let mut slow_client_1 = TcpStream::connect(addr).unwrap();
    slow_client_1.write_all(b"GET / HTTP/1.1\r\n").unwrap();
    let mut slow_client_2 = TcpStream::connect(addr).unwrap();
    slow_client_2.write_all(b"GET /app.js").unwrap();

    let start = Instant::now();
    let fast_resp = send_http(addr, "GET /index.html HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let elapsed = start.elapsed();
    assert_eq!(fast_resp.status_line, "HTTP/1.1 200 OK");
    assert!(
        elapsed < Duration::from_secs(2),
        "concurrent request took {elapsed:?} while slow clients were open"
    );
    drop(slow_client_1);
    drop(slow_client_2);
}

#[test]
fn port_fallback_and_explicit_occupied_port_error() {
    let occupier = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
    let occupied_port = occupier.local_addr().unwrap().port();

    // Default fallback picks a different free port when the default port is occupied.
    let fallback =
        bind_listener_with_default(IpAddr::V4(Ipv4Addr::LOCALHOST), None, occupied_port)
            .expect("default fallback should bind a free port");
    let fallback_addr = fallback.local_addr().unwrap();
    assert_ne!(fallback_addr.port(), occupied_port);
    assert_ne!(fallback_addr.port(), 0);
    assert_eq!(
        format_url(fallback_addr),
        format!("http://localhost:{}/", fallback_addr.port())
    );
    drop(fallback);

    // Explicit `--port <occupied> --no-open` must fail with a clear non-zero exit.
    let output = Command::new(env!("CARGO_BIN_EXE_code-smore"))
        .args(["serve", "--port", &occupied_port.to_string(), "--no-open"])
        .stdin(Stdio::null())
        .output()
        .expect("failed to execute code-smore serve");
    assert!(
        !output.status.success(),
        "explicit occupied port should exit non-zero"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    if HAS_WASM {
        assert!(
            stderr.contains(&occupied_port.to_string()),
            "expected stderr to mention occupied port {occupied_port}, got: {stderr}"
        );
    } else {
        assert!(
            stderr.contains("wasm32-unknown-unknown"),
            "expected stderr to mention missing wasm32-unknown-unknown target, got: {stderr}"
        );
    }

    drop(occupier);
}

#[test]
fn cli_serve_subprocess_serves_index_and_wasm() {
    if !HAS_WASM {
        let output = Command::new(env!("CARGO_BIN_EXE_code-smore"))
            .args(["serve", "--port", "0", "--no-open"])
            .stdin(Stdio::null())
            .output()
            .expect("failed to execute code-smore serve");
        assert!(
            !output.status.success(),
            "code-smore serve should exit non-zero when built without embedded wasm"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("wasm32-unknown-unknown"),
            "expected stderr to mention missing wasm32-unknown-unknown target, got: {stderr}"
        );
        return;
    }

    let mut child = Command::new(env!("CARGO_BIN_EXE_code-smore"))
        .args(["serve", "--port", "0", "--no-open"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn code-smore serve");

    let stdout = child.stdout.take().expect("missing stdout pipe");
    let _guard = ChildGuard(child);

    // Reading line 1 from stdout must return immediately (stdout flushed).
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .expect("failed to read URL line from stdout");
    let url = line.trim();
    assert!(
        url.starts_with("http://localhost:") && url.ends_with('/'),
        "unexpected URL line on stdout: {url:?}"
    );

    let port_str = url
        .strip_prefix("http://localhost:")
        .unwrap()
        .strip_suffix('/')
        .unwrap();
    let port: u16 = port_str
        .parse()
        .unwrap_or_else(|e| panic!("invalid port {port_str:?}: {e}"));
    assert_ne!(port, 0);

    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);

    // Fetch / over real TCP.
    let index_resp = send_http(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(index_resp.status_line, "HTTP/1.1 200 OK");
    assert_eq!(
        index_resp.headers.get("content-type").map(String::as_str),
        Some("text/html; charset=utf-8")
    );
    let html = std::str::from_utf8(&index_resp.body).unwrap();
    assert!(html.contains(&format!("data-version=\"v{}\"", env!("CARGO_PKG_VERSION"))));

    // Fetch /code_smore.wasm over real TCP.
    let wasm_resp = send_http(
        addr,
        "GET /code_smore.wasm HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(wasm_resp.status_line, "HTTP/1.1 200 OK");
    assert_eq!(
        wasm_resp.headers.get("content-type").map(String::as_str),
        Some("application/wasm")
    );
    assert!(wasm_resp.body.len() > 500_000);
    assert_eq!(&wasm_resp.body[..4], b"\0asm");
}
