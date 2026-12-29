use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=CODE_SMORE_BUILDING_WEB_WASM");
    println!("cargo:rerun-if-env-changed=CODE_SMORE_REQUIRE_WASM");
    println!("cargo:rerun-if-env-changed=CODE_SMORE_SKIP_WASM_BUILD");
    println!("cargo:rerun-if-env-changed=PATH");

    let serve_enabled = env::var_os("CARGO_FEATURE_SERVE").is_some();
    let target_family = env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // Never embed web assets or recurse into web/native when building the wasm
    // or Android receivers, or when the `serve` feature is disabled.
    if !serve_enabled || target_family == "wasm" || target_os == "android" {
        return;
    }

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let pkg_version = env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION not set");
    let building_wasm = env::var("CODE_SMORE_BUILDING_WEB_WASM").as_deref() == Ok("1");

    let site_dir = manifest_dir.join("web").join("site");
    let stage_dir = out_dir.join("embedded_web");
    if stage_dir.exists() {
        fs::remove_dir_all(&stage_dir).expect("failed to clean staged embedded_web dir");
    }
    fs::create_dir_all(&stage_dir).expect("failed to create staged embedded_web dir");

    println!("cargo:rerun-if-changed=web/site");

    let mut site_files = Vec::new();
    collect_files(&site_dir, &site_dir, &mut site_files);
    site_files.sort();

    let mut entries: Vec<(String, &'static str, String)> = Vec::new();
    let mut stamped_sw = false;
    let mut stamped_index = false;

    for rel in site_files {
        if rel == "code_smore.wasm" {
            continue;
        }
        println!("cargo:rerun-if-changed=web/site/{rel}");

        let src_path = site_dir.join(&rel);
        let dst_path = stage_dir.join(&rel);
        if let Some(parent) = dst_path.parent() {
            fs::create_dir_all(parent).expect("failed to create staged parent dir");
        }

        if rel == "sw.js" {
            let text = fs::read_to_string(&src_path).expect("failed to read web/site/sw.js");
            let needle = "const VERSION = 'dev'";
            let replacement = format!("const VERSION = 'v{pkg_version}'");
            assert!(
                text.contains(needle),
                "web/site/sw.js must contain `{needle}` for version stamping"
            );
            let stamped = text.replacen(needle, &replacement, 1);
            assert!(
                stamped.contains(&replacement) && !stamped.contains(needle),
                "failed to stamp version into sw.js"
            );
            fs::write(&dst_path, stamped.as_bytes()).expect("failed to write staged sw.js");
            stamped_sw = true;
        } else if rel == "index.html" {
            let text = fs::read_to_string(&src_path).expect("failed to read web/site/index.html");
            let needle = "data-version=\"dev\"";
            let replacement = format!("data-version=\"v{pkg_version}\"");
            assert!(
                text.contains(needle),
                "web/site/index.html must contain `{needle}` for version stamping"
            );
            let stamped = text.replacen(needle, &replacement, 1);
            assert!(
                stamped.contains(&replacement) && !stamped.contains(needle),
                "failed to stamp version into index.html"
            );
            fs::write(&dst_path, stamped.as_bytes()).expect("failed to write staged index.html");
            stamped_index = true;
        } else {
            fs::copy(&src_path, &dst_path)
                .unwrap_or_else(|e| panic!("failed to stage web/site/{rel}: {e}"));
        }

        let mime = mime_type(&rel);
        entries.push((format!("/{rel}"), mime, rel));
    }

    assert!(stamped_sw, "web/site/sw.js was not found");
    assert!(stamped_index, "web/site/index.html was not found");

    let web_native_dir = manifest_dir.join("web").join("native");
    let web_native_toml = web_native_dir.join("Cargo.toml");
    let prebuilt_wasm = site_dir.join("code_smore.wasm");
    let require_wasm = env::var_os("CODE_SMORE_REQUIRE_WASM")
        .is_some_and(|v| !v.is_empty() && v != "0");
    let skip_wasm_build = env::var_os("CODE_SMORE_SKIP_WASM_BUILD")
        .is_some_and(|v| !v.is_empty() && v != "0");

    let mut wasm_build_err: Option<String> = None;
    let mut compiled_wasm: Option<PathBuf> = None;

    if skip_wasm_build {
        wasm_build_err = Some("CODE_SMORE_SKIP_WASM_BUILD is set".to_string());
    } else if !building_wasm && web_native_toml.is_file() {
        match has_wasm32_toolchain() {
            Ok(()) => {
                emit_wasm_rerun_hints(&manifest_dir);
                match try_build_web_wasm(&web_native_dir, &web_native_toml, &out_dir) {
                    Ok(wasm_path) => compiled_wasm = Some(wasm_path),
                    Err(err) => {
                        if require_wasm {
                            panic!(
                                "CODE_SMORE_REQUIRE_WASM is set, and building web/native failed: {err}"
                            );
                        }
                        wasm_build_err = Some(err);
                    }
                }
            }
            Err(err) => {
                wasm_build_err = Some(err);
            }
        }
    } else if !web_native_toml.is_file() {
        wasm_build_err = Some("web/native sources not present".to_string());
    }

    let has_wasm = if let Some(wasm_path) = compiled_wasm {
        let dst_wasm = stage_dir.join("code_smore.wasm");
        fs::copy(&wasm_path, &dst_wasm).unwrap_or_else(|e| {
            panic!(
                "failed to stage compiled wasm from {}: {e}",
                wasm_path.display()
            )
        });
        entries.push((
            "/code_smore.wasm".to_string(),
            "application/wasm",
            "code_smore.wasm".to_string(),
        ));
        true
    } else if prebuilt_wasm.is_file()
        && fs::metadata(&prebuilt_wasm).is_ok_and(|m| m.len() > 0)
    {
        println!("cargo:rerun-if-changed=web/site/code_smore.wasm");
        let dst_wasm = stage_dir.join("code_smore.wasm");
        fs::copy(&prebuilt_wasm, &dst_wasm)
            .expect("failed to stage prebuilt web/site/code_smore.wasm");
        entries.push((
            "/code_smore.wasm".to_string(),
            "application/wasm",
            "code_smore.wasm".to_string(),
        ));
        true
    } else {
        println!("cargo:rerun-if-changed=web/site/code_smore.wasm");
        let err = wasm_build_err
            .as_deref()
            .unwrap_or("wasm32-unknown-unknown toolchain unavailable");
        if require_wasm {
            panic!(
                "CODE_SMORE_REQUIRE_WASM is set, but code_smore.wasm could not be built or found ({err})"
            );
        }
        println!(
            "cargo:warning=Building code-smore without embedded WebAssembly ({err}); \
             install lld / wasm32-unknown-unknown or run just web-build to enable code-smore serve."
        );
        false
    };

    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut generated = String::new();
    generated.push_str(&format!("pub const HAS_WASM: bool = {has_wasm};\n"));
    generated.push_str("pub const ASSETS: &[(&str, &str, &[u8])] = &[\n");
    for (url_path, mime, rel) in &entries {
        let suffix = format!("/embedded_web/{rel}");
        generated.push_str(&format!(
            "    ({url_path:?}, {mime:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), {suffix:?}))),\n"
        ));
    }
    generated.push_str("];\n");

    let out_rs = out_dir.join("embedded_web.rs");
    fs::write(&out_rs, generated).expect("failed to write embedded_web.rs");
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.expect("failed to read dir entry");
        let path = entry.path();
        if path.is_dir() {
            collect_files(root, &path, out);
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .expect("strip_prefix failed")
                .to_str()
                .expect("non-UTF-8 asset path")
                .replace('\\', "/");
            out.push(rel);
        }
    }
}

fn emit_dir_rerun_hints(manifest_dir: &Path, rel_dir: &str) {
    let full = manifest_dir.join(rel_dir);
    if !full.exists() {
        return;
    }
    println!("cargo:rerun-if-changed={rel_dir}");
    let mut files = Vec::new();
    collect_files(&full, &full, &mut files);
    files.sort();
    for f in files {
        println!("cargo:rerun-if-changed={rel_dir}/{f}");
    }
}

fn emit_wasm_rerun_hints(manifest_dir: &Path) {
    for rel in [
        "web/native/Cargo.toml",
        "web/native/Cargo.lock",
        "web/native/.cargo/config.toml",
        "receiver/Cargo.toml",
        "src/lib.rs",
        "src/ml_decoder.rs",
        "src/resampler.rs",
        "src/fft.rs",
        "src/filter.rs",
        "src/morse.rs",
        "src/prosign.rs",
        "src/receive.rs",
        "src/sim.rs",
        "src/jsonfmt.rs",
        "src/message.rs",
        "src/prelude.rs",
        "models/smore_cw_v1.bin",
    ] {
        if manifest_dir.join(rel).exists() {
            println!("cargo:rerun-if-changed={rel}");
        }
    }
    emit_dir_rerun_hints(manifest_dir, "web/native/src");
    emit_dir_rerun_hints(manifest_dir, "receiver/src");
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn has_bundled_wasm_linker(rustlib: &Path) -> bool {
    let Ok(entries) = fs::read_dir(rustlib) else {
        return false;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let bin = dir.join("bin");
        let candidates = [
            bin.join("rust-lld"),
            bin.join("rust-lld.exe"),
            bin.join("gcc-ld").join("ld.lld"),
            bin.join("gcc-ld").join("ld.lld.exe"),
        ];
        if candidates.iter().any(|p| is_executable_file(p)) {
            return true;
        }
    }
    false
}

fn has_wasm_linker_on_path() -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    let names = [
        "rust-lld",
        "rust-lld.exe",
        "lld",
        "lld.exe",
        "wasm-ld",
        "wasm-ld.exe",
    ];
    for dir in env::split_paths(&path_var) {
        if names.iter().any(|name| is_executable_file(&dir.join(name))) {
            return true;
        }
    }
    false
}

fn has_wasm32_toolchain() -> Result<(), String> {
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let output = Command::new(&rustc)
        .args(["--print", "sysroot"])
        .output()
        .map_err(|e| format!("failed to run rustc --print sysroot: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "rustc --print sysroot failed with status {}",
            output.status
        ));
    }
    let sysroot = String::from_utf8(output.stdout)
        .map_err(|e| format!("rustc sysroot path is not valid UTF-8: {e}"))?;
    let rustlib = PathBuf::from(sysroot.trim()).join("lib").join("rustlib");
    if !rustlib.join("wasm32-unknown-unknown").is_dir() {
        return Err("wasm32-unknown-unknown target not installed".to_string());
    }
    if has_bundled_wasm_linker(&rustlib) || has_wasm_linker_on_path() {
        Ok(())
    } else {
        Err("linker `lld` / `rust-lld` / `wasm-ld` not found".to_string())
    }
}

fn try_build_web_wasm(
    web_native_dir: &Path,
    web_native_toml: &Path,
    out_dir: &Path,
) -> Result<PathBuf, String> {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let wasm_target_dir = out_dir.join("wasm-target");
    let manifest_path = web_native_toml
        .to_str()
        .ok_or_else(|| "non-UTF-8 web/native/Cargo.toml path".to_string())?;
    let target_dir = wasm_target_dir
        .to_str()
        .ok_or_else(|| "non-UTF-8 OUT_DIR wasm-target path".to_string())?;

    let mut cmd = Command::new(cargo);
    cmd.current_dir(web_native_dir)
        .args([
            "build",
            "--manifest-path",
            manifest_path,
            "--target",
            "wasm32-unknown-unknown",
            "--release",
            "--locked",
            "--target-dir",
            target_dir,
        ])
        .env("CODE_SMORE_BUILDING_WEB_WASM", "1")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("CARGO_BUILD_RUSTFLAGS")
        .env_remove("CARGO_BUILD_TARGET")
        .env_remove("CARGO_TARGET_DIR");

    let status = cmd
        .status()
        .map_err(|e| format!("failed to invoke cargo to build web/native wasm: {e}"))?;
    if !status.success() {
        return Err(format!(
            "building web/native for wasm32-unknown-unknown failed with status {status}"
        ));
    }

    let wasm_path = wasm_target_dir
        .join("wasm32-unknown-unknown")
        .join("release")
        .join("code_smore_web.wasm");
    if !wasm_path.is_file() || !fs::metadata(&wasm_path).is_ok_and(|m| m.len() > 0) {
        return Err(format!(
            "expected compiled wasm at {}",
            wasm_path.display()
        ));
    }
    Ok(wasm_path)
}

fn mime_type(rel_path: &str) -> &'static str {
    match Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
    {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "wasm" => "application/wasm",
        "webmanifest" => "application/manifest+json; charset=utf-8",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}
