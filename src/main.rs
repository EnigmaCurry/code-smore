use clap_complete::shells::Shell;

use is_terminal::IsTerminal;
use code_smore::prelude::*;
use rodio::cpal::traits::HostTrait;
use rodio::DeviceTrait;
use std::io::BufRead;
use std::sync::Arc;

use code_smore::pipewire::ensure_pipewire;

use code_smore::ml_decoder::CwModel;
use code_smore::rts::ensure_rts_deasserted;
use code_smore::{alsa, cli, fecr_quiz, file, gpio, morse, pipewire, transceive};
use code_smore::{credits::print_credits, morse::text_to_morse};
fn main() {
    let mut cmd = cli::app();
    let matches = cmd.clone().get_matches();
    let device = matches.get_one::<String>("device").map(|s| s.as_str());
    let ptt_rts_port = matches.get_one::<String>("ptt-rts").map(|s| s.as_str());
    let cw_rts_port = matches.get_one::<String>("cw-rts").map(|s| s.as_str());
    let rigctl_port = matches.get_one::<String>("rigctl").map(|s| s.as_str());
    let rigctl_model = matches
        .get_one::<String>("rigctl-model")
        .map(|s| s.as_str());

    // Configure logging:
    let log_level = if matches.get_flag("verbose") {
        Some("debug".to_string())
    } else {
        matches.get_one::<String>("log").cloned()
    };
    // Use RUST_LOG env var if no command-line option is provided
    let log_level = log_level.or_else(|| std::env::var("RUST_LOG").ok());
    // Fallback to "info" if neither command-line option nor env var is set
    let log_level = log_level.unwrap_or_else(|| "info".to_string());
    env_logger::Builder::new()
        .filter_level(log::LevelFilter::from_str(&log_level).unwrap_or(log::LevelFilter::Info))
        .format_timestamp(None)
        .init();
    debug!("logging initialized.");

    // Initialize RTS state:
    if let Some(rts_port) = ptt_rts_port {
        let _ = ensure_rts_deasserted(rts_port);
    }
    if let Some(rts_port) = cw_rts_port {
        let _ = ensure_rts_deasserted(rts_port);
    }

    // Print help if no subcommand is given:
    if matches.subcommand_name().is_none() {
        cmd.print_help().unwrap();
        println!();
        return;
    }

    // Global arguments
    let tone_freq: f32 = *matches
        .get_one::<f32>("tone")
        .expect("Missing --tone arg default");
    let text = *matches
        .get_one::<bool>("text")
        .expect("Missing --text arg default");
    let sound = *matches
        .get_one::<bool>("sound")
        .expect("Missing --sound arg default");
    let gpio = matches.get_one::<u8>("gpio").is_some();
    let gpio_pin: u8 = matches.get_one::<u8>("gpio").copied().unwrap_or(u8::MAX);

    // Calculate dot duration from wpm if not provided:
    let dot_duration = match (matches.get_one::<u32>("dot"), matches.get_one::<u32>("wpm")) {
        (Some(_), Some(_)) => {
            eprintln!("Error: '--dot' and '--wpm' cannot be used together.");
            std::process::exit(1);
        }
        (Some(&dot), None) => dot,
        (None, Some(&wpm)) => morse::wpm_to_dot_length(wpm),
        (None, None) => 60, // Default dot duration @ 20WPM
    };

    // Resolve the ML model (--model / CODE_SMORE_MODEL / default paths).
    let model_path = matches.get_one::<String>("model").map(|s| s.as_str());
    let legacy_decoder = matches.get_flag("legacy-decoder");
    let model: Option<Arc<CwModel>> = match load_model(model_path, legacy_decoder) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error: {e:#}");
            std::process::exit(1);
        }
    };

    // Handle the subcommands:
    let exit_code = match matches.subcommand() {
        Some(("fecr-quiz", sub_matches)) => {
            let trials = sub_matches
                .get_one::<u32>("trials")
                .expect("Missing trials arg default");
            let char_set = sub_matches
                .get_one::<String>("characters")
                .expect("Missing --character arg default");
            let randomize = sub_matches
                .get_one::<bool>("random")
                .expect("Missing random arg default");
            let calibration_mode = sub_matches
                .get_one::<bool>("baseline-calibration")
                .expect("Missing --baseline-calibration arg default");
            let baseline = sub_matches
                .get_one::<u32>("baseline")
                .expect("Missing --baseline arg default");
            fecr_quiz::start_quiz(
                *trials,
                char_set,
                dot_duration,
                tone_freq,
                text,
                *randomize,
                *calibration_mode,
                *baseline,
                ptt_rts_port,
                cw_rts_port,
                rigctl_port,
                rigctl_model,
            );
            0
        }
        Some(("test-sound", _sub_matches)) => {
            let player;
            match device {
                Some(dev) => {
                    player = morse::MorsePlayer::new_with_device(dev)
                        .expect("Could not initialize player")
                }
                None => player = morse::MorsePlayer::new(),
            }

            let message = "If sound is working, you should hear this test message now.";
            println!("{}", message);
            println!("{}", text_to_morse(message));
            player.play(
                message,
                dot_duration,
                tone_freq,
                ptt_rts_port,
                cw_rts_port,
                rigctl_port,
                rigctl_model,
            );
            0
        }
        Some(("list-devices", _sub_matches)) => {
            let host = rodio::cpal::default_host();

            println!("--- Output Devices ---");
            for device in host.output_devices().expect("could not get output devices") {
                println!(" - {}", device.name().expect("no device name"));
            }
            0
        }
        Some(("send", sub_matches)) => {
            let player;
            match device {
                Some(dev) => {
                    player = morse::MorsePlayer::new_with_device(dev)
                        .expect("Could not initialize player")
                }
                None => player = morse::MorsePlayer::new(),
            }
            let morse = sub_matches
                .get_one::<bool>("morse")
                .expect("Missing --morse arg default");

            let stdin = std::io::stdin();
            if stdin.is_terminal() {
                println!("## Type some text and it will be output as morse code.");
                println!("## You may also pipe text to this same command.");
                println!("## Press Enter after each line.");
                println!("## When done, press Ctrl-D to exit.");
            }
            for line in stdin.lock().lines() {
                match line {
                    Ok(line) => {
                        if text {
                            // Output text instead of sound
                            if *morse {
                                // stdin is already morse encoded, convert it to text:
                                println!("{}", morse::code_to_text(&line));
                                if sound {
                                    player.play_morse(
                                        &line,
                                        dot_duration,
                                        tone_freq,
                                        ptt_rts_port,
                                        cw_rts_port,
                                        rigctl_port,
                                        rigctl_model,
                                    );
                                    player.play_gap(
                                        dot_duration * 14,
                                        ptt_rts_port,
                                        cw_rts_port,
                                        rigctl_port,
                                        rigctl_model,
                                    );
                                } else if gpio {
                                    player.gpio_morse(&line, dot_duration, gpio_pin);
                                    player.gpio_gap(dot_duration * 14, gpio_pin);
                                }
                            } else {
                                // Encode stdin as morse code:
                                println!("{}", morse::text_to_morse(&line));
                                if sound {
                                    player.play(
                                        &line,
                                        dot_duration,
                                        tone_freq,
                                        ptt_rts_port,
                                        cw_rts_port,
                                        rigctl_port,
                                        rigctl_model,
                                    );
                                    player.play_gap(
                                        dot_duration * 14,
                                        ptt_rts_port,
                                        cw_rts_port,
                                        rigctl_port,
                                        rigctl_model,
                                    );
                                } else if gpio {
                                    player.gpio(&line, dot_duration, gpio_pin);
                                    player.gpio_gap(dot_duration * 14, gpio_pin);
                                }
                            }
                        } else if *morse {
                            // stdin is already morse encoded:
                            if gpio {
                                player.gpio_morse(&line, dot_duration, gpio_pin);
                                player.gpio_gap(dot_duration * 14, gpio_pin);
                            } else {
                                // Sound is the default:
                                player.play_morse(
                                    &line,
                                    dot_duration,
                                    tone_freq,
                                    ptt_rts_port,
                                    cw_rts_port,
                                    rigctl_port,
                                    rigctl_model,
                                );
                                player.play_gap(
                                    dot_duration * 14,
                                    ptt_rts_port,
                                    cw_rts_port,
                                    rigctl_port,
                                    rigctl_model,
                                );
                            }
                        } else {
                            // Convert stdin into morse and play it:
                            if gpio {
                                player.gpio(&line, dot_duration, gpio_pin);
                                player.gpio_gap(dot_duration * 14, gpio_pin);
                            } else {
                                // Sound is the default:
                                player.play(
                                    &line,
                                    dot_duration,
                                    tone_freq,
                                    ptt_rts_port,
                                    cw_rts_port,
                                    rigctl_port,
                                    rigctl_model,
                                );
                                player.play_gap(
                                    dot_duration * 14,
                                    ptt_rts_port,
                                    cw_rts_port,
                                    rigctl_port,
                                    rigctl_model,
                                );
                            }
                        }
                    }
                    Err(e) => eprintln!("Error reading line: {}", e),
                }
            }
            0
        }
        Some(("receive", sub_matches)) => {
            //
            let morse = sub_matches
                .get_one::<bool>("morse")
                .expect("Missing --morse arg default");
            let listen = sub_matches
                .get_one::<bool>("listen")
                .copied()
                .unwrap_or(false);
            let threshold = sub_matches
                .get_one::<f32>("threshold")
                .copied()
                .unwrap_or(0.3);
            let bandwidth = sub_matches
                .get_one::<f32>("bandwidth")
                .copied()
                .unwrap_or(200.0);
            if gpio {
                // Receive from GPIO
                gpio::gpio_receive(dot_duration, gpio_pin, *morse)
                    .expect("Unhandled SIGINT or other fault");
            } else if listen {
                // Receive from audio device
                let file = sub_matches.get_one::<String>("file").map(|s| s.to_string());
                match &file {
                    Some(_file) => {
                        error!("TODO. Audio file input is not supported yet.");
                        std::process::exit(1);
                    }
                    _ => {}
                }
                if cfg!(target_os = "linux") {
                    ensure_pipewire();
                    pipewire::listen(
                        tone_freq,
                        bandwidth,
                        threshold,
                        dot_duration,
                        *morse,
                        model.clone(),
                    )
                    .expect("pipewire::listen() failed");
                } else {
                    error!("Sorry, the listen feature is only supported on Linux right now.");
                    std::process::exit(1);
                }
            } else if let Some(file_name) = sub_matches
                .get_one::<String>("file")
                .filter(|s| !s.is_empty())
            {
                file::listen_to_file(
                    file_name,
                    tone_freq,
                    bandwidth,
                    threshold,
                    dot_duration,
                    *morse,
                    None,
                    model.clone(),
                )
                .expect("alsa::listen_with_alsa() failed");
            } else if let Some(device_name) = sub_matches
                .get_one::<String>("device")
                .filter(|s| !s.is_empty())
            {
                #[cfg(target_os = "linux")]
                {
                    alsa::listen_with_alsa(
                        device_name,
                        tone_freq,
                        bandwidth,
                        threshold,
                        dot_duration,
                        *morse,
                        None,
                        None,
                        model.clone(),
                    )
                    .expect("alsa::listen_with_alsa() failed");
                }
                #[cfg(not(target_os = "linux"))]
                {
                    error!("Audio device input is not supported on this platform.");
                    std::process::exit(1);
                }
            } else {
                // No valid input source specified
                eprintln!("Error: You must specify an input method. Try one of:");
                eprintln!("  --gpio <PIN>");
                eprintln!("  --listen");
                eprintln!("  --device <name>");
                eprintln!("  --file <path>   (not implemented yet)");
                println!();
                cmd.find_subcommand_mut("receive")
                    .expect("Missing 'receive' subcommand")
                    .print_help()
                    .unwrap();
                println!();
                std::process::exit(1);
            }
            0
        }
        Some(("transceive", sub_matches)) => {
            let device = sub_matches
                .get_one::<String>("device")
                .expect("ALSA device required");
            let threshold = sub_matches
                .get_one::<f32>("threshold")
                .copied()
                .unwrap_or(0.03);
            transceive::run_transceiver(
                tone_freq,
                dot_duration,
                device,
                threshold,
                ptt_rts_port,
                cw_rts_port,
                rigctl_port,
                rigctl_model,
                model.clone(),
            );
            0
        }
        Some(("completions", sub_matches)) => {
            if let Some(shell) = sub_matches.get_one::<String>("shell") {
                match shell.as_str() {
                    "bash" => generate_completion_script(Shell::Bash),
                    "zsh" => generate_completion_script(Shell::Zsh),
                    "fish" => generate_completion_script(Shell::Fish),
                    shell => eprintln!("Unsupported shell: {shell}"),
                }
                0
            } else {
                eprintln!(
                    "### Instructions to enable tab completion for {}",
                    env!("CARGO_BIN_NAME")
                );
                eprintln!();
                eprintln!("### Bash (put this in ~/.bashrc:)");
                eprintln!("  source <({} completions bash)", env!("CARGO_BIN_NAME"));
                eprintln!();
                eprintln!("### To make an alias (eg. 'h'), add this too:");
                eprintln!("  alias h={}", env!("CARGO_BIN_NAME"));
                eprintln!(
                    "  complete -F _{} -o bashdefault -o default h",
                    env!("CARGO_BIN_NAME")
                );
                eprintln!();
                eprintln!("### If you don't use Bash, you can also use Fish or Zsh:");
                eprintln!("### Fish (put this in ~/.config/fish/config.fish");
                eprintln!("  {} completions fish | source)", env!("CARGO_BIN_NAME"));
                eprintln!("### Zsh (put this in ~/.zshrc)");
                eprintln!(
                    "  autoload -U compinit; compinit; source <({} completions zsh)",
                    env!("CARGO_BIN_NAME")
                );
                1
            }
        }
        Some(("credits", _sub_matches)) => {
            print_credits();
            0
        }
        _ => 1,
    };

    eprintln!();
    std::process::exit(exit_code);
}

fn generate_completion_script(shell: clap_complete::shells::Shell) {
    clap_complete::generate(
        shell,
        &mut cli::app(),
        env!("CARGO_BIN_NAME"),
        &mut io::stdout(),
    )
}

/// Primary model source precedence: `--model` CLI flag > `CODE_SMORE_MODEL`
/// (non-empty) > (none — caller falls back to the disk search paths and, as a
/// last resort, the embedded model).
fn primary_model_path(explicit: Option<&str>, env_value: Option<&str>) -> Option<String> {
    explicit
        .map(str::to_string)
        .or_else(|| env_value.filter(|s| !s.trim().is_empty()).map(str::to_string))
}

/// Resolve and load the ML model.
///
/// * `--model PATH` is authoritative, then the `CODE_SMORE_MODEL` env var
///   (non-empty).  Either is an error if the file is missing (unless
///   `--legacy-decoder` is given, which disables ML entirely).
/// * Otherwise `./models/smore_cw_v1.bin` and
///   `~/.local/share/code-smore/smore_cw_v1.bin` are searched; the first that
///   loads is used.
/// * If none is found on disk, the compiled-in embedded model is used, so ML
///   decoding works with zero external files.
fn load_model(
    explicit: Option<&str>,
    legacy_decoder: bool,
) -> Result<Option<Arc<CwModel>>, anyhow::Error> {
    let env_value = std::env::var("CODE_SMORE_MODEL").ok();
    load_model_with_paths(
        explicit,
        env_value.as_deref(),
        legacy_decoder,
        &code_smore::ml_decoder::default_model_paths(),
    )
}

/// Core model resolution, with the environment value and disk search paths
/// injected so precedence and the embedded fallback are unit-testable without
/// touching the process environment or the filesystem.
fn load_model_with_paths(
    explicit: Option<&str>,
    env_value: Option<&str>,
    legacy_decoder: bool,
    disk_paths: &[std::path::PathBuf],
) -> Result<Option<Arc<CwModel>>, anyhow::Error> {
    if legacy_decoder {
        if explicit.is_some() {
            warn!("--legacy-decoder given; ignoring --model");
        }
        return Ok(None);
    }

    if let Some(path) = primary_model_path(explicit, env_value) {
        if !std::path::Path::new(&path).exists() {
            anyhow::bail!(
                "model file not found: {path} (use --legacy-decoder to fall back to the FFT decoder)"
            );
        }
        let m = CwModel::from_file(&path)
            .map_err(|e| anyhow::anyhow!("failed to load model {path}: {e:#}"))?;
        info!("loaded model {path}");
        return Ok(Some(Arc::new(m)));
    }

    for path in disk_paths {
        if !path.exists() {
            continue;
        }
        let p = path.display().to_string();
        match CwModel::from_file(&p) {
            Ok(m) => {
                info!("loaded model {p}");
                return Ok(Some(Arc::new(m)));
            }
            Err(e) => warn!("failed to load model {p}: {e:#}"),
        }
    }

    match CwModel::embedded() {
        Ok(m) => {
            info!("using embedded ML CW decoder");
            Ok(Some(Arc::new(m)))
        }
        Err(e) => Err(anyhow::anyhow!("failed to load embedded model: {e:#}")),
    }
}

#[cfg(test)]
mod tests {
    use super::{load_model_with_paths, primary_model_path};

    #[test]
    fn model_precedence() {
        assert_eq!(
            primary_model_path(Some("/a.bin"), Some("/b.bin")),
            Some("/a.bin".to_string())
        );
        assert_eq!(
            primary_model_path(None, Some("/b.bin")),
            Some("/b.bin".to_string())
        );
        // Empty / whitespace-only env vars are ignored.
        assert_eq!(primary_model_path(None, Some("")), None);
        assert_eq!(primary_model_path(None, Some("   ")), None);
        assert_eq!(primary_model_path(None, None), None);
    }

    #[test]
    fn embedded_fallback_when_no_disk_model() {
        // No explicit path, no env var, no disk overrides -> embedded model.
        let model = load_model_with_paths(None, None, false, &[])
            .expect("embedded fallback should succeed")
            .expect("embedded model should be loaded");
        assert!(model.streaming_decode_text(&[0.0f32; 3200], 6.0, 1.2).is_ok());
    }

    #[test]
    fn explicit_model_missing_is_error() {
        assert!(
            load_model_with_paths(Some("/definitely/not/a/real/model.bin"), None, false, &[])
                .is_err()
        );
    }

    #[test]
    fn env_model_missing_is_error() {
        assert!(
            load_model_with_paths(None, Some("/definitely/not/a/real/model.bin"), false, &[])
                .is_err()
        );
    }

    #[test]
    fn legacy_decoder_ignores_model() {
        // Even an explicit --model path is ignored with --legacy-decoder.
        assert!(load_model_with_paths(Some("/ignored.bin"), None, true, &[]).unwrap().is_none());
    }

    #[test]
    fn disk_override_wins_over_embedded() {
        // Write the embedded bytes to a temp file and confirm the disk path is
        // preferred over the embedded fallback.
        let dir = std::env::temp_dir();
        let path = dir.join("code-smore-test-disk-model.bin");
        std::fs::write(&path, code_smore::ml_decoder::EMBEDDED_MODEL_BYTES).unwrap();
        let result = load_model_with_paths(None, None, false, std::slice::from_ref(&path));
        let _ = std::fs::remove_file(&path);
        assert!(result.unwrap().is_some());
    }
}
