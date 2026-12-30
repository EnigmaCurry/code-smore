use clap::{value_parser, Arg, Command};

pub fn app() -> Command {
    Command::new(env!("CARGO_PKG_NAME"))
        .version(env!("CARGO_PKG_VERSION"))
        .author(env!("CARGO_PKG_AUTHORS"))
        .about(env!("CARGO_PKG_DESCRIPTION"))
        .arg(
            Arg::new("dot")
                .long("dot")
                .global(true)
                .num_args(1)
                .value_name("DOT_DURATION")
                .value_parser(value_parser!(u32))
                .help("Sets the dot duration in milliseconds [default: 60]"),
        )
        .arg(
            Arg::new("wpm")
                .long("wpm")
                .global(true)
                .num_args(1)
                .value_name("WPM")
                .value_parser(value_parser!(u32))
                .help(
                    "Sets the speed in words per minute [default: 20]",
                ),
        )
        .arg(
            Arg::new("tone")
                .long("tone")
                .global(true)
                .num_args(1)
                .value_name("TONE_FREQ")
                .value_parser(value_parser!(f32))
                .default_value("440.0")
                .help("Sets the tone frequency in Hz (on `receive` this applies only to --legacy-decoder)"),
        )
        .arg(
            Arg::new("text")
                .long("text")
                .global(true)
                .action(clap::ArgAction::SetTrue)
                .help(
                    "Output text rather than sound",
                ),
        )
        .arg(
            Arg::new("sound")
                .long("sound")
                .global(true)
                .action(clap::ArgAction::SetTrue)
                .help(
                    "Output sound in addition to the --text option",
                ),
        )
        .arg(
            Arg::new("device")
                .long("device")
                .global(true)
                .num_args(1)
                .value_name("DEVICE")
                .help("Choose an explicit sound device instead of the system default")
        )
        .arg(
            Arg::new("log")
                .long("log")
                .global(true)
                .num_args(1)
                .value_name("LEVEL")
                .value_parser(["trace", "debug", "info", "warn", "error"])
                .hide(true)
                .help(
                    "Sets the log level, overriding the RUST_LOG environment variable.",
                ),
        )
        .arg(
            Arg::new("model")
                .long("model")
                .global(true)
                .num_args(1)
                .value_name("PATH")
                .help(
                    "Override the built-in ML CW decoder with an explicit \
                     smore_cw_v1.bin CRNN-CTC model. Also respects the \
                     CODE_SMORE_MODEL env var, then ./models/smore_cw_v1.bin \
                     and ~/.local/share/code-smore/smore_cw_v1.bin; the \
                     built-in decoder is used when none is given",
                ),
        )
        .arg(
            Arg::new("legacy-decoder")
                .long("legacy-decoder")
                .global(true)
                .action(clap::ArgAction::SetTrue)
                .help(
                    "Use the legacy FFT threshold decoder instead of the built-in ML CW decoder",
                ),
        )
        .arg(
            Arg::new("verbose")
                .short('v')
                .global(true)
                .hide(true)
                .help("Sets the log level to debug.")
                .action(clap::ArgAction::SetTrue),
        )
        .subcommand(
            Command::new("fecr-quiz")
                .about(
                    "Start the Fast Enough Character Recognition quiz",
                )
                .arg(
                    Arg::new("characters")
                        .short('c')
                        .long("characters")
                        .default_value("ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890")
                        .help("Character set to shuffle/randomize for the quiz"),
                )
                .arg(
                    Arg::new("baseline-calibration")
                        .short('B')
                        .long("baseline-calibration")
                        .help(
                            "Runs the calibration process to calculate your personal output latency",
                        )
                        .action(clap::ArgAction::SetTrue),
                )
                .arg(
                    Arg::new("baseline")
                        .short('b')
                        .long("baseline")
                        .help("The baseline keyboard input latency in milliseconds")
                        .default_value("500")
                        .value_parser(value_parser!(u32)),
                )
                .arg(
                    Arg::new("trials")
                        .long("trials")
                        .default_value("26")
                        .value_parser(value_parser!(u32)),
                )
                .arg(
                    Arg::new("random")
                        .long("random")
                        .help(
                            "True randomization of characters (not just
    shuffled)",
                        )
                        .action(clap::ArgAction::SetTrue),
                ),
        )
        .subcommand(Command::new("test-sound").about(
            "Test that sound is working",
        ))
        .subcommand(Command::new("list-devices").about(
            "List all system sound devices",
        ))
        .subcommand(
            Command::new("send")
                .about(
                    "Send text from stdin as morse code",
                )
                .arg(
                    Arg::new("morse")
                        .long("morse")
                        .action(clap::ArgAction::SetTrue)
                        .help(
                            "Input text is already morse encoded",
                        ),
                ),
        )
        .subcommand(
            Command::new("receive")
                .about(
                    "Receive morse code from desktop audio monitor, a specific audio device, an audio file, or a simulated CW band.",
                )
                .arg(
                    Arg::new("morse")
                        .long("morse")
                        .action(clap::ArgAction::SetTrue)
                        .help(
                            "Output text in morse code",
                        ),
                )
                .arg(
                    Arg::new("threshold")
                        .short('t')
                        .long("threshold")
                        .value_parser(|v: &str| {
                            v.parse::<f32>()
                                .map_err(|_| String::from("Threshold must be a valid floating-point number"))
                                .and_then(|val| {
                                    if (0.0..=1.0).contains(&val) {
                                        Ok(val)
                                    } else {
                                        Err(String::from("Threshold must be between 0.0 and 1.0"))
                                    }
                                })
                        })
                        .help(
                            "Minimal signal value threshold [0.0..1.0] (--legacy-decoder only)",
                        ),
                )
                .arg(
                    Arg::new("bandwidth")
                        .short('W')
                        .long("bandwidth")
                        .value_parser(|v: &str| {
                            v.parse::<f32>()
                                .map_err(|_| String::from("Bandwidth must be a valid floating-point number"))
                                .and_then(|val| {
                                    if (0.0..=1000.0).contains(&val) {
                                        Ok(val)
                                    } else {
                                        Err(String::from("Bandwidth must be between 0.0Hz and 1000.0Hz"))
                                    }
                                })
                        })
                        .help(
                            "Bandpass filter frequency in Hz (--legacy-decoder only)",
                        ),
                )
                .arg(
                    Arg::new("listen")
                        .long("listen")
                        .help("Use PipeWire to receive morse code from default system audio monitor")
                        .action(clap::ArgAction::SetTrue)
                        .conflicts_with_all(["device", "file", "sim"]),
                )
                .arg(
                    Arg::new("file")
                        .short('f')
                        .long("file")
                        .help("Receive morse code from an audio file")
                        .conflicts_with_all(["device", "listen", "sim"]),
                )
                .arg(
                    Arg::new("device")
                        .short('d')
                        .long("device")
                        .help("Receive morse code from an audio device")
                        .conflicts_with_all(["file", "listen", "stdin", "sim"]),
                )
                .arg(
                    Arg::new("stdin")
                        .long("stdin")
                        .help("Receive morse code from standard input (raw PCM or RIFF/WAV)")
                        .action(clap::ArgAction::SetTrue)
                        .conflicts_with_all(["device", "listen", "sim"]),
                )
                .arg(
                    Arg::new("sim")
                        .long("sim")
                        .help("Simulate a live CW radio band instead of capturing from an audio device or file")
                        .action(clap::ArgAction::SetTrue)
                        .conflicts_with_all(["listen", "file", "device", "stdin"]),
                )
                .arg(
                    Arg::new("sim-preset")
                        .long("sim-preset")
                        .value_name("PRESET")
                        .value_parser(clap::builder::PossibleValuesParser::new([
                            "quiet", "normal", "busy", "dx",
                        ]))
                        .default_value("quiet")
                        .help("Simulated CW band preset: quiet, normal, busy, or dx"),
                )
                .arg(
                    Arg::new("sim-seed")
                        .long("sim-seed")
                        .value_name("SEED")
                        .value_parser(value_parser!(u64))
                        .help("Deterministic PRNG seed for --sim (omit for a time-derived seed)"),
                )
                .arg(
                    Arg::new("sim-duration")
                        .long("sim-duration")
                        .value_name("SEC")
                        .value_parser(|v: &str| {
                            v.parse::<f32>()
                                .map_err(|_| String::from("Duration must be a valid floating-point number"))
                                .and_then(|val| {
                                    if val.is_finite() && val > 0.0 {
                                        Ok(val)
                                    } else {
                                        Err(String::from("Duration must be greater than 0.0 seconds"))
                                    }
                                })
                        })
                        .help("Duration in seconds for --sim (runs faster than real-time unless --sound is set)"),
                )
                .arg(
                    Arg::new("sim-no-noise")
                        .long("sim-no-noise")
                        .action(clap::ArgAction::SetTrue)
                        .help("Disable the simulated receiver noise floor and QRN static"),
                )
                .arg(
                    Arg::new("stdin-format")
                        .long("stdin-format")
                        .value_name("FORMAT")
                        .value_parser(["auto", "wav", "s16le", "f32le"])
                        .default_value("auto")
                        .help("Standard input format: auto (detect WAV), wav, s16le or f32le raw PCM"),
                )
                .arg(
                    Arg::new("stdin-rate")
                        .long("stdin-rate")
                        .value_name("HZ")
                        .value_parser(value_parser!(u32))
                        .default_value("48000")
                        .help("Sample rate in Hz for raw PCM on standard input"),
                )
                .arg(
                    Arg::new("stdin-channels")
                        .long("stdin-channels")
                        .value_name("N")
                        .value_parser(value_parser!(u16))
                        .default_value("1")
                        .help("Channel count for raw PCM on standard input"),
                )
                .arg(
                    Arg::new("json")
                        .long("json")
                        .help("Output one JSON object per line (NDJSON) with RST signal reports")
                        .action(clap::ArgAction::SetTrue),
                )
                .arg(
                    Arg::new("min-confidence")
                        .long("min-confidence")
                        .value_name("0.0..1.0")
                        .value_parser(value_parser!(f32))
                        .default_value("0.35")
                        .help("CTC confidence gate: drop tokens below this probability (0.0 disables)"),
                )
                .arg(
                    Arg::new("min-snr-db")
                        .long("min-snr-db")
                        .value_name("DB")
                        .value_parser(value_parser!(f32))
                        .default_value("4.0")
                        .help("Quiet-window spectral-peakedness threshold in dB; skip the neural net below it (<= 0.0 disables)"),
                )
                .arg(
                    Arg::new("idle-timeout")
                        .long("idle-timeout")
                        .value_name("SEC")
                        .value_parser(value_parser!(f32))
                        .default_value("3.0")
                        .help("Audio-clock idle timeout in seconds before a transmission is considered ended"),
                )
                .arg(
                    Arg::new("no-preview")
                        .long("no-preview")
                        .help("Skip the intermediate preview forward passes (lower live CPU use)")
                        .action(clap::ArgAction::SetTrue),
                )
                .arg(
                    Arg::new("click-filter")
                        .long("click-filter")
                        .help("Apply a per-window tonal-gated +/-150 Hz carrier bandpass to suppress broadband key clicks")
                        .action(clap::ArgAction::SetTrue),
                ),
        )
        .subcommand(
            Command::new("serve")
                .about("Start a self-contained local web server hosting the Code-Smore web app")
                .arg(
                    Arg::new("port")
                        .short('p')
                        .long("port")
                        .value_name("PORT")
                        .value_parser(value_parser!(u16))
                        .help("TCP port to listen on (defaults to 8080, falling back to a free port if in use; 0 picks a free port)"),
                )
                .arg(
                    Arg::new("bind")
                        .long("bind")
                        .value_name("ADDR")
                        .value_parser(value_parser!(std::net::IpAddr))
                        .default_value("127.0.0.1")
                        .help("IP address to bind the web server to"),
                )
                .arg(
                    Arg::new("no-open")
                        .long("no-open")
                        .action(clap::ArgAction::SetTrue)
                        .help("Do not automatically open the web app in the default browser"),
                ),
        )
        .subcommand(
            Command::new("completions")
                .about(
                    "Generates shell completions
    script (tab completion)",
                )
                .hide(true)
                .arg(
                    Arg::new("shell")
                        .help("The shell to generate completions for")
                        .required(false)
                        .value_parser(["bash", "zsh", "fish"]),
                ),
        )
        .subcommand(
            Command::new("credits")
                .about(
                    "Prints license information for all dependencies",
                )
        )
}
