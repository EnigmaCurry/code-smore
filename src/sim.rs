//! Pure-Rust streaming CW (Morse code) radio band simulator.
//!
//! Synthesizes realistic multi-station amateur CW band audio with stateful
//! multi-turn QSOs, operator fist personalities, smooth raised-cosine keying
//! envelopes, QSB fading, subtle VFO drift, warm passband-shaped receiver
//! noise, and soft QRN static bursts.
//!
//! Self-contained and allocation-free on the per-sample path: compiles on all
//! targets (Linux, macOS, Windows, Android, and `wasm32-unknown-unknown`) with
//! zero extra crate dependencies.

use std::f32::consts::{PI, TAU};
use std::fmt::{self, Write as _};
use std::str::FromStr;

/// Non-zero default seed mixed when callers pass `seed == 0` ("SMORE_CW").
const DEFAULT_SEED: u64 = 0x534D_4F52_455F_4357;

/// Minimum supported sample rate in Hz (matches `ml_decoder::SR`).
const MIN_RATE: u32 = 3200;

/// Lower and upper bounds for simulated CW carrier tones (comfortably inside
/// the 300–1200 Hz decoder and waterfall passband).
const TONE_MIN_HZ: f32 = 390.0;
const TONE_MAX_HZ: f32 = 1090.0;

/// Minimum frequency separation between stations in distinct QSO slots.
#[cfg(test)]
const NEIGHBOR_CLEARANCE_HZ: f32 = 130.0;

/// Band activity preset for [`BandSim`].
///
/// Defaults to [`SimPreset::Quiet`], a single QSO with two-lane pitch offset
/// that copies cleanly without pitch-lock engaged. Multi-signal presets
/// ([`SimPreset::Normal`], [`SimPreset::Busy`], [`SimPreset::Dx`]) place
/// simultaneous QSOs across the passband for practicing waterfall pitch-lock.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SimPreset {
    /// Single clean QSO (~550–700 Hz) with two-lane pitch offset, 16–22 WPM,
    /// +20..+26 dB SNR, gentle QSB (default).
    #[default]
    Quiet = 0,
    /// Two persistent long ragchew QSOs (four stations across lower 440–560 Hz
    /// and upper 840–960 Hz subbands) on steady pinned frequencies, 14–24 WPM.
    Normal = 1,
    /// Four active QSOs across 400–1080 Hz mixing ragchew, POTA, and contest.
    Busy = 2,
    /// Two weaker DX QSOs (+6..+15 dB SNR) with deeper QSB and slow VFO drift.
    Dx = 3,
}

impl SimPreset {
    /// Convert a numeric discriminant (`0..=3`) to a [`SimPreset`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Quiet),
            1 => Some(Self::Normal),
            2 => Some(Self::Busy),
            3 => Some(Self::Dx),
            _ => None,
        }
    }

    /// Parse a preset name (case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "quiet" => Some(Self::Quiet),
            "normal" => Some(Self::Normal),
            "busy" => Some(Self::Busy),
            "dx" => Some(Self::Dx),
            _ => None,
        }
    }

    /// Canonical lowercase name of this preset.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Normal => "normal",
            Self::Busy => "busy",
            Self::Dx => "dx",
        }
    }
}

impl fmt::Display for SimPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SimPreset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| {
            format!("unknown sim preset {s:?} (expected one of: quiet, normal, busy, dx)")
        })
    }
}

// --------------------------------------------------------------------------- //
// Deterministic self-contained PRNG (SplitMix64 + Xoshiro256**)
// --------------------------------------------------------------------------- //

#[derive(Clone, Debug)]
struct Rng {
    s: [u64; 4],
    spare_gauss: Option<f32>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut z = if seed == 0 { DEFAULT_SEED } else { seed };
        let mut next_splitmix = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        let mut s = [
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
        ];
        if s == [0; 4] {
            s[0] = DEFAULT_SEED;
        }
        Self {
            s,
            spare_gauss: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform `f32` in `[lo, hi)`.
    #[inline]
    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// Uniform `usize` in `[0, upper)`.
    #[inline]
    fn range_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (((self.next_u64() as u128) * (upper as u128)) >> 64) as usize
    }

    /// Returns `true` with probability `p`.
    #[inline]
    fn chance(&mut self, p: f32) -> bool {
        self.next_f32() < p
    }

    /// Pick a random element from a non-empty slice.
    #[inline]
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.range_usize(items.len())]
    }

    /// Standard normal `N(0, 1)` sample via Box-Muller (allocation-free).
    #[inline]
    fn next_gaussian(&mut self) -> f32 {
        if let Some(spare) = self.spare_gauss.take() {
            return spare;
        }
        let u1 = self.next_f32().max(1.0e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (TAU * u2).sin_cos();
        self.spare_gauss = Some(r * s);
        r * c
    }
}

// --------------------------------------------------------------------------- //
// Allocation-free Morse lookup & prosigns
// --------------------------------------------------------------------------- //

fn char_to_morse(ch: u8) -> Option<&'static str> {
    match ch.to_ascii_uppercase() {
        b'A' => Some(".-"),
        b'B' => Some("-..."),
        b'C' => Some("-.-."),
        b'D' => Some("-.."),
        b'E' => Some("."),
        b'F' => Some("..-."),
        b'G' => Some("--."),
        b'H' => Some("...."),
        b'I' => Some(".."),
        b'J' => Some(".---"),
        b'K' => Some("-.-"),
        b'L' => Some(".-.."),
        b'M' => Some("--"),
        b'N' => Some("-."),
        b'O' => Some("---"),
        b'P' => Some(".--."),
        b'Q' => Some("--.-"),
        b'R' => Some(".-."),
        b'S' => Some("..."),
        b'T' => Some("-"),
        b'U' => Some("..-"),
        b'V' => Some("...-"),
        b'W' => Some(".--"),
        b'X' => Some("-..-"),
        b'Y' => Some("-.--"),
        b'Z' => Some("--.."),
        b'0' => Some("-----"),
        b'1' => Some(".----"),
        b'2' => Some("..---"),
        b'3' => Some("...--"),
        b'4' => Some("....-"),
        b'5' => Some("....."),
        b'6' => Some("-...."),
        b'7' => Some("--..."),
        b'8' => Some("---.."),
        b'9' => Some("----."),
        b'.' => Some(".-.-.-"),
        b',' => Some("--..--"),
        b'?' => Some("..--.."),
        b'/' => Some("-..-."),
        b'-' => Some("-....-"),
        b'=' => Some("-...-"),
        b'+' => Some(".-.-."),
        _ => None,
    }
}

fn prosign_to_morse(tag: &str) -> Option<&'static str> {
    match tag {
        "BK" => Some("-...-.-"),
        "KN" => Some("-.--."),
        "SK" => Some("...-.-"),
        "AS" => Some(".-..."),
        "AR" => Some(".-.-."),
        "BT" => Some("-...-"),
        _ => None,
    }
}

// --------------------------------------------------------------------------- //
// Amateur radio operator & QSO content pools
// --------------------------------------------------------------------------- //

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Region {
    Us,
    Ca,
    Dx,
}

const CALLSIGNS: &[(&str, Region)] = &[
    // US callsigns (all call areas)
    ("W1AW", Region::Us),
    ("K1ZM", Region::Us),
    ("N1MM", Region::Us),
    ("AA1K", Region::Us),
    ("W2RE", Region::Us),
    ("K2LE", Region::Us),
    ("N2IC", Region::Us),
    ("KB2H", Region::Us),
    ("W3LPL", Region::Us),
    ("K3LR", Region::Us),
    ("N3QE", Region::Us),
    ("AA3B", Region::Us),
    ("W4RN", Region::Us),
    ("K4RO", Region::Us),
    ("N4AF", Region::Us),
    ("KU4B", Region::Us),
    ("W5ZN", Region::Us),
    ("K5TR", Region::Us),
    ("N5AW", Region::Us),
    ("AD5Q", Region::Us),
    ("W6YX", Region::Us),
    ("K6XX", Region::Us),
    ("N6TV", Region::Us),
    ("AI6O", Region::Us),
    ("W7RM", Region::Us),
    ("K7RL", Region::Us),
    ("N7DD", Region::Us),
    ("AI7XP", Region::Us),
    ("W8JI", Region::Us),
    ("K8GL", Region::Us),
    ("N8BJQ", Region::Us),
    ("AC8W", Region::Us),
    ("W9RE", Region::Us),
    ("K9CT", Region::Us),
    ("N9RV", Region::Us),
    ("WT9U", Region::Us),
    ("W0AIH", Region::Us),
    ("K0RF", Region::Us),
    ("N0AX", Region::Us),
    ("AC0W", Region::Us),
    ("WB4F", Region::Us),
    ("WA1B", Region::Us),
    ("KC1D", Region::Us),
    ("KD9Q", Region::Us),
    ("KJ7M", Region::Us),
    ("KN4T", Region::Us),
    ("AE5P", Region::Us),
    ("AB2E", Region::Us),
    // Canadian callsigns
    ("VE1OP", Region::Ca),
    ("VE2IM", Region::Ca),
    ("VE3EJ", Region::Ca),
    ("VA3DF", Region::Ca),
    ("VE4EA", Region::Ca),
    ("VE6WZ", Region::Ca),
    ("VE7CC", Region::Ca),
    ("VA7ST", Region::Ca),
    ("VY2ZM", Region::Ca),
    ("VO1MP", Region::Ca),
    // DX callsigns
    ("G3PJT", Region::Dx),
    ("G4BUE", Region::Dx),
    ("GM3WOJ", Region::Dx),
    ("EI5KF", Region::Dx),
    ("DL1NKS", Region::Dx),
    ("DL6KVA", Region::Dx),
    ("DK3WW", Region::Dx),
    ("F5IN", Region::Dx),
    ("F6HKA", Region::Dx),
    ("EA5RS", Region::Dx),
    ("EA8OM", Region::Dx),
    ("I2WIJ", Region::Dx),
    ("IK2YCW", Region::Dx),
    ("PA3AAV", Region::Dx),
    ("ON4UN", Region::Dx),
    ("SM5IMO", Region::Dx),
    ("OH2BH", Region::Dx),
    ("LA7MFA", Region::Dx),
    ("OZ2TF", Region::Dx),
    ("HB9FBM", Region::Dx),
    ("OE1TKW", Region::Dx),
    ("OK1RR", Region::Dx),
    ("SP2LNW", Region::Dx),
    ("JA1BPA", Region::Dx),
    ("JH1NBN", Region::Dx),
    ("JR2GRX", Region::Dx),
    ("VK2IA", Region::Dx),
    ("VK4SN", Region::Dx),
    ("ZL2AGY", Region::Dx),
    ("PY2NY", Region::Dx),
    ("LU1FAM", Region::Dx),
    ("XE1CT", Region::Dx),
];

const NAMES: &[&str] = &[
    "BOB", "DAVE", "TOM", "JIM", "MIKE", "BILL", "JOHN", "PAUL", "MARK", "RICK", "ED", "AL",
    "DAN", "JOE", "RAY", "SAM", "KEN", "RON", "DON", "GARY", "STEVE", "GREG", "JEFF", "MATT",
    "PETE", "STAN", "FRED", "HANS", "LARS", "OTTO", "ALEX", "NICK", "LUKE", "JACK", "CARL",
    "ERIC", "GLEN", "NEIL", "ROSS", "CLAY",
];

const US_QTHS: &[&str] = &[
    "ME", "NH", "VT", "MA", "CT", "NY", "PA", "VA", "NC", "GA", "FL", "TN", "OH", "MI", "WI",
    "IL", "MN", "IA", "MO", "TX", "CO", "NM", "AZ", "UT", "ID", "MT", "WA", "OR", "CA", "NV",
];

const CA_QTHS: &[&str] = &["ON", "QC", "BC", "AB", "NS", "NB", "MB", "SK", "NL", "PE"];

const DX_QTHS: &[&str] = &[
    "LONDON", "MUNICH", "BERLIN", "PARIS", "MADRID", "MILAN", "OSLO", "HELSINKI", "STOCKHOLM",
    "ZURICH", "VIENNA", "PRAGUE", "WARSAW", "DUBLIN", "TOKYO", "OSAKA", "SYDNEY", "AUCKLAND",
    "BRISBANE", "GLASGOW",
];

const RIGS: &[&str] = &[
    "IC7300", "IC705", "KX2", "KX3", "K3", "K4", "FT891", "FTDX10", "FT817", "TS590", "TS480",
    "QMX", "QCX", "FLEX6400",
];

const ANTENNAS: &[&str] = &[
    "DIPOLE", "EFHW", "VERT", "YAGI", "LOOP", "G5RV", "INV V", "HEXBEAM",
];

const POWERS: &[&str] = &["5W", "10W", "25W", "50W", "100W"];

const POTA_PARKS: &[&str] = &[
    "US-0042", "US-1054", "US-1234", "US-2198", "US-2744", "US-3810", "US-4567", "US-0812",
    "CA-0192", "CA-0415",
];

const GREETINGS: &[&str] = &["GM", "GA", "GE", "GD"];

const WX_CONDS: &[&str] = &[
    "SUNNY",
    "CLEAR",
    "CLOUDY",
    "OVERCAST",
    "BREEZY",
    "WINDY",
    "RAIN",
    "LIGHT RAIN",
    "COOL",
    "MILD",
    "WARM",
    "FAIR",
];

const US_TEMPS: &[&str] = &[
    "38F", "44F", "51F", "58F", "64F", "68F", "72F", "76F", "81F",
];

const METRIC_TEMPS: &[&str] = &[
    "4C", "8C", "12C", "16C", "19C", "22C", "25C",
];

const US_ANT_HEIGHTS: &[&str] = &["25FT", "30FT", "35FT", "40FT", "45FT", "50FT", "60FT"];

const METRIC_ANT_HEIGHTS: &[&str] = &["8M", "10M", "12M", "15M", "18M"];

const PADDLE_KEYS: &[&str] = &[
    "BENCHER PADDLE",
    "BEGALI PADDLE",
    "IAMBIC PADDLE",
    "KENT PADDLE",
    "N3ZN PADDLE",
];

const BUG_KEYS: &[&str] = &[
    "VIBROPLEX BUG",
    "SPEEDX BUG",
    "ORIG BUG",
    "BLUE RACER BUG",
];

const STRAIGHT_KEYS: &[&str] = &[
    "J38 KEY",
    "NYE VIKING KEY",
    "KENT STRAIGHT KEY",
    "HOMEBREW KEY",
    "ARMY KEY",
];

const SIDESWIPER_KEYS: &[&str] = &[
    "COOTIE KEY",
    "SIDESWIPER",
    "HOMEBREW COOTIE",
    "DUAL LEVER COOTIE",
];

const BAND_CONDS: &[&str] = &[
    "BAND VY QUIET",
    "FB CONDX HR",
    "LIGHT QSB HR",
    "GOOD PROP TDA",
    "LOW NOISE HR",
    "BAND WIDE OPEN",
    "SIGS STRONG TDA",
    "ZERO QRM HR",
];

const RX_NOTES: &[&str] = &[
    "CPY U 100 PCT",
    "ARMCHAIR CPY",
    "LOUD ES CLEAR",
    "CLEAN SIG HR",
    "SOLID CPY HR",
    "FB SIG IN CANS",
    "EASY CPY HR",
    "PRINTING SOLID",
];

const HOBBY_NOTES: &[&str] = &[
    "BUILT QRP TX LAST WINTER",
    "ENJOY POTA ON WEEKENDS",
    "LOVE HOMEBREW CW RIGS",
    "WORKING ON WAS CW",
    "PRACTICING HEAD CPY",
    "TESTING NEW WIRE ANT",
    "RETIRED EE TINKERING",
    "COFFEE ES CW IS BEST",
    "COLLECTING VINTAGE KEYS",
    "RUNNING OFF SOLAR BATT",
    "SHACK IN BACKYARD",
    "PLANNING FIELD DAY",
];

const CLOSING_NOTES: &[&str] = &[
    "TIME FOR MORE COFFEE",
    "NEED TO WALK THE DOG",
    "DINNER BELL RINGING",
    "GOTTA QRT FOR CHORES",
    "NICE WX FOR A WALK",
    "BACK TO THE BENCH SOON",
    "MUST QRT SHORTLY",
    "TIME TO FEED THE CAT",
];

// --------------------------------------------------------------------------- //
// Operator fist personalities & streaming keyer
// --------------------------------------------------------------------------- //

#[derive(Copy, Clone, Debug)]
enum Fist {
    Paddle,
    Bug,
    Straight,
    Sideswiper,
}

impl Fist {
    fn random(rng: &mut Rng) -> Self {
        match rng.range_usize(10) {
            0..=4 => Self::Paddle,
            5..=6 => Self::Bug,
            7..=8 => Self::Straight,
            _ => Self::Sideswiper,
        }
    }

    #[inline]
    fn dit_ratio(self) -> f32 {
        match self {
            Self::Paddle => 1.0,
            Self::Bug => 0.94,
            Self::Straight => 1.0,
            Self::Sideswiper => 1.02,
        }
    }

    #[inline]
    fn dah_ratio(self) -> f32 {
        match self {
            Self::Paddle => 3.0,
            Self::Bug => 3.05,
            Self::Straight => 3.15,
            Self::Sideswiper => 3.08,
        }
    }

    #[inline]
    fn intra_gap_ratio(self) -> f32 {
        match self {
            Self::Paddle => 1.0,
            Self::Bug => 0.96,
            Self::Straight => 1.02,
            Self::Sideswiper => 1.0,
        }
    }

    #[inline]
    fn char_gap_ratio(self) -> f32 {
        match self {
            Self::Paddle => 3.0,
            Self::Bug => 3.05,
            Self::Straight => 3.12,
            Self::Sideswiper => 3.05,
        }
    }

    #[inline]
    fn word_gap_ratio(self) -> f32 {
        match self {
            Self::Paddle => 7.0,
            Self::Bug => 7.0,
            Self::Straight => 7.2,
            Self::Sideswiper => 7.0,
        }
    }

    #[inline]
    fn jitter(self) -> f32 {
        match self {
            Self::Paddle => 0.0,
            Self::Bug => 0.02,
            Self::Straight => 0.045,
            Self::Sideswiper => 0.025,
        }
    }

    #[inline]
    fn ramp_s(self) -> f32 {
        match self {
            Self::Paddle => 0.005,
            Self::Bug => 0.0055,
            Self::Straight => 0.006,
            Self::Sideswiper => 0.0075,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum KeyPhase {
    Mark,
    Gap,
    Done,
}

#[derive(Clone, Debug)]
struct Keyer {
    text: String,
    text_pos: usize,
    current_code: &'static str,
    elem_pos: usize,
    phase: KeyPhase,
    remaining: usize,
    mark_total: usize,
    mark_elapsed: usize,
    ramp_samples: usize,
    dit_samples: f32,
    fist: Fist,
    /// True once at least one character has been keyed in the current message.
    started_word: bool,
    /// Pending word gap before the next character.
    pending_word_gap: bool,
}

impl Keyer {
    fn new() -> Self {
        Self {
            text: String::with_capacity(160),
            text_pos: 0,
            current_code: "",
            elem_pos: 0,
            phase: KeyPhase::Done,
            remaining: 0,
            mark_total: 0,
            mark_elapsed: 0,
            ramp_samples: 1,
            dit_samples: 960.0,
            fist: Fist::Paddle,
            started_word: false,
            pending_word_gap: false,
        }
    }

    fn start_pause(&mut self, samples: usize) {
        self.text.clear();
        self.text_pos = 0;
        self.current_code = "";
        self.elem_pos = 0;
        self.started_word = false;
        self.pending_word_gap = false;
        if samples == 0 {
            self.phase = KeyPhase::Done;
            self.remaining = 0;
        } else {
            self.phase = KeyPhase::Gap;
            self.remaining = samples;
        }
    }

    fn start_message(&mut self, rate: f32, wpm: f32, fist: Fist, rng: &mut Rng) {
        self.text_pos = 0;
        self.current_code = "";
        self.elem_pos = 0;
        self.dit_samples = (1.2 / wpm.max(5.0)) * rate;
        self.fist = fist;
        self.ramp_samples = ((fist.ramp_s() * rate).round() as usize).max(1);
        self.started_word = false;
        self.pending_word_gap = false;
        self.phase = KeyPhase::Gap;
        self.remaining = 0;
        self.advance(rng);
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.phase == KeyPhase::Done
    }

    #[inline]
    fn next_envelope(&mut self, rng: &mut Rng) -> f32 {
        loop {
            match self.phase {
                KeyPhase::Done => return 0.0,
                KeyPhase::Gap => {
                    if self.remaining > 0 {
                        self.remaining -= 1;
                        return 0.0;
                    }
                    self.advance(rng);
                }
                KeyPhase::Mark => {
                    if self.mark_elapsed < self.mark_total {
                        let i = self.mark_elapsed;
                        let total = self.mark_total;
                        let r = self.ramp_samples.min(total / 3).max(1);
                        self.mark_elapsed += 1;
                        let env = if i < r {
                            let t = (i as f32 + 0.5) / r as f32;
                            0.5 - 0.5 * (PI * t).cos()
                        } else if i >= total - r {
                            let rem = total - 1 - i;
                            let t = (rem as f32 + 0.5) / r as f32;
                            0.5 - 0.5 * (PI * t).cos()
                        } else {
                            1.0
                        };
                        return env;
                    }
                    self.advance(rng);
                }
            }
        }
    }

    fn jittered_samples(&self, units: f32, rng: &mut Rng) -> usize {
        let j = self.fist.jitter();
        let scale = if j > 0.0 {
            1.0 + rng.range_f32(-j, j)
        } else {
            1.0
        };
        ((self.dit_samples * units * scale).round() as usize).max(1)
    }

    fn advance(&mut self, rng: &mut Rng) {
        // If we just finished a mark and more elements remain in this character,
        // emit an intra-character gap.
        if self.phase == KeyPhase::Mark {
            if self.elem_pos < self.current_code.len() {
                self.phase = KeyPhase::Gap;
                self.remaining = self.jittered_samples(self.fist.intra_gap_ratio(), rng);
                return;
            }
            // Otherwise we finished the character; clear current_code and see
            // what follows in `self.text`.
            self.current_code = "";
            self.elem_pos = 0;
        }

        // If we are inside an active character/prosign, start its next element.
        if self.elem_pos < self.current_code.len() {
            let elem = self.current_code.as_bytes()[self.elem_pos];
            self.elem_pos += 1;
            let units = if elem == b'-' {
                self.fist.dah_ratio()
            } else {
                self.fist.dit_ratio()
            };
            self.mark_total = self.jittered_samples(units, rng);
            self.mark_elapsed = 0;
            self.phase = KeyPhase::Mark;
            return;
        }

        // Parse the next character or `<PROSIGN>` from `self.text`.
        let bytes = self.text.as_bytes();
        while self.text_pos < bytes.len() {
            let b = bytes[self.text_pos];
            if b == b' ' || b == b'\t' || b == b'\n' {
                if self.started_word {
                    self.pending_word_gap = true;
                }
                self.text_pos += 1;
                continue;
            }

            let code = if b == b'<' {
                if let Some(rel_end) = bytes[self.text_pos + 1..].iter().position(|&c| c == b'>') {
                    let tag = &self.text[self.text_pos + 1..self.text_pos + 1 + rel_end];
                    self.text_pos += rel_end + 2;
                    prosign_to_morse(tag)
                } else {
                    self.text_pos += 1;
                    None
                }
            } else {
                self.text_pos += 1;
                char_to_morse(b)
            };

            let Some(code) = code else {
                continue;
            };

            // Queue character or word spacing before this symbol if we already
            // keyed something in this transmission.
            let need_gap = if self.pending_word_gap {
                self.pending_word_gap = false;
                Some(self.fist.word_gap_ratio())
            } else if self.started_word {
                Some(self.fist.char_gap_ratio())
            } else {
                None
            };

            self.started_word = true;
            self.current_code = code;
            self.elem_pos = 0;

            if let Some(gap_units) = need_gap {
                self.phase = KeyPhase::Gap;
                self.remaining = self.jittered_samples(gap_units, rng);
            } else {
                let elem = self.current_code.as_bytes()[0];
                self.elem_pos = 1;
                let units = if elem == b'-' {
                    self.fist.dah_ratio()
                } else {
                    self.fist.dit_ratio()
                };
                self.mark_total = self.jittered_samples(units, rng);
                self.mark_elapsed = 0;
                self.phase = KeyPhase::Mark;
            }
            return;
        }

        // End of message.
        self.phase = KeyPhase::Done;
        self.remaining = 0;
    }
}

// --------------------------------------------------------------------------- //
// Station & stateful QSO slot
// --------------------------------------------------------------------------- //

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum QsoStyle {
    Ragchew,
    Pota,
    Contest,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum QsoStage {
    InitialDelay,
    Cq,
    PauseBeforeAnswer,
    Answer,
    PauseBeforeExchangeA,
    ExchangeA,
    PauseBeforeExchangeB,
    ExchangeB,
    PauseBeforeChat,
    Chat,
    PauseBeforeSignOffA,
    SignOffA,
    PauseBeforeSignOffB,
    SignOffB,
    Cooldown,
}

#[derive(Copy, Clone, Debug)]
struct RagchewMeta {
    wx: &'static str,
    temp: &'static str,
    ant_height: &'static str,
    key: &'static str,
    years: u8,
    band_cond: &'static str,
    rx_note: &'static str,
    hobby_note: &'static str,
    closing_note: &'static str,
}

impl RagchewMeta {
    const DEFAULT: Self = Self {
        wx: "CLEAR",
        temp: "68F",
        ant_height: "35FT",
        key: "IAMBIC PADDLE",
        years: 15,
        band_cond: "FB CONDX HR",
        rx_note: "SOLID CPY HR",
        hobby_note: "LOVE HOMEBREW CW RIGS",
        closing_note: "TIME FOR MORE COFFEE",
    };

    fn random(rng: &mut Rng, region: Region, fist: Fist) -> Self {
        let (temp, ant_height) = match region {
            Region::Us => (*rng.pick(US_TEMPS), *rng.pick(US_ANT_HEIGHTS)),
            Region::Ca | Region::Dx => (*rng.pick(METRIC_TEMPS), *rng.pick(METRIC_ANT_HEIGHTS)),
        };
        let key = match fist {
            Fist::Paddle => *rng.pick(PADDLE_KEYS),
            Fist::Bug => *rng.pick(BUG_KEYS),
            Fist::Straight => *rng.pick(STRAIGHT_KEYS),
            Fist::Sideswiper => *rng.pick(SIDESWIPER_KEYS),
        };
        Self {
            wx: rng.pick(WX_CONDS),
            temp,
            ant_height,
            key,
            years: (rng.range_usize(42) + 3) as u8,
            band_cond: rng.pick(BAND_CONDS),
            rx_note: rng.pick(RX_NOTES),
            hobby_note: rng.pick(HOBBY_NOTES),
            closing_note: rng.pick(CLOSING_NOTES),
        }
    }
}

#[derive(Clone, Debug)]
struct Station {
    call: String,
    name: &'static str,
    qth: &'static str,
    rig: &'static str,
    ant: &'static str,
    pwr: &'static str,
    rst: &'static str,
    ragchew: RagchewMeta,
    wpm: f32,
    fist: Fist,
    base_hz: f32,
    amp: f32,
    phase: f64,
    qsb_phase: f64,
    qsb_rate_hz: f32,
    qsb_depth: f32,
    drift_phase: f64,
    drift_rate_hz: f32,
    drift_hz: f32,
}

impl Station {
    fn sample_carrier(&mut self, env: f32, inv_rate: f64) -> f32 {
        // Advance QSB and VFO drift continuously even when key is up so fading
        // evolves naturally across pauses and characters.
        self.qsb_phase += (TAU as f64) * (self.qsb_rate_hz as f64) * inv_rate;
        if self.qsb_phase >= TAU as f64 {
            self.qsb_phase -= TAU as f64;
        }
        let drift = if self.drift_hz > 0.0 {
            self.drift_phase += (TAU as f64) * (self.drift_rate_hz as f64) * inv_rate;
            if self.drift_phase >= TAU as f64 {
                self.drift_phase -= TAU as f64;
            }
            self.drift_hz * (self.drift_phase.sin() as f32)
        } else {
            0.0
        };

        let hz = (self.base_hz + drift).clamp(TONE_MIN_HZ, TONE_MAX_HZ);
        self.phase += (TAU as f64) * (hz as f64) * inv_rate;
        if self.phase >= TAU as f64 {
            self.phase -= TAU as f64;
        }

        if env <= 0.0 {
            return 0.0;
        }
        // Smooth QSB amplitude envelope: 1.0 at crest, (1.0 - qsb_depth) at trough.
        let qsb = 1.0 - 0.5 * self.qsb_depth * (1.0 - self.qsb_phase.cos() as f32);
        self.amp * qsb * env * (self.phase.sin() as f32)
    }
}

#[derive(Clone, Debug)]
struct QsoSlot {
    band_lo_hz: f32,
    band_hi_hz: f32,
    style: QsoStyle,
    greeting: &'static str,
    park: &'static str,
    serial: u16,
    cq_retries: u8,
    chat_turn: u8,
    chat_turns: u8,
    op_a: Station,
    op_b: Station,
    /// `false` = Op A transmitting, `true` = Op B transmitting.
    active_b: bool,
    stage: QsoStage,
    keyer: Keyer,
}

impl QsoSlot {
    #[cfg(test)]
    fn active_frequencies(&self) -> (f32, f32) {
        (self.op_a.base_hz, self.op_b.base_hz)
    }

    fn format_stage_text(&mut self) {
        self.keyer.text.clear();
        let a = &self.op_a;
        let b = &self.op_b;
        match self.stage {
            QsoStage::Cq => match self.style {
                QsoStyle::Ragchew => {
                    let _ = write!(self.keyer.text, "CQ CQ DE {} {} K", a.call, a.call);
                }
                QsoStyle::Pota => {
                    let _ = write!(self.keyer.text, "CQ POTA DE {} {} K", a.call, a.call);
                }
                QsoStyle::Contest => {
                    let _ = write!(self.keyer.text, "CQ TEST DE {} {} K", a.call, a.call);
                }
            },
            QsoStage::Answer => match self.style {
                QsoStyle::Contest => {
                    let _ = write!(self.keyer.text, "{} DE {} {} <KN>", a.call, b.call, b.call);
                }
                QsoStyle::Ragchew | QsoStyle::Pota => {
                    let _ = write!(self.keyer.text, "{} DE {} {} <KN>", a.call, b.call, b.call);
                }
            },
            QsoStage::ExchangeA => match self.style {
                QsoStyle::Ragchew => {
                    let _ = write!(
                        self.keyer.text,
                        "{} DE {} {} TU UR RST {} {} NAME {} QTH {} <BK>",
                        b.call, a.call, self.greeting, a.rst, a.rst, a.name, a.qth
                    );
                }
                QsoStyle::Pota => {
                    let _ = write!(
                        self.keyer.text,
                        "{} DE {} TU UR RST {} QTH {} {} <BK>",
                        b.call, a.call, a.rst, a.qth, self.park
                    );
                }
                QsoStyle::Contest => {
                    let _ = write!(
                        self.keyer.text,
                        "{} DE {} 599 {:03} {} <BK>",
                        b.call, a.call, self.serial, a.qth
                    );
                }
            },
            QsoStage::ExchangeB => match self.style {
                QsoStyle::Ragchew => {
                    if self.serial & 1 == 0 {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} FB {} UR RST {} NAME {} QTH {} RIG {} {} <BK>",
                            a.call, b.call, a.name, b.rst, b.name, b.qth, b.rig, b.pwr
                        );
                    } else {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} FB {} UR RST {} NAME {} QTH {} RIG {} ANT {} {} <BK>",
                            a.call, b.call, a.name, b.rst, b.name, b.qth, b.rig, b.ant, b.pwr
                        );
                    }
                }
                QsoStyle::Pota => {
                    let _ = write!(
                        self.keyer.text,
                        "R {} DE {} TU UR RST {} QTH {} 73 <BK>",
                        a.call, b.call, b.rst, b.qth
                    );
                }
                QsoStyle::Contest => {
                    let _ = write!(
                        self.keyer.text,
                        "R {} DE {} TU 599 {} <BK>",
                        a.call, b.call, b.qth
                    );
                }
            },
            QsoStage::Chat => {
                let template_idx = if self.chat_turn + 2 == self.chat_turns {
                    14
                } else if self.chat_turn + 1 == self.chat_turns {
                    15
                } else {
                    self.chat_turn % 14
                };
                match template_idx {
                    0 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} FB {} <BT> RIG {} {} ANT {} UP {} <BK>",
                            b.call, a.call, b.name, a.rig, a.pwr, a.ant, a.ragchew.ant_height
                        );
                    }
                    1 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} {} <BT> WX {} {} HW WX? <BK>",
                            a.call, b.call, b.ragchew.rx_note, b.ragchew.wx, b.ragchew.temp
                        );
                    }
                    2 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} WX HR {} {} <BT> {} <KN>",
                            b.call, a.call, a.ragchew.wx, a.ragchew.temp, a.ragchew.band_cond
                        );
                    }
                    3 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} {} <BT> KEY HR {} HW U? <BK>",
                            a.call, b.call, b.ragchew.band_cond, b.ragchew.key
                        );
                    }
                    4 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} FB FIST <BT> USING {} <BT> HAM {} YRS <BK>",
                            b.call, a.call, a.ragchew.key, a.ragchew.years
                        );
                    }
                    5 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} VY FB {} <BT> HAM {} YRS <BT> {} <KN>",
                            a.call, b.call, a.name, b.ragchew.years, b.ragchew.hobby_note
                        );
                    }
                    6 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} FB {} <BT> {} <BT> LOVE CW <BK>",
                            b.call, a.call, b.name, a.ragchew.hobby_note
                        );
                    }
                    7 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} {} FM {} FB TDA <BT> {} <BK>",
                            a.call, b.call, b.pwr, b.qth, b.ragchew.rx_note
                        );
                    }
                    8 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} GOOD PATH {} TO {} <BT> {} <KN>",
                            b.call, a.call, b.qth, a.qth, a.ragchew.rx_note
                        );
                    }
                    9 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} {} UP {} WRKG FB <BT> U ON 40M MUCH? <BK>",
                            a.call, b.call, b.ant, b.ragchew.ant_height
                        );
                    }
                    10 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} YES 40M ES 20M CW HR <BT> {} FB ON BOTH <BK>",
                            b.call, a.call, a.ant
                        );
                    }
                    11 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} SOLID CPY {} <BT> QSL LOTW <BT> FB CHAT <KN>",
                            a.call, b.call, a.name
                        );
                    }
                    12 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} TNX LOTW <BT> {} AT {} <BT> {} HR <BK>",
                            b.call, a.call, a.rig, a.pwr, a.ragchew.wx
                        );
                    }
                    13 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} FB {} <BT> NICE SIGNAL INTO {} <BK>",
                            a.call, b.call, a.name, b.qth
                        );
                    }
                    14 => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} {} <BT> GREAT CHAT {} <KN>",
                            b.call, a.call, a.ragchew.closing_note, b.name
                        );
                    }
                    _ => {
                        let _ = write!(
                            self.keyer.text,
                            "R {} DE {} {} <BT> TNX RAGCHEW HPE CUAGN <BK>",
                            a.call, b.call, b.ragchew.closing_note
                        );
                    }
                }
            }
            QsoStage::SignOffA => match self.style {
                QsoStyle::Ragchew => {
                    let _ = write!(self.keyer.text, "{} DE {} TNX QSO 73 <SK>", b.call, a.call);
                }
                QsoStyle::Pota | QsoStyle::Contest => {
                    let _ = write!(self.keyer.text, "{} DE {} TU 73 <SK>", b.call, a.call);
                }
            },
            QsoStage::SignOffB => {
                let _ = write!(self.keyer.text, "{} DE {} TU 73 <SK>", a.call, b.call);
            }
            _ => {}
        }
    }

    fn start_current_stage(&mut self, rate: f32, rng: &mut Rng) {
        match self.stage {
            QsoStage::Cq | QsoStage::ExchangeA | QsoStage::SignOffA => {
                self.active_b = false;
                self.format_stage_text();
                let wpm = self.op_a.wpm;
                let fist = self.op_a.fist;
                self.keyer.start_message(rate, wpm, fist, rng);
            }
            QsoStage::Answer | QsoStage::ExchangeB | QsoStage::SignOffB => {
                self.active_b = true;
                self.format_stage_text();
                let wpm = self.op_b.wpm;
                let fist = self.op_b.fist;
                self.keyer.start_message(rate, wpm, fist, rng);
            }
            QsoStage::Chat => {
                self.active_b = (self.chat_turn & 1) == 1;
                self.format_stage_text();
                let (wpm, fist) = if self.active_b {
                    (self.op_b.wpm, self.op_b.fist)
                } else {
                    (self.op_a.wpm, self.op_a.fist)
                };
                self.keyer.start_message(rate, wpm, fist, rng);
            }
            QsoStage::PauseBeforeAnswer => {
                let sec = rng.range_f32(0.8, 1.6);
                self.keyer.start_pause((sec * rate).round() as usize);
            }
            QsoStage::PauseBeforeExchangeA
            | QsoStage::PauseBeforeExchangeB
            | QsoStage::PauseBeforeChat
            | QsoStage::PauseBeforeSignOffA => {
                let sec = rng.range_f32(0.7, 1.4);
                self.keyer.start_pause((sec * rate).round() as usize);
            }
            QsoStage::PauseBeforeSignOffB => {
                let sec = rng.range_f32(0.6, 1.1);
                self.keyer.start_pause((sec * rate).round() as usize);
            }
            QsoStage::Cooldown => {
                let sec = rng.range_f32(2.0, 4.5);
                self.keyer.start_pause((sec * rate).round() as usize);
            }
            QsoStage::InitialDelay => {}
        }
    }
}

// --------------------------------------------------------------------------- //
// Elliptic DSP CW IF bandpass receiver noise & soft QRN
// --------------------------------------------------------------------------- //

/// Normalized analog LP elliptic prototype (`order = 6`, `rp = 0.25 dB`,
/// `rs = 68.0 dB`): unique upper-half-plane complex poles `(re, im)`.
const PROTO_POLES: [(f64, f64); 3] = [
    (-0.3848514547052489, 0.3184824748636947),
    (-0.2347904408949975, 0.8039877084152295),
    (-0.0722252116955753, 1.023374078772593),
];

/// Unique positive imaginary transmission zeros `(0.0, wz)`.
const PROTO_ZEROS_IM: [f64; 3] = [
    1.6878042930059212,
    2.1987293135076145,
    5.714285646380338,
];

/// Analog LP DC gain `= 10^(-rp / 20)`.
const PROTO_DC_GAIN: f64 = 0.9716279515771061;

/// Minimal allocation-free complex `f64` helper for prototype synthesis.
#[derive(Copy, Clone, Debug)]
struct C64(f64, f64);

impl C64 {
    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }

    #[inline]
    fn scale(self, k: f64) -> Self {
        Self(self.0 * k, self.1 * k)
    }

    #[inline]
    fn conj(self) -> Self {
        Self(self.0, -self.1)
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }

    #[inline]
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }

    #[inline]
    fn sqrt(self) -> Self {
        let r = self.abs();
        let re = ((r + self.0).max(0.0) * 0.5).sqrt();
        let im = ((r - self.0).max(0.0) * 0.5).sqrt().copysign(self.1);
        Self(re, im)
    }
}

#[derive(Copy, Clone, Debug)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    const UNITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
        z1: 0.0,
        z2: 0.0,
    };

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Synthesize a 6-biquad digital Elliptic bandpass filter (`n = 6`,
/// `rp = 0.25 dB`, `rs = 68 dB`) via exact pre-warped LP-to-BP mapping and
/// bilinear transform, using zero heap allocations.
fn design_ellip_bp6(fl_hz: f64, fh_hz: f64, fs_hz: f64) -> [Biquad; 6] {
    let fh_cap = (fs_hz * 0.44).max(fl_hz + 100.0);
    let fh = fh_hz.min(fh_cap).min(fs_hz * 0.49);
    let fl = fl_hz.min(fh - 50.0).max(20.0);

    let wl = (std::f64::consts::PI * fl / fs_hz).tan();
    let wh = (std::f64::consts::PI * fh / fs_hz).tan();
    let bw = wh - wl;
    let w0_sq = wl * wh;

    let bil = |s: C64| C64(1.0 + s.0, s.1).div(C64(1.0 - s.0, -s.1));

    // Map each complex LP pole pair to two conjugate BP pole pairs.
    let mut z_poles = [C64(0.0, 0.0); 6];
    for (i, &(pr, pi)) in PROTO_POLES.iter().enumerate() {
        let b = C64(pr * bw, pi * bw);
        let disc = b.mul(b).sub(C64(4.0 * w0_sq, 0.0)).sqrt();
        let s1 = b.add(disc).scale(0.5);
        let s2 = b.sub(disc).scale(0.5);
        let p1 = if s1.1 >= 0.0 { s1 } else { s1.conj() };
        let p2 = if s2.1 >= 0.0 { s2 } else { s2.conj() };
        z_poles[2 * i] = bil(p1);
        z_poles[2 * i + 1] = bil(p2);
    }
    // Order lower-Q poles first and highest-Q poles last for dynamic range.
    z_poles.sort_by(|a, b| a.norm_sq().total_cmp(&b.norm_sq()));

    // Map each imaginary LP transmission zero pair to two BP zero pairs.
    let mut z_zeros = [C64(0.0, 0.0); 6];
    for (i, &wz) in PROTO_ZEROS_IM.iter().enumerate() {
        let t = wz * bw;
        let rad = (t * t + 4.0 * w0_sq).sqrt();
        let w_hi = 0.5 * (rad + t);
        let w_lo = 0.5 * (rad - t);
        z_zeros[2 * i] = bil(C64(0.0, w_hi));
        z_zeros[2 * i + 1] = bil(C64(0.0, w_lo));
    }

    // Pair each pole with its nearest unused transmission zero and normalize
    // section gain at the pre-warped geometric center frequency.
    let mut used = [false; 6];
    let mut stages = [Biquad::UNITY; 6];
    let w_c = 2.0 * w0_sq.sqrt().atan();
    let (sin_wc, cos_wc) = w_c.sin_cos();
    let inv_ejw = C64(cos_wc, -sin_wc);
    let inv_ej2w = inv_ejw.mul(inv_ejw);
    let target_sec = PROTO_DC_GAIN.powf(1.0 / 6.0);

    for (stage_idx, &zp) in z_poles.iter().enumerate() {
        let mut best_i = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, &zz) in z_zeros.iter().enumerate() {
            if !used[i] {
                let d = zz.sub(zp).norm_sq();
                if d < best_d {
                    best_d = d;
                    best_i = i;
                }
            }
        }
        used[best_i] = true;
        let zz = z_zeros[best_i];

        let a1 = -2.0 * zp.0;
        let a2 = zp.norm_sq();
        let b0 = 1.0;
        let b1 = -2.0 * zz.0;
        let b2 = zz.norm_sq();

        let num = C64(b0, 0.0)
            .add(inv_ejw.scale(b1))
            .add(inv_ej2w.scale(b2));
        let den = C64(1.0, 0.0)
            .add(inv_ejw.scale(a1))
            .add(inv_ej2w.scale(a2));
        let scale = target_sec / num.div(den).abs();

        stages[stage_idx] = Biquad {
            b0: b0 * scale,
            b1: b1 * scale,
            b2: b2 * scale,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        };
    }

    stages
}

/// Returns `(fl_hz, fh_hz)` for the preset-matched Elliptic DSP CW IF filter.
fn preset_noise_band_hz(preset: SimPreset) -> (f64, f64) {
    match preset {
        // Matches measured Icom IC-705 500 Hz SHARP DSP CW IF filter while
        // bracketing Quiet's 495–755 Hz QSO.
        SimPreset::Quiet => (350.0, 848.0),
        // Wide CW DSP IF roofing filter covering all multi-station frequencies
        // (390–1085 Hz) with brick-wall stopband rejection.
        SimPreset::Normal | SimPreset::Busy | SimPreset::Dx => (315.0, 1140.0),
    }
}

#[derive(Clone, Debug)]
struct BandNoise {
    stages: [Biquad; 6],
    /// Constant in-band PSD calibration `sqrt(fs / 2000)` so one-sided passband
    /// PSD is `N0 = noise_rms^2 / 1000 Hz^-1` across all sample rates and widths.
    norm_gain: f64,
    /// In-band noise RMS target (1000 Hz reference bandwidth).
    noise_rms: f32,
    /// Mean QRN burst arrivals per second (0.0 disables QRN).
    qrn_rate_hz: f32,
    /// Peak multiplier of QRN bursts relative to `noise_rms`.
    qrn_scale: f32,
    qrn_env: f32,
    qrn_decay: f32,
    inv_rate: f32,
}

impl BandNoise {
    fn new(rate: u32, preset: SimPreset) -> Self {
        let fs = rate as f64;
        let (fl_hz, fh_hz) = preset_noise_band_hz(preset);
        let norm_gain = (fs * 0.0005).sqrt();
        let mut bn = Self {
            stages: design_ellip_bp6(fl_hz, fh_hz, fs),
            norm_gain,
            noise_rms: 0.03,
            qrn_rate_hz: 0.0,
            qrn_scale: 0.0,
            qrn_env: 0.0,
            qrn_decay: 0.995,
            inv_rate: 1.0 / (rate as f32),
        };
        bn.apply_preset(preset);
        bn
    }

    fn apply_preset(&mut self, preset: SimPreset) {
        let (rms, qrn_rate, qrn_scale) = preset_noise_params(preset);
        self.noise_rms = rms;
        self.qrn_rate_hz = qrn_rate;
        self.qrn_scale = qrn_scale;
        self.qrn_env = 0.0;
    }

    #[inline]
    fn next_sample(&mut self, rng: &mut Rng, rms_override: f32) -> f32 {
        let w = rng.next_gaussian();
        // Occasional soft band-limited QRN static burst.
        let mut qrn = 0.0f32;
        if self.qrn_rate_hz > 0.0 {
            if self.qrn_env < 1.0e-4 && rng.chance(self.qrn_rate_hz * self.inv_rate) {
                self.qrn_env = rng.range_f32(0.5, 1.0) * self.qrn_scale;
                let tau_s = rng.range_f32(0.008, 0.032);
                self.qrn_decay = (-self.inv_rate / tau_s).exp();
            }
            if self.qrn_env >= 1.0e-4 {
                qrn = self.qrn_env * rng.next_gaussian();
                self.qrn_env *= self.qrn_decay;
            } else {
                self.qrn_env = 0.0;
            }
        }
        let mut x = ((w + qrn) as f64) * self.norm_gain;
        for stage in &mut self.stages {
            x = stage.process(x);
        }
        rms_override * (x as f32)
    }
}

/// Returns `(in_band_noise_rms, qrn_rate_hz, qrn_scale)`.
fn preset_noise_params(preset: SimPreset) -> (f32, f32, f32) {
    match preset {
        SimPreset::Quiet => (0.022, 0.0, 0.0),
        SimPreset::Normal => (0.030, 0.0, 0.0),
        SimPreset::Busy => (0.038, 0.9, 1.3),
        SimPreset::Dx => (0.048, 0.45, 1.0),
    }
}

/// Convert desired 100 Hz narrowband CW SNR (dB) to tone peak amplitude given
/// in-band (~1000 Hz) noise RMS `sigma_band`.
///
/// Matches `ml_decoder`'s 100 Hz narrowband SNR formula:
/// `SNR_100Hz = 10 * log10((A^2 / 2) / (0.1 * sigma^2)) = 7 dB + 20*log10(A / sigma)`.
#[inline]
fn snr_db_to_amp(snr_db: f32, noise_rms: f32) -> f32 {
    noise_rms * 10.0_f32.powf((snr_db - 7.0) * 0.05)
}

/// Smooth C1-continuous soft-limiter: identity up to ±0.75, strictly bounded
/// inside `[-0.98, 0.98]`.
#[inline]
fn soft_limit(x: f32) -> f32 {
    const KNEE: f32 = 0.75;
    const CEIL: f32 = 0.98;
    const HEADROOM: f32 = CEIL - KNEE;
    let ax = x.abs();
    if ax <= KNEE {
        x
    } else {
        let excess = (ax - KNEE) / HEADROOM;
        let y = KNEE + HEADROOM * excess.tanh();
        y.min(CEIL).copysign(x)
    }
}

// --------------------------------------------------------------------------- //
// Preset slot generation
// --------------------------------------------------------------------------- //

#[inline]
fn base_call(call: &str) -> &str {
    call.split('/').next().unwrap_or(call)
}

fn is_call_used(base: &str, used_calls: &[String]) -> bool {
    used_calls.iter().any(|u| base_call(u) == base)
}

fn pick_callsign(
    rng: &mut Rng,
    used_calls: &[String],
    allow_portable: bool,
) -> (String, Region, bool) {
    let mut chosen: Option<(&'static str, Region)> = None;
    for _ in 0..64 {
        let &(base, region) = rng.pick(CALLSIGNS);
        if !is_call_used(base, used_calls) {
            chosen = Some((base, region));
            break;
        }
    }
    let (base, region) = chosen.unwrap_or_else(|| {
        let start = rng.range_usize(CALLSIGNS.len());
        for offset in 0..CALLSIGNS.len() {
            let &(base, region) = &CALLSIGNS[(start + offset) % CALLSIGNS.len()];
            if !is_call_used(base, used_calls) {
                return (base, region);
            }
        }
        CALLSIGNS[start]
    });

    let mut call = String::from(base);
    let mut is_qrp = false;
    if allow_portable {
        let roll = rng.next_f32();
        if roll < 0.07 {
            call.push_str("/P");
        } else if roll < 0.12 {
            call.push_str("/QRP");
            is_qrp = true;
        }
    }
    (call, region, is_qrp)
}

fn pick_qth(rng: &mut Rng, region: Region) -> &'static str {
    match region {
        Region::Us => rng.pick(US_QTHS),
        Region::Ca => rng.pick(CA_QTHS),
        Region::Dx => rng.pick(DX_QTHS),
    }
}

fn pick_rst(rng: &mut Rng, preset: SimPreset) -> &'static str {
    match preset {
        SimPreset::Dx => match rng.range_usize(10) {
            0..=4 => "559",
            5..=8 => "579",
            _ => "589",
        },
        SimPreset::Quiet => match rng.range_usize(10) {
            0..=6 => "599",
            7..=8 => "589",
            _ => "579",
        },
        SimPreset::Normal | SimPreset::Busy => match rng.range_usize(10) {
            0..=5 => "599",
            6..=7 => "579",
            8 => "589",
            _ => "559",
        },
    }
}

fn build_station(
    rng: &mut Rng,
    preset: SimPreset,
    style: QsoStyle,
    hz: f32,
    used_calls: &[String],
    noise_rms: f32,
) -> Station {
    let allow_portable = style != QsoStyle::Contest;
    let (call, region, is_qrp) = pick_callsign(rng, used_calls, allow_portable);
    let (wpm_lo, wpm_hi) = match (preset, style) {
        (SimPreset::Quiet, _) => (16.0, 22.0),
        (SimPreset::Normal, _) => (14.0, 24.0),
        (SimPreset::Busy, QsoStyle::Contest) => (22.0, 32.0),
        (SimPreset::Busy, QsoStyle::Pota) => (18.0, 26.0),
        (SimPreset::Busy, QsoStyle::Ragchew) => (18.0, 26.0),
        (SimPreset::Dx, _) => (15.0, 23.0),
    };
    let (snr_lo, snr_hi) = match preset {
        SimPreset::Quiet => (20.5, 25.5),
        SimPreset::Normal => (15.5, 23.5),
        SimPreset::Busy => (14.0, 22.5),
        // Crest SNR sits ~10..15 dB so QSB troughs dip down to ~+6..+10 dB.
        SimPreset::Dx => (10.5, 15.0),
    };
    let (qsb_depth_lo, qsb_depth_hi, qsb_period_lo, qsb_period_hi) = match preset {
        SimPreset::Quiet => (0.06, 0.14, 14.0, 24.0),
        SimPreset::Normal => (0.08, 0.20, 11.0, 22.0),
        SimPreset::Busy => (0.10, 0.24, 9.0, 18.0),
        SimPreset::Dx => (0.35, 0.55, 7.0, 15.0),
    };
    let (drift_hz, drift_period) = match preset {
        SimPreset::Dx => (rng.range_f32(2.0, 4.0), rng.range_f32(22.0, 44.0)),
        _ => (0.0, 30.0),
    };

    let snr_db = rng.range_f32(snr_lo, snr_hi);
    let amp = snr_db_to_amp(snr_db, noise_rms).min(0.28);
    let pwr = if is_qrp { "5W" } else { *rng.pick(POWERS) };
    let fist = if preset == SimPreset::Quiet {
        // Keep Quiet predominantly crisp paddle/gentle fists for clean decoding.
        if rng.chance(0.75) {
            Fist::Paddle
        } else {
            Fist::Sideswiper
        }
    } else {
        Fist::random(rng)
    };

    let ragchew = if preset == SimPreset::Normal {
        RagchewMeta::random(rng, region, fist)
    } else {
        RagchewMeta::DEFAULT
    };

    Station {
        call,
        name: rng.pick(NAMES),
        qth: pick_qth(rng, region),
        rig: rng.pick(RIGS),
        ant: rng.pick(ANTENNAS),
        pwr,
        rst: pick_rst(rng, preset),
        ragchew,
        wpm: rng.range_f32(wpm_lo, wpm_hi),
        fist,
        base_hz: hz.clamp(TONE_MIN_HZ, TONE_MAX_HZ),
        amp,
        phase: rng.range_f32(0.0, TAU) as f64,
        qsb_phase: rng.range_f32(0.0, TAU) as f64,
        qsb_rate_hz: 1.0 / rng.range_f32(qsb_period_lo, qsb_period_hi),
        qsb_depth: rng.range_f32(qsb_depth_lo, qsb_depth_hi),
        drift_phase: rng.range_f32(0.0, TAU) as f64,
        drift_rate_hz: 1.0 / drift_period,
        drift_hz,
    }
}

/// Pick `(hz_a, hz_b)` strictly inside the slot's disjoint frequency window
/// `[win_lo, win_hi]` while maintaining realistic intra-QSO offset (`40..60 Hz`
/// in `Quiet`, `45..60 Hz` in `Normal`, `38..55 Hz` in `Busy`/`Dx`).
///
/// Because multi-slot windows are disjoint and separated by `>= 135 Hz`
/// (`280 Hz` in `Normal`), every pair of stations in distinct slots is
/// mathematically guaranteed `>= 135 Hz` (> `NEIGHBOR_CLEARANCE_HZ`) apart on
/// initial creation and on every respawn.
fn pick_slot_pair_hz(rng: &mut Rng, preset: SimPreset, win_lo: f32, win_hi: f32) -> (f32, f32) {
    if preset == SimPreset::Quiet {
        let hz_a = rng.range_f32(555.0, 695.0);
        let offset = rng.range_f32(40.0, 60.0);
        let sign = if rng.chance(0.5) { 1.0 } else { -1.0 };
        let hz_b = (hz_a + sign * offset).clamp(TONE_MIN_HZ, TONE_MAX_HZ);
        return (hz_a, hz_b);
    }

    if preset == SimPreset::Normal {
        let width = (win_hi - win_lo).max(45.0);
        let max_off = 60.0_f32.min(width).max(45.0);
        let offset = rng.range_f32(45.05, (max_off - 0.05).max(45.05));
        let lo_freq = rng.range_f32(win_lo, (win_hi - offset).max(win_lo));
        let hi_freq = (lo_freq + offset).min(win_hi);
        return if rng.chance(0.5) {
            (lo_freq, hi_freq)
        } else {
            (hi_freq, lo_freq)
        };
    }

    let width = (win_hi - win_lo).max(40.0);
    let max_off = 55.0_f32.min(width - 6.0).max(38.0);
    let offset = rng.range_f32(38.0, max_off);
    let lo_freq = rng.range_f32(win_lo, (win_hi - offset).max(win_lo));
    let hi_freq = (lo_freq + offset).min(win_hi);

    if rng.chance(0.5) {
        (lo_freq, hi_freq)
    } else {
        (hi_freq, lo_freq)
    }
}

fn pick_style(rng: &mut Rng, preset: SimPreset, slot_idx: usize) -> QsoStyle {
    match preset {
        SimPreset::Quiet | SimPreset::Normal | SimPreset::Dx => QsoStyle::Ragchew,
        SimPreset::Busy => {
            if slot_idx % 2 == 1 {
                if rng.chance(0.55) {
                    QsoStyle::Contest
                } else {
                    QsoStyle::Pota
                }
            } else if rng.chance(0.6) {
                QsoStyle::Ragchew
            } else {
                QsoStyle::Pota
            }
        }
    }
}

fn pick_chat_turns(rng: &mut Rng, preset: SimPreset) -> u8 {
    if preset == SimPreset::Normal {
        // 12, 14, or 16 additional alternating A/B turns (even so SignOffA
        // always follows Op B's final chat turn without back-to-back Op A turns).
        12 + (rng.range_usize(3) as u8) * 2
    } else {
        0
    }
}

fn slot_subbands(preset: SimPreset) -> &'static [(f32, f32, f32, QsoStage)] {
    // Disjoint `(win_lo_hz, win_hi_hz, initial_delay_s, initial_stage_after_delay)`.
    // Multi-slot windows are separated by >= 135 Hz (280 Hz in Normal, 135 Hz
    // in Busy, 170 Hz in Dx) and >= 70 Hz wide so Op A and Op B always stay
    // strictly within their slot's window.
    match preset {
        SimPreset::Quiet => &[(495.0, 755.0, 0.2, QsoStage::Cq)],
        SimPreset::Normal => &[
            (440.0, 560.0, 0.2, QsoStage::Cq),
            (840.0, 960.0, 0.8, QsoStage::ExchangeA),
        ],
        SimPreset::Busy => &[
            (390.0, 460.0, 0.15, QsoStage::Cq),
            (595.0, 665.0, 0.75, QsoStage::ExchangeA),
            (800.0, 870.0, 1.5, QsoStage::Cq),
            (1005.0, 1085.0, 2.2, QsoStage::ExchangeB),
        ],
        SimPreset::Dx => &[
            (490.0, 610.0, 0.2, QsoStage::Cq),
            (780.0, 900.0, 1.6, QsoStage::ExchangeA),
        ],
    }
}

fn build_slots(rate: u32, preset: SimPreset, noise_rms: f32, rng: &mut Rng) -> Vec<QsoSlot> {
    let specs = slot_subbands(preset);
    let mut slots: Vec<QsoSlot> = Vec::with_capacity(specs.len());
    let mut used_calls: Vec<String> = Vec::with_capacity(specs.len() * 2);

    for (idx, &(lo, hi, delay_s, first_stage)) in specs.iter().enumerate() {
        let style = pick_style(rng, preset, idx);
        let (hz_a, hz_b) = pick_slot_pair_hz(rng, preset, lo, hi);

        let op_a = build_station(rng, preset, style, hz_a, &used_calls, noise_rms);
        used_calls.push(op_a.call.clone());
        let op_b = build_station(rng, preset, style, hz_b, &used_calls, noise_rms);
        used_calls.push(op_b.call.clone());

        let mut keyer = Keyer::new();
        let delay_samples = (delay_s * rate as f32).round() as usize;
        keyer.start_pause(delay_samples);

        let mut slot = QsoSlot {
            band_lo_hz: lo,
            band_hi_hz: hi,
            style,
            greeting: rng.pick(GREETINGS),
            park: rng.pick(POTA_PARKS),
            serial: (rng.range_usize(450) + 1) as u16,
            cq_retries: 0,
            chat_turn: 0,
            chat_turns: pick_chat_turns(rng, preset),
            op_a,
            op_b,
            active_b: first_stage == QsoStage::ExchangeB,
            stage: QsoStage::InitialDelay,
            keyer,
        };
        if delay_samples == 0 {
            slot.stage = first_stage;
            slot.start_current_stage(rate as f32, rng);
        }
        slots.push(slot);
    }

    slots
}

// --------------------------------------------------------------------------- //
// Public BandSim API
// --------------------------------------------------------------------------- //

/// Pure-Rust streaming CW radio band simulator.
///
/// Generates continuous, deterministic mono audio (`f32` in `[-0.98, 0.98]` or
/// `i16`) containing realistic amateur CW QSOs over a warm band-shaped receiver
/// noise floor.
pub struct BandSim {
    rate: u32,
    inv_rate: f64,
    preset: SimPreset,
    rng: Rng,
    noise: BandNoise,
    /// Outgoing noise filter faded out smoothly over ~20 ms when `set_preset`
    /// switches between different CW IF filter widths.
    fading_noise: Option<BandNoise>,
    slots: Vec<QsoSlot>,
    /// Outgoing slots faded out smoothly over ~20 ms on `set_preset`.
    fading_slots: Vec<QsoSlot>,
    fade_len: usize,
    fade_pos: usize,
    noise_rms_start: f32,
    noise_rms_target: f32,
    noise_enabled: bool,
    noise_gate_start: f32,
    noise_gate_target: f32,
    noise_gate_pos: usize,
    samples_rendered: u64,
}

impl BandSim {
    /// Create a new band simulator at `rate` Hz (clamped to `>= 3200`), with
    /// the chosen [`SimPreset`] and deterministic `seed`, with the receiver
    /// noise floor enabled by default.
    ///
    /// Passing `seed == 0` mixes a fixed non-zero default seed so `0` is valid
    /// and deterministic.
    pub fn new(rate: u32, preset: SimPreset, seed: u64) -> Self {
        Self::with_noise(rate, preset, seed, true)
    }

    /// Create a new band simulator with explicit initial `noise_enabled` state.
    ///
    /// When `noise_enabled` is `false`, the additive receiver noise floor and
    /// QRN static start at exact `0.0` from sample 0 while CW station
    /// amplitudes remain at their normal reference levels.
    pub fn with_noise(rate: u32, preset: SimPreset, seed: u64, noise_enabled: bool) -> Self {
        let rate = rate.max(MIN_RATE);
        let mut rng = Rng::new(seed);
        let noise = BandNoise::new(rate, preset);
        let noise_rms = noise.noise_rms;
        let slots = build_slots(rate, preset, noise_rms, &mut rng);
        let fade_len = ((0.020 * rate as f32).round() as usize).max(1);
        let gate = if noise_enabled { 1.0 } else { 0.0 };
        Self {
            rate,
            inv_rate: 1.0 / rate as f64,
            preset,
            rng,
            noise,
            fading_noise: None,
            slots,
            fading_slots: Vec::new(),
            fade_len,
            fade_pos: fade_len,
            noise_rms_start: noise_rms,
            noise_rms_target: noise_rms,
            noise_enabled,
            noise_gate_start: gate,
            noise_gate_target: gate,
            noise_gate_pos: fade_len,
            samples_rendered: 0,
        }
    }

    /// Enable or disable the additive receiver noise floor and QRN static.
    ///
    /// Station carrier amplitudes are preserved using the preset's reference
    /// noise floor. When called before any samples are rendered, the gate
    /// snaps immediately so sample 0 begins cleanly; once audio is streaming,
    /// toggling smoothly ramps over ~20 ms (raised cosine) so transitions are
    /// click-free even if toggled mid-ramp.
    pub fn set_noise(&mut self, enabled: bool) {
        if enabled == self.noise_enabled {
            return;
        }
        self.noise_enabled = enabled;
        let target = if enabled { 1.0 } else { 0.0 };
        if self.samples_rendered == 0 {
            self.noise_gate_start = target;
            self.noise_gate_target = target;
            self.noise_gate_pos = self.fade_len;
        } else {
            self.noise_gate_start = self.noise_gate_weight();
            self.noise_gate_target = target;
            self.noise_gate_pos = 0;
        }
    }

    /// Whether the simulated receiver noise floor is enabled.
    pub const fn noise(&self) -> bool {
        self.noise_enabled
    }

    /// Switch the band activity preset live with a smooth ~20 ms crossfade.
    pub fn set_preset(&mut self, preset: SimPreset) {
        if preset == self.preset {
            return;
        }
        let (old_w, new_w) = self.fade_weights();
        let cur_noise_rms = if self.fade_pos < self.fade_len {
            self.noise_rms_start * old_w + self.noise_rms_target * new_w
        } else {
            self.noise.noise_rms
        };

        if self.fade_pos < self.fade_len {
            if self.fade_pos > 0 {
                // Bake current crossfade gain into already-fading and active
                // slots so rapid back-to-back preset switches remain click-free.
                for slot in &mut self.fading_slots {
                    slot.op_a.amp *= old_w;
                    slot.op_b.amp *= old_w;
                }
                self.fading_slots
                    .retain(|s| s.op_a.amp.max(s.op_b.amp) > 1.0e-4);
                for mut slot in std::mem::take(&mut self.slots) {
                    slot.op_a.amp *= new_w;
                    slot.op_b.amp *= new_w;
                    if slot.op_a.amp.max(slot.op_b.amp) > 1.0e-4 {
                        self.fading_slots.push(slot);
                    }
                }
            }
        } else {
            self.fading_slots = std::mem::take(&mut self.slots);
        }

        let old_band = preset_noise_band_hz(self.preset);
        let new_band = preset_noise_band_hz(preset);
        self.preset = preset;
        if old_band != new_band || self.fading_noise.is_some() {
            let mut prev_noise = std::mem::replace(&mut self.noise, BandNoise::new(self.rate, preset));
            prev_noise.noise_rms = cur_noise_rms;
            self.fading_noise = Some(prev_noise);
            self.noise_rms_start = self.noise.noise_rms;
            self.noise_rms_target = self.noise.noise_rms;
        } else {
            self.noise.apply_preset(preset);
            self.noise_rms_start = cur_noise_rms;
            self.noise_rms_target = self.noise.noise_rms;
        }
        self.slots = build_slots(self.rate, preset, self.noise.noise_rms, &mut self.rng);
        self.fade_pos = 0;
    }

    /// Active band activity preset.
    pub const fn preset(&self) -> SimPreset {
        self.preset
    }

    /// Output sample rate in Hz.
    pub const fn rate(&self) -> u32 {
        self.rate
    }

    /// Fill `out` with mono `f32` samples bounded strictly within `[-0.98, 0.98]`.
    pub fn fill_f32(&mut self, out: &mut [f32]) {
        for sample in out.iter_mut() {
            *sample = self.next_sample();
        }
    }

    /// Fill `out` with mono `i16` PCM samples without any intermediate allocation.
    pub fn fill_i16(&mut self, out: &mut [i16]) {
        for sample in out.iter_mut() {
            let s = self.next_sample();
            *sample = (s * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        }
    }

    #[inline]
    fn fade_weights(&self) -> (f32, f32) {
        if self.fade_pos < self.fade_len {
            let t = self.fade_pos as f32 / self.fade_len as f32;
            let new_w = 0.5 - 0.5 * (PI * t).cos();
            (1.0 - new_w, new_w)
        } else {
            (0.0, 1.0)
        }
    }

    #[inline]
    fn noise_gate_weight(&self) -> f32 {
        if self.noise_gate_pos < self.fade_len {
            let t = self.noise_gate_pos as f32 / self.fade_len as f32;
            let w = 0.5 - 0.5 * (PI * t).cos();
            self.noise_gate_start + (self.noise_gate_target - self.noise_gate_start) * w
        } else {
            self.noise_gate_target
        }
    }

    #[inline]
    fn next_sample(&mut self) -> f32 {
        self.samples_rendered = self.samples_rendered.saturating_add(1);

        let (old_w, new_w, noise_rms) = if self.fade_pos < self.fade_len {
            let t = (self.fade_pos + 1) as f32 / self.fade_len as f32;
            let new_w = 0.5 - 0.5 * (PI * t).cos();
            let old_w = 1.0 - new_w;
            self.fade_pos += 1;
            let rms = self.noise_rms_start * old_w + self.noise_rms_target * new_w;
            (old_w, new_w, rms)
        } else {
            if !self.fading_slots.is_empty() {
                self.fading_slots.clear();
            }
            self.fading_noise = None;
            (0.0, 1.0, self.noise.noise_rms)
        };

        let noise_gate = if self.noise_gate_pos < self.fade_len {
            let t = (self.noise_gate_pos + 1) as f32 / self.fade_len as f32;
            let w = 0.5 - 0.5 * (PI * t).cos();
            self.noise_gate_pos += 1;
            if self.noise_gate_pos == self.fade_len {
                self.noise_gate_target
            } else {
                self.noise_gate_start + (self.noise_gate_target - self.noise_gate_start) * w
            }
        } else {
            self.noise_gate_target
        };

        // Keep BandNoise filter & PRNG state warm across mute/unmute, gating
        // only its additive output so key-up pauses are exact 0.0 when muted.
        let raw_noise = if let Some(ref mut old_noise) = self.fading_noise {
            if old_w > 0.0 {
                let old_s = old_noise.next_sample(&mut self.rng, old_noise.noise_rms);
                let new_s = self.noise.next_sample(&mut self.rng, noise_rms);
                old_w * old_s + new_w * new_s
            } else {
                self.fading_noise = None;
                self.noise.next_sample(&mut self.rng, noise_rms)
            }
        } else {
            self.noise.next_sample(&mut self.rng, noise_rms)
        };
        let mut sum = if noise_gate > 0.0 {
            noise_gate * raw_noise
        } else {
            0.0
        };
        let rate_f = self.rate as f32;
        let inv_rate = self.inv_rate;

        if old_w > 0.0 {
            let mut fade_sum = 0.0f32;
            for slot in &mut self.fading_slots {
                let env = slot.keyer.next_envelope(&mut self.rng);
                if slot.active_b {
                    let _ = slot.op_a.sample_carrier(0.0, inv_rate);
                    fade_sum += slot.op_b.sample_carrier(env, inv_rate);
                } else {
                    fade_sum += slot.op_a.sample_carrier(env, inv_rate);
                    let _ = slot.op_b.sample_carrier(0.0, inv_rate);
                }
            }
            sum += old_w * fade_sum;
        }

        let mut active_sum = 0.0f32;
        let num_slots = self.slots.len();
        for idx in 0..num_slots {
            if self.slots[idx].keyer.is_done() {
                self.advance_slot(idx, rate_f);
            }
            let slot = &mut self.slots[idx];
            let env = slot.keyer.next_envelope(&mut self.rng);
            // Always tick both oscillators' phase/QSB/drift smoothly; only the
            // active operator keys non-zero envelope.
            if slot.active_b {
                let _ = slot.op_a.sample_carrier(0.0, inv_rate);
                active_sum += slot.op_b.sample_carrier(env, inv_rate);
            } else {
                active_sum += slot.op_a.sample_carrier(env, inv_rate);
                let _ = slot.op_b.sample_carrier(0.0, inv_rate);
            }
        }
        sum += new_w * active_sum;

        soft_limit(sum)
    }

    fn advance_slot(&mut self, idx: usize, rate_f: f32) {
        let current = self.slots[idx].stage;
        let next = match current {
            QsoStage::InitialDelay => {
                let specs = slot_subbands(self.preset);
                specs
                    .get(idx)
                    .map(|&(_, _, _, first)| first)
                    .unwrap_or(QsoStage::Cq)
            }
            QsoStage::Cq => {
                // Occasionally let a CQ go unanswered once before being answered.
                if self.slots[idx].cq_retries == 0 && self.rng.chance(0.18) {
                    self.slots[idx].cq_retries = 1;
                    let pause = (self.rng.range_f32(1.5, 2.5) * rate_f).round() as usize;
                    self.slots[idx].stage = QsoStage::PauseBeforeAnswer;
                    self.slots[idx].keyer.start_pause(pause);
                    return;
                }
                QsoStage::PauseBeforeAnswer
            }
            QsoStage::PauseBeforeAnswer => {
                if self.slots[idx].cq_retries == 1 {
                    // Re-call CQ once after unanswered pause.
                    self.slots[idx].cq_retries = 2;
                    QsoStage::Cq
                } else {
                    QsoStage::Answer
                }
            }
            QsoStage::Answer => QsoStage::PauseBeforeExchangeA,
            QsoStage::PauseBeforeExchangeA => QsoStage::ExchangeA,
            QsoStage::ExchangeA => QsoStage::PauseBeforeExchangeB,
            QsoStage::PauseBeforeExchangeB => QsoStage::ExchangeB,
            QsoStage::ExchangeB => {
                if self.slots[idx].chat_turn < self.slots[idx].chat_turns {
                    QsoStage::PauseBeforeChat
                } else {
                    QsoStage::PauseBeforeSignOffA
                }
            }
            QsoStage::PauseBeforeChat => QsoStage::Chat,
            QsoStage::Chat => {
                self.slots[idx].chat_turn += 1;
                if self.slots[idx].chat_turn < self.slots[idx].chat_turns {
                    QsoStage::PauseBeforeChat
                } else {
                    QsoStage::PauseBeforeSignOffA
                }
            }
            QsoStage::PauseBeforeSignOffA => QsoStage::SignOffA,
            QsoStage::SignOffA => QsoStage::PauseBeforeSignOffB,
            QsoStage::PauseBeforeSignOffB => QsoStage::SignOffB,
            QsoStage::SignOffB => QsoStage::Cooldown,
            QsoStage::Cooldown => {
                self.respawn_slot_pair(idx);
                QsoStage::Cq
            }
        };

        self.slots[idx].stage = next;
        self.slots[idx].start_current_stage(rate_f, &mut self.rng);
    }

    fn respawn_slot_pair(&mut self, idx: usize) {
        let mut used_calls: Vec<String> = Vec::with_capacity(self.slots.len() * 2);
        for (j, s) in self.slots.iter().enumerate() {
            if j != idx {
                used_calls.push(s.op_a.call.clone());
                used_calls.push(s.op_b.call.clone());
            }
        }

        let lo = self.slots[idx].band_lo_hz;
        let hi = self.slots[idx].band_hi_hz;
        let style = pick_style(&mut self.rng, self.preset, idx);
        let (hz_a, hz_b) = if self.preset == SimPreset::Normal {
            // Pin all four participant frequencies on Active band across
            // follow-on QSOs so waterfall pitch-lock stays steady indefinitely.
            (self.slots[idx].op_a.base_hz, self.slots[idx].op_b.base_hz)
        } else {
            pick_slot_pair_hz(&mut self.rng, self.preset, lo, hi)
        };
        let noise_rms = self.noise.noise_rms;

        let op_a = build_station(&mut self.rng, self.preset, style, hz_a, &used_calls, noise_rms);
        used_calls.push(op_a.call.clone());
        let op_b = build_station(&mut self.rng, self.preset, style, hz_b, &used_calls, noise_rms);
        let chat_turns = pick_chat_turns(&mut self.rng, self.preset);

        let slot = &mut self.slots[idx];
        slot.style = style;
        slot.greeting = self.rng.pick(GREETINGS);
        slot.park = self.rng.pick(POTA_PARKS);
        slot.serial = (self.rng.range_usize(450) + 1) as u16;
        slot.cq_retries = 0;
        slot.chat_turn = 0;
        slot.chat_turns = chat_turns;
        slot.op_a = op_a;
        slot.op_b = op_b;
        slot.active_b = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_roundtrip_and_parsing() {
        for (v, preset, name) in [
            (0, SimPreset::Quiet, "quiet"),
            (1, SimPreset::Normal, "normal"),
            (2, SimPreset::Busy, "busy"),
            (3, SimPreset::Dx, "dx"),
        ] {
            assert_eq!(SimPreset::from_u8(v), Some(preset));
            assert_eq!(preset as u8, v);
            assert_eq!(preset.as_str(), name);
            assert_eq!(SimPreset::parse(name), Some(preset));
            assert_eq!(SimPreset::parse(&name.to_ascii_uppercase()), Some(preset));
            assert_eq!(name.parse::<SimPreset>().unwrap(), preset);
        }
        assert_eq!(SimPreset::from_u8(4), None);
        assert_eq!(SimPreset::parse("invalid"), None);
        assert!("invalid".parse::<SimPreset>().is_err());
        assert_eq!(SimPreset::default(), SimPreset::Quiet);
    }

    #[test]
    fn deterministic_f32_and_i16_output() {
        let mut a = BandSim::new(16_000, SimPreset::Normal, 12345);
        let mut b = BandSim::new(16_000, SimPreset::Normal, 12345);

        let mut buf_a = vec![0.0f32; 8000];
        let mut buf_b = vec![0.0f32; 8000];
        a.fill_f32(&mut buf_a);
        b.fill_f32(&mut buf_b);
        assert_eq!(buf_a, buf_b);

        let mut i16_a = vec![0i16; 8000];
        let mut i16_b = vec![0i16; 8000];
        a.fill_i16(&mut i16_a);
        b.fill_i16(&mut i16_b);
        assert_eq!(i16_a, i16_b);

        // Seed 0 is valid, deterministic, and non-silent.
        let mut z1 = BandSim::new(16_000, SimPreset::Quiet, 0);
        let mut z2 = BandSim::new(16_000, SimPreset::Quiet, 0);
        let mut za = vec![0.0f32; 4000];
        let mut zb = vec![0.0f32; 4000];
        z1.fill_f32(&mut za);
        z2.fill_f32(&mut zb);
        assert_eq!(za, zb);
        assert!(za.iter().any(|&s| s.abs() > 0.01));
    }

    #[test]
    fn bounded_and_finite_across_all_presets_and_transitions() {
        let mut sim = BandSim::new(16_000, SimPreset::Quiet, 99);
        let mut buf = vec![0.0f32; 16_000];
        for preset in [
            SimPreset::Quiet,
            SimPreset::Normal,
            SimPreset::Busy,
            SimPreset::Dx,
            SimPreset::Quiet,
        ] {
            sim.set_preset(preset);
            assert_eq!(sim.preset(), preset);
            // Run 5 seconds per preset.
            for _ in 0..5 {
                sim.fill_f32(&mut buf);
                for &s in &buf {
                    assert!(s.is_finite(), "non-finite sample in {preset:?}");
                    assert!(s.abs() <= 0.9801, "sample {s} exceeded soft limit in {preset:?}");
                }
            }
        }
    }

    #[test]
    fn rate_clamping_and_multi_rate_stability() {
        for req_rate in [1000, 3200, 8000, 16000, 48000] {
            let mut sim = BandSim::new(req_rate, SimPreset::Busy, 7);
            assert_eq!(sim.rate(), req_rate.max(MIN_RATE));
            let mut buf = vec![0.0f32; sim.rate() as usize];
            sim.fill_f32(&mut buf);
            assert!(buf.iter().all(|s| s.is_finite() && s.abs() <= 0.9801));
            let rms = (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt();
            assert!(rms > 0.01 && rms < 0.6, "rate {req_rate}: unexpected rms {rms}");
        }
    }

    #[test]
    fn normal_slots_stay_well_separated() {
        for seed in 1..=25u64 {
            let sim = BandSim::new(16_000, SimPreset::Normal, seed);
            assert_eq!(sim.slots.len(), 2);
            let (a0, b0) = sim.slots[0].active_frequencies();
            let (a1, b1) = sim.slots[1].active_frequencies();
            assert!(
                (440.0..=560.0).contains(&a0) && (440.0..=560.0).contains(&b0),
                "seed {seed}: slot 0 out of lower subband ({a0}, {b0})"
            );
            assert!(
                (840.0..=960.0).contains(&a1) && (840.0..=960.0).contains(&b1),
                "seed {seed}: slot 1 out of upper subband ({a1}, {b1})"
            );
            for (slot_idx, (a, b)) in [(0, (a0, b0)), (1, (a1, b1))] {
                let diff = (a - b).abs();
                assert!(
                    (45.0..=60.0).contains(&diff),
                    "seed {seed} slot {slot_idx}: expected 45..=60 Hz offset, got {diff} (A={a}, B={b})"
                );
            }
            for f0 in [a0, b0] {
                for f1 in [a1, b1] {
                    let sep = (f0 - f1).abs();
                    assert!(
                        sep >= 280.0,
                        "seed {seed}: inter-slot separation {sep} < 280 Hz ({f0} vs {f1})"
                    );
                }
            }
        }
    }

    #[test]
    fn normal_active_band_persists_four_participant_frequencies_across_long_ragchews() {
        let is_tx_stage = |stage: QsoStage| {
            matches!(
                stage,
                QsoStage::Cq
                    | QsoStage::Answer
                    | QsoStage::ExchangeA
                    | QsoStage::ExchangeB
                    | QsoStage::Chat
                    | QsoStage::SignOffA
                    | QsoStage::SignOffB
            )
        };

        for seed in [7u64, 42, 2025] {
            let mut sim = BandSim::new(3200, SimPreset::Normal, seed);
            assert_eq!(sim.slots.len(), 2);

            let initial_freqs = [
                sim.slots[0].active_frequencies(),
                sim.slots[1].active_frequencies(),
            ];
            let initial_bits = [
                (initial_freqs[0].0.to_bits(), initial_freqs[0].1.to_bits()),
                (initial_freqs[1].0.to_bits(), initial_freqs[1].1.to_bits()),
            ];

            // Verify initial placement in disjoint lower/upper subbands and 45..=60 Hz intra-pair offset.
            assert!(
                (440.0..=560.0).contains(&initial_freqs[0].0)
                    && (440.0..=560.0).contains(&initial_freqs[0].1),
                "seed {seed}: slot 0 outside 440..=560 Hz: {:?}",
                initial_freqs[0]
            );
            assert!(
                (840.0..=960.0).contains(&initial_freqs[1].0)
                    && (840.0..=960.0).contains(&initial_freqs[1].1),
                "seed {seed}: slot 1 outside 840..=960 Hz: {:?}",
                initial_freqs[1]
            );
            for (idx, &(a, b)) in initial_freqs.iter().enumerate() {
                let diff = (a - b).abs();
                assert!(
                    (45.0..=60.0).contains(&diff),
                    "seed {seed} slot {idx}: expected 45..=60 Hz intra-pair offset, got {diff}"
                );
                assert_eq!(sim.slots[idx].style, QsoStyle::Ragchew);
                assert_eq!(sim.slots[idx].op_a.drift_hz, 0.0);
                assert_eq!(sim.slots[idx].op_b.drift_hz, 0.0);
                assert!((12..=16).contains(&sim.slots[idx].chat_turns));
            }

            let mut turns_before_signoff = [0usize; 2];
            let mut last_tx_speaker: [Option<bool>; 2] = [None; 2];
            let mut signed_off = [false; 2];
            let mut prev_chat_text = [String::new(), String::new()];
            let mut last_chat_turn = [u8::MAX; 2];

            // Advance across 10 full minutes (600 seconds) in 0.25 s steps.
            let mut buf = vec![0.0f32; 800];
            for step in 0..2400usize {
                sim.fill_f32(&mut buf);
                for (idx, slot) in sim.slots.iter().enumerate() {
                    let (a, b) = slot.active_frequencies();
                    assert_eq!(
                        (a.to_bits(), b.to_bits()),
                        initial_bits[idx],
                        "seed {seed} step {step} slot {idx}: frequency jumped from {:?} to ({a}, {b})",
                        initial_freqs[idx]
                    );
                    assert_eq!(slot.op_a.drift_hz, 0.0);
                    assert_eq!(slot.op_b.drift_hz, 0.0);
                    assert_eq!(slot.style, QsoStyle::Ragchew);

                    if matches!(slot.stage, QsoStage::SignOffA | QsoStage::SignOffB | QsoStage::Cooldown) {
                        signed_off[idx] = true;
                    }
                    if !signed_off[idx]
                        && is_tx_stage(slot.stage)
                        && last_tx_speaker[idx] != Some(slot.active_b)
                    {
                        last_tx_speaker[idx] = Some(slot.active_b);
                        turns_before_signoff[idx] += 1;
                    }
                    if slot.stage == QsoStage::Chat && slot.chat_turn != last_chat_turn[idx] {
                        assert!(
                            !slot.keyer.text.is_empty(),
                            "seed {seed} slot {idx}: empty chat text on turn {}",
                            slot.chat_turn
                        );
                        assert_ne!(
                            slot.keyer.text, prev_chat_text[idx],
                            "seed {seed} slot {idx}: duplicate consecutive chat text {:?}",
                            slot.keyer.text
                        );
                        prev_chat_text[idx].clone_from(&slot.keyer.text);
                        last_chat_turn[idx] = slot.chat_turn;
                    }
                }
            }

            for (idx, &turns) in turns_before_signoff.iter().enumerate() {
                assert!(
                    turns >= 8,
                    "seed {seed} slot {idx}: expected >= 8 alternating A/B turns before sign-off over 600s, got {turns}"
                );
            }

            // Explicitly advance through Cooldown and follow-on QSO respawn on
            // both slots (and verify direct respawn_slot_pair too), checking
            // that all 4 frequencies stay bit-exact pinned.
            let mut saw_cooldown = [false; 2];
            let mut saw_respawn_cq = [false; 2];
            for _ in 0..4800usize {
                if saw_respawn_cq[0] && saw_respawn_cq[1] {
                    break;
                }
                sim.fill_f32(&mut buf);
                for (idx, slot) in sim.slots.iter().enumerate() {
                    let (a, b) = slot.active_frequencies();
                    assert_eq!((a.to_bits(), b.to_bits()), initial_bits[idx]);
                    if slot.stage == QsoStage::Cooldown {
                        saw_cooldown[idx] = true;
                    } else if saw_cooldown[idx] && slot.stage == QsoStage::Cq {
                        saw_respawn_cq[idx] = true;
                    }
                }
            }
            assert!(
                saw_respawn_cq[0] && saw_respawn_cq[1],
                "seed {seed}: expected both slots to naturally complete Cooldown and respawn into Cq: cooldown={saw_cooldown:?} respawn={saw_respawn_cq:?}"
            );

            for (idx, &expected_bits) in initial_bits.iter().enumerate() {
                sim.respawn_slot_pair(idx);
                let (a, b) = sim.slots[idx].active_frequencies();
                assert_eq!(
                    (a.to_bits(), b.to_bits()),
                    expected_bits,
                    "seed {seed} slot {idx}: respawn_slot_pair changed pinned frequencies"
                );
                assert_eq!(sim.slots[idx].op_a.drift_hz, 0.0);
                assert_eq!(sim.slots[idx].op_b.drift_hz, 0.0);
            }
        }
    }

    #[test]
    fn quiet_station_b_offset_triggers_two_lane_separation() {
        for seed in 1..=30u64 {
            let sim = BandSim::new(16_000, SimPreset::Quiet, seed);
            assert_eq!(sim.slots.len(), 1);
            let (a, b) = sim.slots[0].active_frequencies();
            let diff = (a - b).abs();
            assert!(
                (40.0..=60.0).contains(&diff),
                "seed {seed}: expected 40..=60 Hz offset, got {diff} (A={a}, B={b})"
            );
        }
    }

    #[test]
    fn qso_progresses_through_full_turn_cycle() {
        let mut sim = BandSim::new(3200, SimPreset::Quiet, 42);
        let mut seen_cq = false;
        let mut seen_answer = false;
        let mut seen_exch_a = false;
        let mut seen_exch_b = false;
        let mut seen_signoff = false;
        let mut buf = vec![0.0f32; 320]; // 100 ms steps
        for _ in 0..2400 {
            // up to 240 seconds
            sim.fill_f32(&mut buf);
            match sim.slots[0].stage {
                QsoStage::Cq => seen_cq = true,
                QsoStage::Answer => seen_answer = true,
                QsoStage::ExchangeA => seen_exch_a = true,
                QsoStage::ExchangeB => seen_exch_b = true,
                QsoStage::SignOffA | QsoStage::SignOffB => seen_signoff = true,
                _ => {}
            }
            if seen_cq && seen_answer && seen_exch_a && seen_exch_b && seen_signoff {
                break;
            }
        }
        assert!(
            seen_cq && seen_answer && seen_exch_a && seen_exch_b && seen_signoff,
            "QSO did not complete full cycle: cq={seen_cq} ans={seen_answer} exA={seen_exch_a} exB={seen_exch_b} signoff={seen_signoff}"
        );
    }

    #[test]
    fn set_preset_mid_key_down_is_click_free() {
        for rate in [16_000u32, 48_000u32] {
            let mut worst_delta = 0.0f32;
            let pre_len = (rate as usize) / 2; // 0.5 s (well inside first CQ)
            let post_len = (rate as usize) / 25; // 40 ms spanning the 20 ms crossfade
            let mut pre = vec![0.0f32; pre_len];
            let mut post = vec![0.0f32; post_len];
            let targets = [SimPreset::Quiet, SimPreset::Normal, SimPreset::Dx];

            for seed in 1..=100u64 {
                let mut sim = BandSim::new(rate, SimPreset::Busy, seed);
                sim.fill_f32(&mut pre);
                // Advance until at least one slot is actively mid-mark so the
                // switch genuinely occurs mid-key-down.
                let mut last = pre[pre.len() - 1];
                let mut guard = 0usize;
                while guard < rate as usize
                    && !sim.slots.iter().any(|s| s.keyer.phase == KeyPhase::Mark)
                {
                    last = sim.next_sample();
                    guard += 1;
                }
                let next_preset = targets[(seed as usize) % targets.len()];
                sim.set_preset(next_preset);
                sim.fill_f32(&mut post);

                // Check transition boundary and crossfade window.
                let boundary_delta = (post[0] - last).abs();
                worst_delta = worst_delta.max(boundary_delta);
                for w in post.windows(2) {
                    worst_delta = worst_delta.max((w[1] - w[0]).abs());
                }
            }
            assert!(
                worst_delta < 0.09,
                "rate {rate}: expected click-free set_preset max |delta| < 0.09, got {worst_delta:.4}"
            );
        }
    }

    #[test]
    fn multi_slot_clearance_and_unique_callsigns_across_500_seeds_and_respawns() {
        use std::collections::HashSet;

        for preset in [SimPreset::Normal, SimPreset::Busy, SimPreset::Dx] {
            for seed in 1..=500u64 {
                let mut sim = BandSim::new(16_000, preset, seed);
                for respawn_round in 0..=5usize {
                    if respawn_round > 0 {
                        for idx in 0..sim.slots.len() {
                            sim.respawn_slot_pair(idx);
                        }
                    }

                    // Check unique base callsigns across all active slots.
                    let mut seen_bases = HashSet::new();
                    for (i, slot) in sim.slots.iter().enumerate() {
                        let (a1, b1) = slot.active_frequencies();
                        assert!(
                            (TONE_MIN_HZ..=TONE_MAX_HZ).contains(&a1)
                                && (TONE_MIN_HZ..=TONE_MAX_HZ).contains(&b1),
                            "{preset:?} seed {seed} round {respawn_round} slot {i}: out of passband ({a1}, {b1})"
                        );
                        assert!(
                            (a1 - b1).abs() >= 38.0 - 1e-4,
                            "{preset:?} seed {seed} round {respawn_round} slot {i}: intra-slot offset < 38 Hz ({a1}, {b1})"
                        );
                        assert!(
                            seen_bases.insert(base_call(&slot.op_a.call).to_string()),
                            "{preset:?} seed {seed} round {respawn_round}: duplicate callsign {}",
                            slot.op_a.call
                        );
                        assert!(
                            seen_bases.insert(base_call(&slot.op_b.call).to_string()),
                            "{preset:?} seed {seed} round {respawn_round}: duplicate callsign {}",
                            slot.op_b.call
                        );

                        for j in (i + 1)..sim.slots.len() {
                            let (a2, b2) = sim.slots[j].active_frequencies();
                            for f1 in [a1, b1] {
                                for f2 in [a2, b2] {
                                    assert!(
                                        (f1 - f2).abs() >= NEIGHBOR_CLEARANCE_HZ,
                                        "{preset:?} seed {seed} round {respawn_round}: slots {i},{j} clearance {:.1} Hz < {NEIGHBOR_CLEARANCE_HZ} ({f1} vs {f2})",
                                        (f1 - f2).abs()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn noise_disabled_before_sample_zero_is_silent_in_gaps_and_preserves_cw_amplitude() {
        let rate = 16_000u32;
        let mut with_noise = BandSim::new(rate, SimPreset::Quiet, 42);
        assert!(with_noise.noise());

        let mut no_noise = BandSim::new(rate, SimPreset::Quiet, 42);
        no_noise.set_noise(false);
        assert!(!no_noise.noise());

        let mut via_ctor = BandSim::with_noise(rate, SimPreset::Quiet, 42, false);
        assert!(!via_ctor.noise());

        // Quiet has a 0.2 s (3200 sample) initial pre-key-down delay.
        let delay_len = (0.2 * rate as f32).round() as usize;
        let mut init_noisy = vec![0.0f32; delay_len];
        let mut init_clean = vec![0.0f32; delay_len];
        let mut init_ctor = vec![0.0f32; delay_len];
        with_noise.fill_f32(&mut init_noisy);
        no_noise.fill_f32(&mut init_clean);
        via_ctor.fill_f32(&mut init_ctor);

        assert!(
            init_clean.iter().all(|&s| s == 0.0),
            "expected exact 0.0 during initial delay when noise disabled before sample 0"
        );
        assert_eq!(init_clean, init_ctor);
        assert!(
            init_noisy.iter().any(|&s| s.abs() > 0.01),
            "expected audible noise floor when noise is enabled"
        );

        // Next 2 seconds cover active CW keying and inter-element gaps.
        let mut body_clean = vec![0.0f32; (rate as usize) * 2];
        let mut body_ctor = vec![0.0f32; (rate as usize) * 2];
        no_noise.fill_f32(&mut body_clean);
        via_ctor.fill_f32(&mut body_ctor);
        assert_eq!(body_clean, body_ctor);

        let expected_amp = no_noise.slots[0].op_a.amp;
        let peak = body_clean.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(
            peak > expected_amp * 0.8 && peak > 0.08,
            "expected full CW carrier amplitude (~{expected_amp:.3}), got peak {peak:.4}"
        );
        // Pure inter-element / inter-character gaps must be exact 0.0.
        let exact_zeros = body_clean.iter().filter(|&&s| s == 0.0).count();
        assert!(
            exact_zeros > (rate as usize) / 4,
            "expected exact 0.0 samples during CW key-up gaps, got only {exact_zeros}"
        );

        // Switching presets while noise is disabled must keep noise off and
        // preserve full-amplitude CW signals for the new preset's slots.
        for preset in [SimPreset::Normal, SimPreset::Busy, SimPreset::Dx, SimPreset::Quiet] {
            no_noise.set_preset(preset);
            assert!(!no_noise.noise());
            assert!(
                no_noise.noise.noise_rms > 0.01,
                "reference noise_rms must remain non-zero for {preset:?}"
            );
            let mut buf = vec![0.0f32; (rate as usize) * 2];
            no_noise.fill_f32(&mut buf);
            let p = buf.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            let ref_amp = no_noise.slots[0].op_a.amp;
            assert!(
                ref_amp > 0.05 && p > 0.04,
                "{preset:?} with noise disabled: expected full-amplitude CW (ref_amp={ref_amp:.3}, peak={p:.4})"
            );
        }

        // In Quiet preset with noise still disabled, key-up gaps after fade must be exact 0.0.
        let mut quiet_buf = vec![0.0f32; (rate as usize) * 2];
        no_noise.fill_f32(&mut quiet_buf);
        assert!(
            quiet_buf.iter().filter(|&&s| s == 0.0).count() > (rate as usize) / 4,
            "expected exact 0.0 gaps after preset switch while noise disabled"
        );
    }

    #[test]
    fn set_noise_mid_stream_is_click_free() {
        for rate in [16_000u32, 48_000u32] {
            let mut worst_wave_delta = 0.0f32;
            let mut worst_noise_delta = 0.0f32;
            let pre_len = (rate as usize) / 2;
            let span_len = (rate as usize) / 25; // 40 ms spanning the 20 ms ramp
            let half_ramp = ((0.010 * rate as f32).round() as usize).max(1);
            let mut pre = vec![0.0f32; pre_len];
            let mut post_off = vec![0.0f32; span_len];
            let mut post_on = vec![0.0f32; span_len];
            let mut mid_ramp = vec![0.0f32; half_ramp];
            let mut post_reversal = vec![0.0f32; span_len];

            // 1. Full waveform continuity on Quiet across 50 seeds: off, on, and mid-ramp reversal.
            for seed in 1..=50u64 {
                let mut sim = BandSim::new(rate, SimPreset::Quiet, seed);
                sim.fill_f32(&mut pre);
                let last_pre = pre[pre.len() - 1];

                sim.set_noise(false);
                sim.fill_f32(&mut post_off);
                worst_wave_delta = worst_wave_delta.max((post_off[0] - last_pre).abs());
                for w in post_off.windows(2) {
                    worst_wave_delta = worst_wave_delta.max((w[1] - w[0]).abs());
                }

                let last_off = post_off[post_off.len() - 1];
                sim.set_noise(true);
                sim.fill_f32(&mut post_on);
                worst_wave_delta = worst_wave_delta.max((post_on[0] - last_off).abs());
                for w in post_on.windows(2) {
                    worst_wave_delta = worst_wave_delta.max((w[1] - w[0]).abs());
                }

                let last_on = post_on[post_on.len() - 1];
                sim.set_noise(false);
                sim.fill_f32(&mut mid_ramp);
                worst_wave_delta = worst_wave_delta.max((mid_ramp[0] - last_on).abs());
                for w in mid_ramp.windows(2) {
                    worst_wave_delta = worst_wave_delta.max((w[1] - w[0]).abs());
                }
                let last_mid = mid_ramp[mid_ramp.len() - 1];
                sim.set_noise(true);
                sim.fill_f32(&mut post_reversal);
                worst_wave_delta = worst_wave_delta.max((post_reversal[0] - last_mid).abs());
                for w in post_reversal.windows(2) {
                    worst_wave_delta = worst_wave_delta.max((w[1] - w[0]).abs());
                }
            }

            // 2. Across all 4 presets (including multi-carrier Busy/Dx with QRN),
            // isolate the gated noise contribution via a bit-locked noise-off twin
            // so normal multi-carrier slew does not mask any noise-gate step.
            let mut clean_pre = vec![0.0f32; pre_len];
            let mut clean_off = vec![0.0f32; span_len];
            let mut clean_on = vec![0.0f32; span_len];
            for (idx, preset) in [SimPreset::Quiet, SimPreset::Normal, SimPreset::Busy, SimPreset::Dx]
                .into_iter()
                .enumerate()
            {
                for seed in 1..=20u64 {
                    let s = seed + (idx as u64) * 1000;
                    let mut sim = BandSim::new(rate, preset, s);
                    let mut clean = BandSim::with_noise(rate, preset, s, false);
                    sim.fill_f32(&mut pre);
                    clean.fill_f32(&mut clean_pre);
                    let last_n = pre[pre.len() - 1] - clean_pre[clean_pre.len() - 1];

                    sim.set_noise(false);
                    sim.fill_f32(&mut post_off);
                    clean.fill_f32(&mut clean_off);
                    let mut prev = last_n;
                    for (&a, &b) in post_off.iter().zip(clean_off.iter()) {
                        let cur = a - b;
                        worst_noise_delta = worst_noise_delta.max((cur - prev).abs());
                        prev = cur;
                    }

                    sim.set_noise(true);
                    sim.fill_f32(&mut post_on);
                    clean.fill_f32(&mut clean_on);
                    for (&a, &b) in post_on.iter().zip(clean_on.iter()) {
                        let cur = a - b;
                        worst_noise_delta = worst_noise_delta.max((cur - prev).abs());
                        prev = cur;
                    }
                }
            }

            assert!(
                worst_wave_delta < 0.09,
                "rate {rate}: expected click-free set_noise max |delta| < 0.09, got {worst_wave_delta:.4}"
            );
            assert!(
                worst_noise_delta < 0.09,
                "rate {rate}: expected click-free noise-gate max |delta| < 0.09 across all presets, got {worst_noise_delta:.4}"
            );
        }
    }

    #[test]
    fn elliptic_band_noise_spectral_rejection_and_passband_flatness() {
        fn goertzel_power(frame: &[f64], freq_hz: f64, rate_hz: f64) -> f64 {
            let omega = 2.0 * std::f64::consts::PI * freq_hz / rate_hz;
            let coeff = 2.0 * omega.cos();
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            for &x in frame {
                let s0 = x + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(1.0e-30)
        }

        // Measure averaged Blackman-Harris-windowed PSD (in dB) at `freqs`.
        fn measure_psd_db(rate: u32, preset: SimPreset, freqs: &[f64]) -> Vec<f64> {
            let mut rng = Rng::new(0xC0DE_500E);
            let mut bn = BandNoise::new(rate, preset);
            let rms = bn.noise_rms;

            // Warm up the 6-biquad filter for 100 ms.
            for _ in 0..(rate as usize / 10) {
                let _ = bn.next_sample(&mut rng, rms);
            }

            // 100 ms frames (df = 10 Hz) with 4-term Blackman-Harris window
            // (<= -92 dB sidelobes, 40 Hz mainlobe half-width) averaged across
            // 128 frames (12.8 s) and 3 adjacent bins (f - 10, f, f + 10 Hz)
            // for low-variance (< 0.25 dB std) PSD estimation.
            let frame_len = (rate as usize) / 10;
            let num_frames = 128usize;
            let inv_n = 1.0 / (frame_len as f64);
            let win: Vec<f64> = (0..frame_len)
                .map(|n| {
                    let t = 2.0 * std::f64::consts::PI * (n as f64) * inv_n;
                    0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos()
                        - 0.01168 * (3.0 * t).cos()
                })
                .collect();

            let mut frame = vec![0.0f64; frame_len];
            let mut accum = vec![0.0f64; freqs.len()];
            let rate_f = rate as f64;
            for _ in 0..num_frames {
                for (dst, &w) in frame.iter_mut().zip(win.iter()) {
                    *dst = (bn.next_sample(&mut rng, rms) as f64) * w;
                }
                for (i, &f) in freqs.iter().enumerate() {
                    accum[i] += goertzel_power(&frame, f - 10.0, rate_f)
                        + goertzel_power(&frame, f, rate_f)
                        + goertzel_power(&frame, f + 10.0, rate_f);
                }
            }
            accum
                .into_iter()
                .map(|p| 10.0 * (p / (3.0 * num_frames as f64)).log10())
                .collect()
        }

        for rate in [16_000u32, 48_000u32] {
            // 1. Quiet preset (350..848 Hz IC-705 500 Hz SHARP DSP CW IF filter).
            let mut quiet_freqs = vec![450.0, 600.0, 750.0, 150.0, 1200.0, 2000.0];
            if rate >= 48_000 {
                quiet_freqs.push(6000.0);
            }
            let quiet_db = measure_psd_db(rate, SimPreset::Quiet, &quiet_freqs);
            let quiet_ref = quiet_db[1]; // 600 Hz center
            for (idx, &f) in quiet_freqs[..3].iter().enumerate() {
                let delta = (quiet_db[idx] - quiet_ref).abs();
                assert!(
                    delta <= 1.5,
                    "Quiet @ {rate} Hz: passband at {f} Hz deviated {delta:.2} dB from 600 Hz (db={:.2} vs {:.2})",
                    quiet_db[idx],
                    quiet_ref
                );
            }
            for (idx, &f) in quiet_freqs[3..].iter().enumerate() {
                let rej = quiet_ref - quiet_db[3 + idx];
                assert!(
                    rej >= 55.0,
                    "Quiet @ {rate} Hz: stopband at {f} Hz rejected only {rej:.2} dB (expected >= 55 dB)"
                );
            }

            // 2. Normal preset (315..1140 Hz wide CW DSP IF roofing filter).
            let pb_freqs = [450.0, 550.0, 650.0, 750.0, 850.0, 950.0];
            let mut sb_freqs = vec![150.0, 2000.0];
            if rate >= 48_000 {
                sb_freqs.push(6000.0);
            }
            let mut normal_freqs = pb_freqs.to_vec();
            normal_freqs.extend_from_slice(&sb_freqs);
            let normal_db = measure_psd_db(rate, SimPreset::Normal, &normal_freqs);
            let pb_vals = &normal_db[..pb_freqs.len()];
            let pb_min = pb_vals.iter().copied().fold(f64::INFINITY, f64::min);
            let pb_max = pb_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let pb_mean = pb_vals.iter().sum::<f64>() / (pb_vals.len() as f64);
            assert!(
                pb_max - pb_min <= 1.5,
                "Normal @ {rate} Hz: passband 450..950 Hz ripple {:.2} dB > 1.5 dB (vals={pb_vals:.2?})",
                pb_max - pb_min
            );
            for (idx, &f) in sb_freqs.iter().enumerate() {
                let rej = pb_mean - normal_db[pb_freqs.len() + idx];
                assert!(
                    rej >= 55.0,
                    "Normal @ {rate} Hz: stopband at {f} Hz rejected only {rej:.2} dB (expected >= 55 dB)"
                );
            }
        }
    }
}
