#![allow(unused_imports)]
use crate::prelude::*;
use crate::rts::RtsGuard;
use anyhow;
use anyhow::Context;
use rodio::cpal::traits::HostTrait;
use rodio::DeviceTrait;
#[cfg(feature = "audio")]
use rodio::{OutputStream, Sink, Source};
#[cfg(feature = "gpio")]
use rppal;
#[cfg(feature = "audio")]
use serialport::SerialPort;
use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Arc;
#[allow(unused_imports)]
use std::thread::{self, sleep};
use std::time::Duration;

/// Custom audio source for generating tones
#[allow(dead_code)]
struct Tone {
    freq: f32,        // Frequency of the tone in Hz
    duration: u32,    // Duration of the tone in milliseconds
    sample_rate: u32, // Sample rate in Hz
    current_sample: u32,
}

impl Iterator for Tone {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        let total_samples = self.sample_rate * self.duration / 1000;
        if self.current_sample >= total_samples {
            return None; // End of the tone
        }

        // Generate a sine wave
        let t = self.current_sample as f32 / self.sample_rate as f32;
        let sample = (2.0 * std::f32::consts::PI * self.freq * t).sin();

        // Apply a raised-cosine (Hann) envelope: 5 ms attack and release,
        // clamped so the ramp never exceeds half the tone's duration.
        let amplitude = raised_cosine_envelope(
            self.current_sample,
            total_samples,
            ramp_samples(self.duration, self.sample_rate),
        );

        self.current_sample += 1;
        Some(sample * amplitude)
    }
}

/// Length of the raised-cosine attack/release ramp, in samples.
///
/// Uses a 5 ms Hann ramp, clamped to at most half the tone's total duration so
/// that very short tones (fast WPM) still have a complete, non-overlapping
/// attack and release.
fn ramp_samples(duration: u32, sample_rate: u32) -> u32 {
    let total_samples = sample_rate * duration / 1000;
    if total_samples < 2 {
        // Degenerate zero/one-sample tone: no room for a ramp.
        return 0;
    }
    let ramp = (5.0 / 1000.0 * sample_rate as f32).round() as u32;
    ramp.clamp(1, total_samples / 2)
}

/// Raised-cosine (Hann) key-shaping envelope in the range `[0, 1]`.
///
/// The attack rises from `0` at `sample_index == 0` to `1` at the end of the
/// ramp, and the release falls symmetrically back to `0` at the final sample.
/// `ramp_samples` must already be clamped to `<= total_samples / 2`.
fn raised_cosine_envelope(sample_index: u32, total_samples: u32, ramp_samples: u32) -> f32 {
    if ramp_samples == 0 || total_samples == 0 {
        return 1.0;
    }
    if sample_index < ramp_samples {
        // Attack phase
        let t = sample_index as f32 / ramp_samples as f32;
        0.5 * (1.0 - (std::f32::consts::PI * t).cos())
    } else if sample_index >= total_samples - ramp_samples {
        // Release phase (symmetric mirror of the attack)
        let r = total_samples - 1 - sample_index;
        let t = r as f32 / ramp_samples as f32;
        0.5 * (1.0 - (std::f32::consts::PI * t).cos())
    } else {
        // Sustain phase
        1.0
    }
}

#[cfg(feature = "audio")]
impl Source for Tone {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        1 // Mono
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_millis(self.duration.into()))
    }
}

/// Converts words per minute (WPM) into a dot length in milliseconds
/// Based on standard Morse code timing where "PARIS" defines one word.
pub fn wpm_to_dot_length(wpm: u32) -> u32 {
    1200 / wpm
}

fn get_morse_maps() -> (HashMap<char, String>, HashMap<String, char>) {
    let forward_map = vec![
        ('A', ".-".to_string()),
        ('B', "-...".to_string()),
        ('C', "-.-.".to_string()),
        ('D', "-..".to_string()),
        ('E', ".".to_string()),
        ('F', "..-.".to_string()),
        ('G', "--.".to_string()),
        ('H', "....".to_string()),
        ('I', "..".to_string()),
        ('J', ".---".to_string()),
        ('K', "-.-".to_string()),
        ('L', ".-..".to_string()),
        ('M', "--".to_string()),
        ('N', "-.".to_string()),
        ('O', "---".to_string()),
        ('P', ".--.".to_string()),
        ('Q', "--.-".to_string()),
        ('R', ".-.".to_string()),
        ('S', "...".to_string()),
        ('T', "-".to_string()),
        ('U', "..-".to_string()),
        ('V', "...-".to_string()),
        ('W', ".--".to_string()),
        ('X', "-..-".to_string()),
        ('Y', "-.--".to_string()),
        ('Z', "--..".to_string()),
        ('1', ".----".to_string()),
        ('2', "..---".to_string()),
        ('3', "...--".to_string()),
        ('4', "....-".to_string()),
        ('5', ".....".to_string()),
        ('6', "-....".to_string()),
        ('7', "--...".to_string()),
        ('8', "---..".to_string()),
        ('9', "----.".to_string()),
        ('0', "-----".to_string()),
        ('.', ".-.-.-".to_string()),
        (',', "--..--".to_string()),
        ('?', "..--..".to_string()),
        ('!', "-.-.--".to_string()),
        ('-', "-....-".to_string()),
        ('/', "-..-.".to_string()),
        ('@', ".--.-.".to_string()),
        ('(', "-.--.".to_string()),
        (')', "-.--.-".to_string()),
    ];

    let mut forward_hashmap = HashMap::new();
    let mut reverse_hashmap = HashMap::new();

    for (ch, code) in forward_map {
        forward_hashmap.insert(ch, code.clone());
        reverse_hashmap.insert(code, ch);
    }
    (forward_hashmap, reverse_hashmap)
}

pub fn code_to_text(code: &str) -> String {
    let morse_map = get_morse_maps().1;
    regex::Regex::new(r"\s{3,}") // Match three or more spaces
        .unwrap()
        .replace_all(code, " / ")
        .split(" / ") // Split by word gaps
        .map(|word| {
            word.split_whitespace() // Split by character gaps
                .filter_map(|morse| morse_map.get(morse)) // Lookup each Morse code
                .collect::<String>() // Collect decoded characters into a string (word)
        })
        .collect::<Vec<String>>() // Collect words into a vector
        .join(" ") // Join words with spaces
}

pub fn text_to_morse(text: &str) -> String {
    text.split_whitespace()
        .map(|word| {
            word.chars()
                .filter_map(|ch| {
                    get_morse_maps().0.iter().find_map(|(c, m)| {
                        if *c == ch.to_ascii_uppercase() {
                            Some(m.clone())
                        } else {
                            None
                        }
                    })
                })
                .collect::<Vec<String>>()
                .join(" ")
        })
        .collect::<Vec<String>>()
        .join(" / ") // word gap
}

#[allow(dead_code)]
fn encode_morse(text: &str, dot_duration: u32, tone_freq: f32) -> Vec<(f32, u32)> {
    let morse_code = text_to_morse(text);
    let morse_code = regex::Regex::new(r"\s{3,}") // Match three or more spaces
        .unwrap()
        .replace_all(&morse_code, "/")
        .to_string();
    let morse_code = regex::Regex::new(r"\s{2}") // Match exactly two spaces
        .unwrap()
        .replace_all(&morse_code, " ")
        .to_string();

    morse_to_tones(&morse_code, dot_duration, tone_freq)
}

#[allow(dead_code)]
fn morse_to_tones(morse_code: &str, dot_duration: u32, tone_freq: f32) -> Vec<(f32, u32)> {
    let dash_duration = dot_duration * 3; // Duration of a dash
    let intra_char_gap = dot_duration; // 1 dot between the elements of a character
    let char_gap_duration = dot_duration * 3; // 3 dots between characters
    let word_gap_duration = dot_duration * 7; // 7 dots between words

    // Normalize word separators to a single canonical `/`:
    //   • a `/`, optionally surrounded by whitespace (" / ", " /", "/ ");
    //   • a run of three or more consecutive spaces ("   "), matching the
    //     word-gap convention used by `code_to_text`.
    // One or two spaces between characters remain inter-character 3-dot gaps.
    let word_separator = regex::Regex::new(r"\s*/\s*|[ ]{3,}").unwrap();
    let normalized = word_separator.replace_all(morse_code, "/");

    let mut tones = Vec::new();

    // Split words on `/`, then split each word into characters on any run of
    // whitespace, so arbitrary 1–2 character spacing collapses to a single
    // character gap with no negative or extra gaps.
    for (word_index, word) in normalized.split('/').enumerate() {
        let characters: Vec<&str> = word.split_whitespace().collect();
        if characters.is_empty() {
            // Leading/trailing or repeated `/` contribute no gap.
            continue;
        }
        if word_index > 0 && !tones.is_empty() {
            // Inter-word gap, only between two non-empty words.
            tones.push((0.0, word_gap_duration));
        }
        for (char_index, character) in characters.iter().enumerate() {
            if char_index > 0 {
                // Inter-character gap.
                tones.push((0.0, char_gap_duration));
            }
            let mut first_element = true;
            for element in character.chars() {
                match element {
                    '.' | '-' => {
                        if !first_element {
                            // Intra-character gap.
                            tones.push((0.0, intra_char_gap));
                        }
                        first_element = false;
                        if element == '.' {
                            tones.push((tone_freq, dot_duration));
                        } else {
                            tones.push((tone_freq, dash_duration));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    tones
}

/// Play a sequence of (frequency, duration_ms) via the given Sink.
/// If `ptt_rts_port` is set, RTS will be asserted slightly before playback
/// and deasserted slightly after playback finishes.
#[cfg(feature = "audio")]
pub fn play_morse_code(
    tones: Vec<(f32, u32)>,
    sink: &Sink,
    ptt_rts_port: Option<&str>,
    cw_rts_port: Option<&str>,
    rigctl_port: Option<&str>,
    rigctl_model: Option<&str>,
) -> anyhow::Result<()> {
    let ptt_lead_in = Duration::from_millis(50);
    let ptt_hold_after = Duration::from_millis(50);

    // Optional RTS guard
    let _ptt_guard = match ptt_rts_port {
        Some(port_name) => {
            let guard = RtsGuard::new(port_name)?;
            std::thread::sleep(ptt_lead_in);
            Some(guard)
        }
        None => None,
    };

    // Optional rigctl PTT on
    if let (Some(port), Some(model)) = (rigctl_port, rigctl_model) {
        let status = Command::new("rigctl")
            .arg("-m")
            .arg(model)
            .arg("-r")
            .arg(port)
            .arg("T")
            .arg("1")
            .status();

        if let Ok(s) = status {
            if !s.success() {
                return Err(anyhow::anyhow!("rigctl PTT on failed with status: {}", s));
            }
            std::thread::sleep(ptt_lead_in);
        } else {
            return Err(anyhow::anyhow!("Failed to spawn rigctl"));
        }
    }

    // If CW RTS is set, use that for actual Morse keying
    if let Some(cw_port) = cw_rts_port {
        send_cw_rts(cw_port, &tones)?;
        std::thread::sleep(ptt_hold_after);
    } else {
        // Otherwise use audio
        play_audio_only(&tones, sink)?;
        std::thread::sleep(ptt_hold_after);
    }

    // Optional rigctl PTT off
    if let (Some(port), Some(model)) = (rigctl_port, rigctl_model) {
        let _ = Command::new("rigctl")
            .arg("-m")
            .arg(model)
            .arg("-r")
            .arg(port)
            .arg("T")
            .arg("0")
            .status();
    }

    Ok(())
}

#[cfg(feature = "audio")]
fn play_audio_only(tones: &[(f32, u32)], sink: &Sink) -> anyhow::Result<()> {
    let sample_rate = 44_100;
    for (freq, duration) in tones {
        sink.append(Tone {
            freq: *freq,
            duration: *duration,
            sample_rate,
            current_sample: 0,
        });
    }
    sink.sleep_until_end();
    Ok(())
}

fn send_cw_rts(rts_port: &str, tones: &[(f32, u32)]) -> anyhow::Result<()> {
    use std::{thread::sleep, time::Duration};
    let mut port = serialport::new(rts_port, 9600)
        .timeout(Duration::from_millis(100))
        .open()
        .with_context(|| format!("opening RTS port {}", rts_port))?;

    for &(freq, duration) in tones {
        if freq == 0.0 || duration == 0 {
            port.write_request_to_send(false)?; // key up
        } else {
            port.write_request_to_send(true)?; // key down
        }
        sleep(Duration::from_millis(duration.into()));
    }

    port.write_request_to_send(false)?; // make sure it's low at the end
    Ok(())
}

#[cfg(feature = "gpio")]
fn gpio_morse_code(tones: Vec<(f32, u32)>, pin_number: u8) {
    let mut pin = rppal::gpio::Gpio::new()
        .expect("Failed to access GPIO")
        .get(pin_number)
        .expect("Failed to get GPIO pin")
        .into_output();
    for (frequency, duration) in tones {
        if frequency == 0. || duration == 0 {
            //info!("gap: d: {duration}");
            pin.set_low();
        } else {
            //info!("f: {frequency} d: {duration}");
            pin.set_high();
        }
        sleep(Duration::from_millis(duration.into()));
    }
    pin.set_low();
}

pub struct MorsePlayer {
    #[cfg(feature = "audio")]
    #[allow(dead_code)]
    stream: Arc<OutputStream>, // Keep the stream alive

    #[cfg(feature = "audio")]
    stream_handle: Arc<rodio::OutputStreamHandle>, // Shareable stream handle
}

impl MorsePlayer {
    #[cfg(feature = "audio")]
    pub fn new_with_device(device_name: &str) -> anyhow::Result<Self> {
        let host = rodio::cpal::default_host();
        let device = host
            .output_devices()?
            .find(|d| d.name().map_or(false, |n| n == device_name))
            .ok_or_else(|| anyhow::anyhow!("Audio device not found: {}", device_name))?;

        let (stream, handle) = OutputStream::try_from_device(&device)?;
        Ok(Self {
            #[allow(clippy::arc_with_non_send_sync)]
            stream: Arc::new(stream),
            stream_handle: Arc::new(handle),
        })
    }

    pub fn new() -> Self {
        #[cfg(feature = "audio")]
        {
            // Set up the audio output once
            let stream = OutputStream::try_default().unwrap();
            let stream_handle = Arc::new(stream.1);

            return Self {
                #[allow(clippy::arc_with_non_send_sync)]
                stream: Arc::new(stream.0),
                stream_handle,
            };
        }

        #[cfg(not(feature = "audio"))]
        {
            Self {}
        }
    }

    #[cfg(feature = "audio")]
    pub fn play_gap(
        &self,
        dot_duration: u32,
        _ptt_rts_port: Option<&str>,
        _cw_rts_port: Option<&str>,
        _rigctl_port: Option<&str>,
        _rigctl_model: Option<&str>,
    ) {
        let tones = vec![(0.0, dot_duration)];
        let sink = Sink::try_new(&self.stream_handle).unwrap();
        let _ = play_morse_code(tones, &sink, None, None, None, None);
        sink.sleep_until_end();
    }

    #[cfg(not(feature = "audio"))]
    pub fn play_gap(
        &self,
        _dot_duration: u32,
        ptt_rts_port: Option<&str>,
        cw_rts_port: Option<&str>,
    ) {
        error!("'audio' feature is disabled in this Cargo build. Program cannot play audio.");
    }

    #[cfg(feature = "audio")]
    pub fn play_nonblocking_tone(
        &self,
        dot_duration: u32,
        tone_freq: f32,
        ptt_rts_port: Option<&str>,
        cw_rts_port: Option<&str>,
        rigctl_port: Option<&str>,
        rigctl_model: Option<&str>,
    ) {
        // clone the port name into an owned String so it can live in the 'static thread
        let owned_ptt_rts: Option<String> = ptt_rts_port.map(|s| s.to_string());
        let owned_cw_rts: Option<String> = cw_rts_port.map(|s| s.to_string());
        let owned_rigctl_port: Option<String> = rigctl_port.map(|s| s.to_string());
        let owned_rigctl_model: Option<String> = rigctl_model.map(|s| s.to_string());
        let stream_handle = self.stream_handle.clone();

        std::thread::spawn(move || {
            let tones = vec![(tone_freq, dot_duration)];
            let sink = Sink::try_new(&stream_handle).unwrap();
            play_morse_code(
                tones,
                &sink,
                owned_ptt_rts.as_deref(),
                owned_cw_rts.as_deref(),
                owned_rigctl_port.as_deref(),
                owned_rigctl_model.as_deref(),
            )
            .unwrap();
            sink.sleep_until_end();
        });
    }

    #[cfg(not(feature = "audio"))]
    pub fn play_nonblocking_tone(
        &self,
        _dot_duration: u32,
        _tone_freq: f32,
        ptt_rts_port: Option<&str>,
        cw_rts_port: Option<&str>,
    ) {
        error!("Error: Audio feature is disabled. Cannot play non-blocking tone.");
    }

    #[cfg(feature = "audio")]
    pub fn play_morse(
        &self,
        message: &str,
        dot_duration: u32,
        tone_freq: f32,
        ptt_rts_port: Option<&str>,
        cw_rts_port: Option<&str>,
        rigctl_port: Option<&str>,
        rigctl_model: Option<&str>,
    ) {
        let sink = Sink::try_new(&self.stream_handle).unwrap();
        let tones = morse_to_tones(message, dot_duration, tone_freq);
        let _ = play_morse_code(
            tones,
            &sink,
            ptt_rts_port,
            cw_rts_port,
            rigctl_port,
            rigctl_model,
        );
        sink.sleep_until_end();
    }

    #[cfg(feature = "audio")]
    pub fn play(
        &self,
        message: &str,
        dot_duration: u32,
        tone_freq: f32,
        ptt_rts_port: Option<&str>,
        cw_rts_port: Option<&str>,
        rigctl_port: Option<&str>,
        rigctl_model: Option<&str>,
    ) {
        let sink = Sink::try_new(&self.stream_handle).unwrap();
        let tones = encode_morse(message, dot_duration, tone_freq);
        let _ = play_morse_code(
            tones,
            &sink,
            ptt_rts_port,
            cw_rts_port,
            rigctl_port,
            rigctl_model,
        );
        sink.sleep_until_end();
    }

    #[cfg(not(feature = "audio"))]
    pub fn play(
        &self,
        _message: &str,
        _dot_duration: u32,
        _tone_freq: f32,
        ptt_rts_port: Option<&str>,
        cw_rts_port: Option<&str>,
    ) {
        error!("Error: Audio feature is disabled. Cannot play Morse code.");
    }

    #[cfg(not(feature = "audio"))]
    pub fn play_morse(
        &self,
        _message: &str,
        _dot_duration: u32,
        _tone_freq: f32,
        ptt_rts_port: Option<&str>,
        cw_rts_port: Option<&str>,
        rigctl_port: Option<&str>,
        rigctl_model: Option<&str>,
    ) {
        error!("Error: Audio feature is disabled. Cannot play Morse code.");
    }

    #[cfg(feature = "gpio")]
    pub fn gpio_morse(&self, message: &str, dot_duration: u32, pin_number: u8) {
        let tones = morse_to_tones(message, dot_duration, 333.); //frequncy is unused but must be >0
        gpio_morse_code(tones, pin_number);
    }

    #[cfg(feature = "gpio")]
    pub fn gpio(&self, message: &str, dot_duration: u32, pin_number: u8) {
        let tones = encode_morse(message, dot_duration, 333.); //frequency is unused but must be >0
        gpio_morse_code(tones, pin_number);
    }

    #[cfg(not(feature = "gpio"))]
    pub fn gpio_morse(&self, _message: &str, _dot_duration: u32, _gpio_pin: u8) {
        error!("Error: GPIO feature is disabled. Cannot play Morse code via GPIO.");
    }

    #[cfg(not(feature = "gpio"))]
    pub fn gpio(&self, _message: &str, _dot_duration: u32, _gpio_pin: u8) {
        error!("Error: GPIO feature is disabled. Cannot perform GPIO operations.");
    }

    #[cfg(feature = "gpio")]
    pub fn gpio_gap(&self, dot_duration: u32, pin_number: u8) {
        let mut pin = rppal::gpio::Gpio::new()
            .expect("Failed to access GPIO")
            .get(pin_number)
            .expect("Failed to get GPIO pin")
            .into_output();
        pin.set_low();
        sleep(Duration::from_millis(dot_duration.into()));
    }

    #[cfg(not(feature = "gpio"))]
    pub fn gpio_gap(&self, _dot_duration: u32, _gpio_pin: u8) {
        error!("Error: GPIO feature is disabled. Cannot perform GPIO gap.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_text_to_morse() {
        assert_eq!(text_to_morse("SOS"), "... --- ...");
        assert_eq!(
            text_to_morse("Hello   World 123. How are you?"),
            ".... . .-.. .-.. --- / .-- --- .-. .-.. -.. / .---- ..--- ...-- .-.-.- / .... --- .-- / .- .-. . / -.-- --- ..- ..--.."
        );
    }

    #[test]
    fn test_morse_to_tones_single_letter() {
        // A = ".-" : dot, 1-dot intra-character gap, dash. No leading/trailing gap.
        let tones = morse_to_tones(".-", 10, 600.0);
        assert_eq!(
            tones,
            vec![(600.0, 10), (0.0, 10), (600.0, 30)]
        );
    }

    #[test]
    fn test_morse_to_tones_char_gap() {
        // "AB" -> ".- -..." : exactly 3 dots of silence between A and B.
        let tones = morse_to_tones(&text_to_morse("AB"), 10, 600.0);
        assert_eq!(
            tones,
            vec![
                (600.0, 10), // A: dot
                (0.0, 10),   // intra-character gap
                (600.0, 30), // A: dash
                (0.0, 30),   // inter-character gap (3 dots)
                (600.0, 30), // B: dash
                (0.0, 10),   // intra-character gap
                (600.0, 10), // B: dot
                (0.0, 10),   // intra-character gap
                (600.0, 10), // B: dot
                (0.0, 10),   // intra-character gap
                (600.0, 10), // B: dot
            ]
        );
    }

    #[test]
    fn test_morse_to_tones_word_gap() {
        // "A B" -> ".- / -..." : exactly 7 dots of silence between A and B.
        let tones = morse_to_tones(&text_to_morse("A B"), 10, 600.0);
        assert_eq!(
            tones,
            vec![
                (600.0, 10), // A: dot
                (0.0, 10),   // intra-character gap
                (600.0, 30), // A: dash
                (0.0, 70),   // inter-word gap (7 dots)
                (600.0, 30), // B: dash
                (0.0, 10),   // intra-character gap
                (600.0, 10), // B: dot
                (0.0, 10),   // intra-character gap
                (600.0, 10), // B: dot
                (0.0, 10),   // intra-character gap
                (600.0, 10), // B: dot
            ]
        );
    }

    #[test]
    fn test_morse_to_tones_phrase_ratios() {
        // "A B C" exercises dot/dash (1:3), intra-char (1), inter-char (3) and
        // inter-word (7) gaps. Silence must only ever be 1/3/7 dots; tones must
        // only ever be 1 or 3 dots.
        let dot = 20;
        let tones = morse_to_tones(&text_to_morse("A B C"), dot, 700.0);
        let mut word_gaps = 0;
        for &(freq, dur) in &tones {
            if freq == 0.0 {
                assert!(
                    dur == dot || dur == 3 * dot || dur == 7 * dot,
                    "unexpected silence duration {dur} (dot={dot})"
                );
                if dur == 7 * dot {
                    word_gaps += 1;
                }
            } else {
                assert!(
                    dur == dot || dur == 3 * dot,
                    "unexpected tone duration {dur} (dot={dot})"
                );
            }
        }
        assert_eq!(word_gaps, 2, "expected exactly two word gaps for A B C");
    }

    #[test]
    fn test_morse_to_tones_char_gap_spacing() {
        // One or two spaces between characters are inter-character 3-dot gaps.
        let char_gap = morse_to_tones(&text_to_morse("AB"), 10, 600.0);
        assert_eq!(morse_to_tones(".- -...", 10, 600.0), char_gap);
        assert_eq!(morse_to_tones(".-  -...", 10, 600.0), char_gap);
        // Tabs/newlines (which are not three spaces) also collapse to a single
        // character gap, never producing extra or negative gaps.
        assert_eq!(morse_to_tones(".- \t -...", 10, 600.0), char_gap);
        assert_eq!(morse_to_tones(".- \n -...", 10, 600.0), char_gap);
        // Leading/trailing whitespace produces no spurious gaps.
        assert_eq!(morse_to_tones("  .- -...  ", 10, 600.0), char_gap);
    }

    #[test]
    fn test_morse_to_tones_three_space_word_separator() {
        // Three or more consecutive spaces are a word separator (7 dots),
        // exactly like `/`.
        let word_gap = morse_to_tones(&text_to_morse("A B"), 10, 600.0);
        assert_eq!(morse_to_tones(".-   -...", 10, 600.0), word_gap);
        assert_eq!(morse_to_tones(".-    -...", 10, 600.0), word_gap);
    }

    #[test]
    fn test_ramp_samples_clamping() {
        let sr = 44_100;
        // A long tone gets the full 5 ms ramp (~221 samples at 44.1 kHz).
        let long = ramp_samples(200, sr);
        assert!(
            (219..=222).contains(&long),
            "unexpected 5 ms ramp length {long}"
        );
        // A 1 ms tone can only fit a ramp of at most half its duration.
        let one_ms_total = sr / 1000;
        let short = ramp_samples(1, sr);
        assert!(short >= 1 && short <= one_ms_total / 2);
        // Degenerate zero-duration tone has no ramp.
        assert_eq!(ramp_samples(0, sr), 0);
    }

    #[test]
    fn test_raised_cosine_envelope_endpoints_and_continuity() {
        let sr = 44_100;
        let duration = 60u32;
        let total = sr * duration / 1000;
        let ramp = ramp_samples(duration, sr);
        assert!(ramp > 0 && ramp <= total / 2);

        // Envelope is exactly zero at both ends (no click).
        assert!(raised_cosine_envelope(0, total, ramp).abs() < 1e-6);
        assert!(raised_cosine_envelope(total - 1, total, ramp).abs() < 1e-6);

        // Attack reaches ~1 at its end; sustain holds exactly 1.
        let attack_end = raised_cosine_envelope(ramp - 1, total, ramp);
        assert!((attack_end - 1.0).abs() < 1e-3);
        assert_eq!(raised_cosine_envelope(ramp, total, ramp), 1.0);
        assert_eq!(raised_cosine_envelope(total - ramp - 1, total, ramp), 1.0);

        // Release begins at ~1 (continuous with sustain).
        let release_start = raised_cosine_envelope(total - ramp, total, ramp);
        assert!((release_start - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_tone_sample_count_and_zero_endpoints() {
        let sr = 44_100;
        let duration = 60u32;
        let total = (sr * duration / 1000) as usize;
        let tone = Tone {
            freq: 700.0,
            duration,
            sample_rate: sr,
            current_sample: 0,
        };
        let mut count = 0;
        let mut first: Option<f32> = None;
        let mut last = 0.0_f32;
        for sample in tone {
            if first.is_none() {
                first = Some(sample);
            }
            last = sample;
            count += 1;
        }
        assert_eq!(count, total);
        // The raised-cosine envelope is zero at both ends.
        assert_eq!(first.unwrap(), 0.0);
        assert_eq!(last, 0.0);
    }
}
