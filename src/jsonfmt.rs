//! Tiny, zero-dependency, correctly-escaped JSON object line formatter.
//!
//! `receive --json` emits one compact JSON object per line (NDJSON).  This
//! module builds those lines without pulling in `serde_json`, keeping
//! `Cargo.lock` untouched.

use crate::ml_decoder::{SignalMetrics, TimedToken};

/// Escape a string for inclusion inside a JSON double-quoted string.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Format an `f64` with a fixed number of fractional digits (no trailing noise).
pub fn fmt_f64(v: f64, precision: usize) -> String {
    let mut s = format!("{:.*}", precision, v);
    // Normalise `-0.0` → `0.0`.
    if s == "-0.0" {
        s = "0.0".to_string();
    }
    s
}

/// An incremental JSON object builder that appends fields in call order.
pub struct JsonObject {
    buf: String,
    first: bool,
}

impl JsonObject {
    pub fn new() -> Self {
        Self {
            buf: String::from("{"),
            first: true,
        }
    }

    #[inline]
    fn comma(&mut self) {
        if !self.first {
            self.buf.push(',');
        }
        self.first = false;
    }

    pub fn str(&mut self, key: &str, value: &str) {
        self.comma();
        self.buf.push('"');
        self.buf.push_str(key);
        self.buf.push_str("\":\"");
        self.buf.push_str(&json_escape(value));
        self.buf.push('"');
    }

    pub fn num(&mut self, key: &str, value: f64, precision: usize) {
        self.comma();
        self.buf.push('"');
        self.buf.push_str(key);
        self.buf.push_str("\":");
        self.buf.push_str(&fmt_f64(value, precision));
    }

    pub fn u32(&mut self, key: &str, value: u32) {
        self.comma();
        self.buf.push('"');
        self.buf.push_str(key);
        self.buf.push_str("\":");
        self.buf.push_str(&value.to_string());
    }

    pub fn bool(&mut self, key: &str, value: bool) {
        self.comma();
        self.buf.push('"');
        self.buf.push_str(key);
        self.buf.push_str("\":");
        self.buf.push_str(if value { "true" } else { "false" });
    }

    /// `[["C",1.25],["Q",1.81]]`
    pub fn timed(&mut self, key: &str, tokens: &[TimedToken]) {
        self.comma();
        let list: Vec<String> = tokens
            .iter()
            .map(|(text, at)| format!("[\"{}\",{}]", json_escape(text), fmt_f64(*at, 2)))
            .collect();
        self.buf.push_str(&format!("\"{key}\":[{}]", list.join(",")));
    }

    pub fn finish(self) -> String {
        let mut s = self.buf;
        s.push('}');
        s
    }
}

impl Default for JsonObject {
    fn default() -> Self {
        Self::new()
    }
}

/// The kind of NDJSON event to render.
#[derive(Clone, Copy, Debug)]
pub enum EventKind<'a> {
    Preview(&'a str),
    /// The text, its pieces with the time each was keyed, and the time of the
    /// newest audio (so that a reader knows how long ago that was).
    Committed(&'a str, &'a [TimedToken], f64),
    End,
}

/// Render one NDJSON event line:
/// `{"t":…, …"preview"/"committed"/"end"…, "confidence":…, "tone_hz":…,
/// "snr_db":…, "wpm":…, "rst":…}`.
///
/// `confidence`, `tone_hz`, `snr_db`, `wpm` and `rst` are omitted cleanly when
/// `None` (no `null` clutter).
pub fn render_event(
    t: f32,
    kind: EventKind<'_>,
    confidence: Option<f32>,
    metrics: Option<&SignalMetrics>,
) -> String {
    let mut o = JsonObject::new();
    o.num("t", t as f64, 1);
    match kind {
        EventKind::Preview(s) => o.str("preview", s),
        EventKind::Committed(s, tokens, now) => {
            o.str("committed", s);
            o.num("now", now, 2);
            o.timed("tokens", tokens);
        }
        EventKind::End => o.bool("end", true),
    }
    if let Some(c) = confidence {
        o.num("confidence", c as f64, 2);
    }
    if let Some(m) = metrics {
        if let Some(v) = m.tone_hz {
            o.num("tone_hz", v as f64, 1);
        }
        if let Some(v) = m.snr_db {
            o.num("snr_db", v as f64, 1);
        }
        if let Some(v) = m.wpm {
            o.u32("wpm", v);
        }
        if let Some(r) = &m.rst {
            o.str("rst", r);
        }
    }
    o.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escaping() {
        assert_eq!(json_escape("abc"), "abc");
        assert_eq!(json_escape("a\"b"), "a\\\"b");
        assert_eq!(json_escape("a\\b"), "a\\\\b");
        assert_eq!(json_escape("a\nb\tc"), "a\\nb\\tc");
        assert_eq!(json_escape("\u{01}"), "\\u0001");
    }

    #[test]
    fn object_ordering_and_numbers() {
        let mut o = JsonObject::new();
        o.num("t", 12.4, 1);
        o.str("preview", "CQ DE \"AI\"");
        o.num("confidence", 0.91, 2);
        o.u32("wpm", 18);
        let s = o.finish();
        assert_eq!(
            s,
            "{\"t\":12.4,\"preview\":\"CQ DE \\\"AI\\\"\",\"confidence\":0.91,\"wpm\":18}"
        );
    }

    #[test]
    fn event_omits_none() {
        let metrics = SignalMetrics::default();
        let s = render_event(19.2, EventKind::End, None, Some(&metrics));
        assert_eq!(s, "{\"t\":19.2,\"end\":true}");
    }

    #[test]
    fn committed_has_times() {
        let tokens = [("K".to_string(), 1.254), ("<SK>".to_string(), 1.9)];
        let s = render_event(7.2, EventKind::Committed("K<SK>", &tokens, 8.41), None, None);
        assert_eq!(
            s,
            "{\"t\":7.2,\"committed\":\"K<SK>\",\"now\":8.41,\"tokens\":[[\"K\",1.25],[\"<SK>\",1.90]]}"
        );
    }

    #[test]
    fn fmt_negative_zero() {
        assert_eq!(fmt_f64(-0.0, 1), "0.0");
        assert_eq!(fmt_f64(600.0, 1), "600.0");
        assert_eq!(fmt_f64(0.91, 2), "0.91");
    }
}
