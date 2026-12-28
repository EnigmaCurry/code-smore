//! What the app would copy from a recording: cargo run --release --example decode [--lock HZ] FILE.wav...
use code_smore_receiver::Receiver;

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let lock = args.next_if(|a| a == "--lock").and_then(|_| args.next()).map(|hz| hz.parse().expect("a pitch in Hz"));
    for path in args {
        let mut wav = hound::WavReader::open(&path).expect("a 16 bit WAV file");
        let spec = wav.spec();
        let pcm: Vec<f32> =
            wav.samples::<i16>().step_by(spec.channels as usize).map(|s| s.unwrap() as f32 / 32768.0).collect();
        let mut r = Receiver::new(spec.sample_rate).unwrap();
        r.lock(lock, 120.0);
        let (start, mut text) = (std::time::Instant::now(), String::new());
        for piece in pcm.chunks(spec.sample_rate as usize / 10) {
            let c = r.push(piece);
            if std::env::var("PITCH").is_ok() {
                c.tokens.iter().for_each(|t| print!("{}{} ", t.0, t.2.map_or("?".into(), |p| format!("{p:.0}"))));
            }
            text += &c.text();
            if c.end && !text.ends_with('\n') && !text.is_empty() {
                text.push('\n');
            }
        }
        text += &r.finish().text();
        let seconds = pcm.len() as f32 / spec.sample_rate as f32;
        println!("== {path}: {seconds:.0} s, {:.0} times real time\n{}", seconds / start.elapsed().as_secs_f32(), text.trim());
    }
}
