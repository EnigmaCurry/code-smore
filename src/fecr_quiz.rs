use crate::morse::MorsePlayer;
use crossterm::{
    cursor,
    event::{self, Event, KeyCode},
    terminal::{disable_raw_mode, enable_raw_mode},
    terminal::{Clear, ClearType},
    ExecutableCommand,
};
use rand::prelude::SliceRandom;
use std::collections::HashMap;
use std::io::{stdout, Write};
use std::time::{Duration, Instant};
use tabled::settings::style::Style;
use tabled::{Table, Tabled};
use textwrap::wrap;

#[allow(clippy::too_many_arguments)]
pub fn start_quiz(
    trials: u32,
    char_set: &str,
    dot_duration: u32,
    tone_freq: f32,
    text: bool,
    randomize: bool,
    calibration: bool,
    baseline: u32,
) {
    let paragraph = match calibration {
        true => "Calibration process.\n\nThis process will measure your native keyboard typing skills to calculate your personal output latency. A series of characters will be displayed at the same time a tone is played. Enter the characters as fast as you can.\n".to_string(),
        false => format!("Fast Enough Character Recognition quiz.\n\nMorse encoded characters will be played back to you one at a time and you must type the character you hear as soon as you recognize it.\n\nThis test will include {trials} trials. You will be timed in your response. Your reaction time is subtracted from the baseline input latency of {baseline}ms.\n")
    };

    for line in wrap(&paragraph, 70) {
        println!("{}", line);
    }
    let player = MorsePlayer::new();

    if calibration {
    } else {
        println!("Initializing audio (VVV) ...");
        player.play("VVV", dot_duration, tone_freq);
    }

    if calibration {
        println!("\nYou may stop the calibration at any time by pressing the ESC key.\nTo begin the calibration press the Enter key.");
    } else {
        println!("\nYou may stop the quiz at any time by pressing the ESC key.\nTo begin the quiz press the Enter key.");
    }

    // Enable raw mode to capture key presses
    if let Err(e) = enable_raw_mode() {
        eprintln!("Error enabling raw mode: {}", e);
        return;
    }

    loop {
        match event::read() {
            Ok(Event::Key(key_event)) => {
                match key_event.code {
                    KeyCode::Enter => {
                        // Start the quiz
                        println!("Begin!");
                        break;
                    }
                    KeyCode::Esc => {
                        // Exit the quiz
                        if calibration {
                            println!("\nCalibration process terminated.");
                        } else {
                            println!("\nQuiz terminated.");
                        }
                        if let Err(e) = disable_raw_mode() {
                            eprintln!("Error disabling raw mode: {}", e);
                        }
                        return;
                    }
                    _ => {}
                }
            }
            Ok(_e) => {
                //eprintln!("Unknown event");
            }
            Err(e) => {
                eprintln!("Error reading event: {}", e);
                break;
            }
        }
    }
    // Disable raw mode
    if let Err(e) = disable_raw_mode() {
        eprintln!("Error disabling raw mode: {}", e);
    }

    let results = reaction_time_quiz(
        &player,
        char_set,
        trials,
        dot_duration,
        tone_freq,
        text,
        randomize,
        calibration,
        if calibration { 0 } else { baseline },
    );
    print_results(
        &results,
        Duration::from_millis(dot_duration.into()),
        calibration,
        if calibration { 0 } else { baseline },
    );
}

struct QuizResult {
    prompts: Vec<char>,
    responses: Vec<Option<bool>>,
    reaction_times: Vec<Option<Duration>>,
}

#[allow(clippy::too_many_arguments)]
fn reaction_time_quiz(
    player: &MorsePlayer,
    char_set: &str,
    trials: u32,
    dot_duration: u32,
    tone_freq: f32,
    text: bool,
    randomize: bool,
    calibration: bool,
    baseline: u32,
) -> QuizResult {
    let mut prompts = Vec::new();
    let mut responses = Vec::new();
    let mut reaction_times = Vec::new();

    let mut stdout = stdout();

    // Enable raw mode to capture key presses without Enter
    if let Err(e) = enable_raw_mode() {
        eprintln!("Error enabling raw mode: {}", e);
        return QuizResult {
            prompts,
            responses,
            reaction_times,
        };
    }

    let mut rng = rand::thread_rng();

    if randomize {
        for _ in 0..trials {
            // Generate a random letter from the char set
            let target_letter = char_set.chars().collect::<Vec<_>>();
            let target_letter = target_letter
                .choose(&mut rng)
                .expect("Could not generate random character");
            prompts.push(*target_letter);
        }
    } else {
        let mut target_letters = char_set.chars().collect::<Vec<_>>();
        target_letters.shuffle(&mut rng);
        for i in 0..trials {
            prompts.push(target_letters[i as usize % target_letters.len()]);
        }
        prompts.shuffle(&mut rng);
    }
    for i in 0..trials {
        std::thread::sleep(Duration::from_millis(500));
        let target_letter: char = prompts[i as usize];
        // Clear the screen and display the letter
        stdout.execute(Clear(ClearType::All)).unwrap();
        stdout.execute(cursor::MoveTo(0, 0)).unwrap();
        if text || calibration {
            print!("Type the letter:");
            stdout.flush().unwrap();
        }

        if calibration {
            player.play_nonblocking_tone(dot_duration, tone_freq);
        } else {
            player.play(&target_letter.to_string(), dot_duration, tone_freq);
        }

        if text || calibration {
            println!(" {target_letter}");
            stdout.flush().unwrap();
        }

        // Start the timer
        let start_time = Instant::now();

        let mut is_correct = false;
        let mut key_processed = false; // Ensure unique processing per key press

        // Wait for user input (key press followed by release)
        loop {
            if let Ok(Event::Key(event)) = event::read() {
                match event.kind {
                    crossterm::event::KeyEventKind::Press if !key_processed => {
                        if let KeyCode::Char(input_char) = event.code {
                            is_correct = input_char.eq_ignore_ascii_case(&target_letter);
                            key_processed = true; // Block further processing until release
                        }
                        if event.code == KeyCode::Esc {
                            disable_raw_mode().unwrap();
                            println!("\nQuiz terminated.");
                            // Truncate prompts to the same size as `responses`:
                            if responses.len() < prompts.len() {
                                prompts.truncate(responses.len());
                            }
                            if reaction_times.len() > responses.len() {
                                reaction_times.truncate(responses.len());
                            }
                            return QuizResult {
                                prompts,
                                responses,
                                reaction_times,
                            };
                        }
                    }
                    crossterm::event::KeyEventKind::Release => {
                        key_processed = false; // Allow next key press
                    }
                    _ => {}
                }

                // Exit loop after processing a valid key
                if key_processed {
                    break;
                }
            }
        }

        // Stop the timer
        let elapsed = start_time.elapsed();
        let baseline_duration = Duration::from_millis(baseline.into());
        let clamped_duration = if elapsed > baseline_duration {
            elapsed - baseline_duration
        } else {
            Duration::from_millis(0)
        };
        reaction_times.push(Some(clamped_duration));

        responses.push(Some(is_correct));
    }

    // Disable raw mode after the quiz
    if let Err(e) = disable_raw_mode() {
        eprintln!("Error disabling raw mode: {}", e);
    }

    QuizResult {
        prompts,
        responses,
        reaction_times,
    }
}

#[derive(Tabled)]
struct SummaryRow {
    character: char,
    count: u32,
    avg_correct_time: String,
    avg_incorrect_time: String,
    times_correct: u32,
    times_incorrect: u32,
}

fn reaction_time_std_dev(times: &[Duration]) -> Duration {
    if times.len() <= 1 {
        return Duration::default();
    }
    let n = times.len() as f64;
    let mean_secs = times.iter().map(Duration::as_secs_f64).sum::<f64>() / n;
    let variance = times
        .iter()
        .map(|t| {
            let diff = t.as_secs_f64() - mean_secs;
            diff * diff
        })
        .sum::<f64>()
        / n;
    Duration::from_secs_f64(variance.max(0.0).sqrt())
}

fn grade_and_speed(
    correct: usize,
    total: usize,
    average_correct_time: Duration,
    dot_duration: Duration,
) -> (&'static str, &'static str, &'static str) {
    let percentage_correct = if total > 0 {
        (correct as f64 / total as f64) * 100.0
    } else {
        0.0
    };
    let speed_score = if correct > 0 && average_correct_time <= dot_duration {
        "Excellent"
    } else if correct > 0 && average_correct_time <= dot_duration * 2 {
        "Good"
    } else {
        "Needs Improvement"
    };

    let grade = if total > 0 && correct == total && speed_score == "Excellent" {
        "A+"
    } else if percentage_correct >= 90.0 {
        "A"
    } else if percentage_correct >= 80.0 {
        "B"
    } else if percentage_correct >= 70.0 {
        "C"
    } else if percentage_correct >= 60.0 {
        "D"
    } else {
        "F"
    };

    let message = match grade {
        "A+" => "Phenomenal! You nailed both speed and accuracy.",
        "A" if total > 0 && correct == total => {
            "Excellent work — 100% accuracy! Bring average correct reaction within 1 dit for A+."
        }
        "A" if speed_score == "Excellent" => {
            "Excellent work and sub-dit speed! Hit 100% accuracy for A+."
        }
        "A" => "Excellent work! Hit 100% accuracy within 1 dit for A+.",
        "B" => "Great job! Keep honing your skills.",
        "C" => "Good effort! Practice to improve both speed and accuracy.",
        "D" => "Keep at it! You can do better with more focus.",
        _ => "Don't give up! Consistency and practice will help.",
    };

    (grade, speed_score, message)
}

fn print_results(results: &QuizResult, dot_duration: Duration, calibration: bool, baseline: u32) {
    println!("\nTest complete!\n");
    let total = results.prompts.len();
    let correct = results
        .responses
        .iter()
        .filter_map(|&r| r)
        .filter(|&r| r)
        .count();
    let incorrect = total - correct;

    let completed_times: Vec<Duration> = results
        .reaction_times
        .iter()
        .filter_map(|&time| time)
        .collect();
    let total_time: Duration = completed_times.iter().copied().sum();
    let average_time = if total > 0 {
        total_time / total as u32
    } else {
        Duration::default()
    };
    let std_dev_time = reaction_time_std_dev(&completed_times);

    let correct_times: Vec<_> = results
        .reaction_times
        .iter()
        .filter_map(|&time| time)
        .zip(results.responses.iter())
        .filter_map(|(time, &is_correct)| {
            if is_correct.unwrap_or_default() {
                Some(time)
            } else {
                None
            }
        })
        .collect();

    let incorrect_times: Vec<_> = results
        .reaction_times
        .iter()
        .filter_map(|&time| time)
        .zip(results.responses.iter())
        .filter_map(|(time, &is_correct)| {
            if !is_correct.unwrap_or_default() {
                Some(time)
            } else {
                None
            }
        })
        .collect();

    let average_correct_time = if !correct_times.is_empty() {
        correct_times.iter().sum::<Duration>() / correct_times.len() as u32
    } else {
        Duration::default()
    };

    let average_incorrect_time = if !incorrect_times.is_empty() {
        incorrect_times.iter().sum::<Duration>() / incorrect_times.len() as u32
    } else {
        Duration::default()
    };

    // Summary output by character
    let mut character_stats: HashMap<char, (u32, Duration, Duration, u32, u32)> = HashMap::new();

    for (i, &prompt) in results.prompts.iter().enumerate() {
        let entry = character_stats.entry(prompt).or_insert((
            0,
            Duration::default(),
            Duration::default(),
            0,
            0,
        ));
        entry.0 += 1; // Increment trial count

        if let Some(res) = results.responses[i] {
            if res {
                entry.1 += results.reaction_times[i].expect("Reaction time not found");
                entry.3 += 1
            // Add to correct times
            } else {
                entry.2 += results.reaction_times[i].expect("Reaction time not found");
                entry.4 += 1
                // Add to incorrect times
            }
        }
    }

    let mut summary: Vec<SummaryRow> = character_stats
        .into_iter()
        .map(
            |(character, (count, correct_time, incorrect_time, times_correct, times_incorrect))| {
                let avg_correct_time = if times_correct > 0 {
                    format!("{}ms", (correct_time / times_correct).as_millis())
                } else {
                    "-".to_string()
                };
                let avg_incorrect_time = if times_incorrect > 0 {
                    format!("{}ms", (incorrect_time / times_incorrect).as_millis())
                } else {
                    "-".to_string()
                };

                SummaryRow {
                    character,
                    count,
                    avg_correct_time,
                    avg_incorrect_time,
                    times_correct,
                    times_incorrect,
                }
            },
        )
        .collect();

    summary.sort_by(|a, b| {
        let avg_a = a
            .avg_correct_time
            .replace("ms", "")
            .parse::<f64>()
            .unwrap_or(f64::INFINITY);
        let avg_b = b
            .avg_correct_time
            .replace("ms", "")
            .parse::<f64>()
            .unwrap_or(f64::INFINITY);

        // Sort primarily by times_incorrect, then by avg_correct_time
        (a.times_incorrect, avg_a)
            .partial_cmp(&(b.times_incorrect, avg_b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Create and style the table.
    let mut table = Table::new(&summary);
    let table = table.with(Style::rounded());

    // Highlight rows where `times_incorrect > 0`

    println!("\nCharacter Performance Summary:\n");
    println!("{}", table);

    // Overall results
    let (grade, speed_score, message) =
        grade_and_speed(correct, total, average_correct_time, dot_duration);

    println!("\nResults:");
    println!("You got {}/{} correct!", correct, total);
    println!("Number incorrect: {}", incorrect);
    println!("Average reaction time: {:.2?}", average_time);
    println!("Reaction time std dev: {:.2?}", std_dev_time);
    println!(
        "Average correct reaction time: {:.2?}",
        average_correct_time
    );
    println!(
        "Average incorrect reaction time: {:.2?}",
        average_incorrect_time
    );
    println!("Total reaction time: {:.2?}", total_time);

    if calibration {
        let average = average_time.as_millis();
        println!("\nYour calibrated baseline score is: {average}");
        println!("Provide this score as your baseline to the FECR quiz:");
        println!("\n   code-smore fecr-quiz -b {average}")
    } else {
        println!("Baseline latency subtracted: {baseline}ms");
        println!(
            "\nYour grade: {}
Speed rating: {}",
            grade, speed_score
        );
        println!("{}", message);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grade_and_speed_requires_perfect_accuracy_and_excellent_speed_for_a_plus() {
        let dot = Duration::from_millis(60);

        let (grade, speed, msg) = grade_and_speed(26, 26, Duration::from_millis(60), dot);
        assert_eq!(grade, "A+");
        assert_eq!(speed, "Excellent");
        assert!(msg.contains("Phenomenal"));

        // 96% with <= 1 dit speed is A (not A+)
        let (grade, speed, msg) = grade_and_speed(25, 26, Duration::from_millis(50), dot);
        assert_eq!(grade, "A");
        assert_eq!(speed, "Excellent");
        assert!(msg.contains("sub-dit speed"));
        assert!(msg.contains("Hit 100% accuracy for A+"));

        // 100% with Good speed (<= 2 dits) is A (not A+)
        let (grade, speed, msg) = grade_and_speed(26, 26, Duration::from_millis(90), dot);
        assert_eq!(grade, "A");
        assert_eq!(speed, "Good");
        assert!(msg.contains("100% accuracy"));
        assert!(msg.contains("within 1 dit for A+"));

        // 92% with Needs Improvement speed (> 2 dits) is A
        let (grade, speed, msg) = grade_and_speed(24, 26, Duration::from_millis(130), dot);
        assert_eq!(grade, "A");
        assert_eq!(speed, "Needs Improvement");
        assert!(msg.contains("100% accuracy within 1 dit for A+"));

        // 89.95% must be B (not F due to 89.9 gap)
        let (grade, speed, _) = grade_and_speed(1799, 2000, Duration::from_millis(40), dot);
        assert_eq!(grade, "B");
        assert_eq!(speed, "Excellent");

        // C, D, F bands
        assert_eq!(
            grade_and_speed(70, 100, Duration::from_millis(40), dot).0,
            "C"
        );
        assert_eq!(
            grade_and_speed(60, 100, Duration::from_millis(40), dot).0,
            "D"
        );
        assert_eq!(
            grade_and_speed(59, 100, Duration::from_millis(40), dot).0,
            "F"
        );

        // 0/0 and 0/5 -> F & Needs Improvement
        let (grade, speed, _) = grade_and_speed(0, 0, Duration::ZERO, dot);
        assert_eq!(grade, "F");
        assert_eq!(speed, "Needs Improvement");
        let (grade, speed, _) = grade_and_speed(0, 5, Duration::ZERO, dot);
        assert_eq!(grade, "F");
        assert_eq!(speed, "Needs Improvement");
    }

    #[test]
    fn reaction_time_std_dev_computes_population_std_dev() {
        assert_eq!(reaction_time_std_dev(&[]), Duration::ZERO);
        assert_eq!(
            reaction_time_std_dev(&[Duration::from_millis(120)]),
            Duration::ZERO
        );
        assert_eq!(
            reaction_time_std_dev(&[Duration::from_millis(100), Duration::from_millis(100)]),
            Duration::ZERO
        );

        let sd = reaction_time_std_dev(&[Duration::from_millis(100), Duration::from_millis(200)]);
        assert!((sd.as_secs_f64() - 0.05).abs() < 1e-9);

        // [10, 20, 30, 40]: mean = 25, variance = (225+25+25+225)/4 = 125, sqrt(125) ~= 11.180339887 ms
        let sd_multi = reaction_time_std_dev(&[
            Duration::from_millis(10),
            Duration::from_millis(20),
            Duration::from_millis(30),
            Duration::from_millis(40),
        ]);
        assert!((sd_multi.as_secs_f64() * 1000.0 - 125.0_f64.sqrt()).abs() < 1e-6);
    }
}
