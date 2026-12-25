use crate::solve::Step;
use console::{measure_text_width, pad_str, style, Alignment, Term};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use std::path::Path;
use std::time::Duration;

pub fn progress(quiet: bool) -> Option<MultiProgress> {
    (!quiet && Term::stderr().is_term()).then(MultiProgress::new)
}

pub fn spinner(progress: Option<&MultiProgress>, name: &str, detail: &str) -> Option<ProgressBar> {
    let bar = progress?.add(ProgressBar::new_spinner());
    bar.set_style(template(
        "  {spinner:.cyan} {prefix:.bold} {msg} {elapsed_precise:.dim}",
    ));
    bar.set_prefix(format!("{name:<10}"));
    bar.set_message(detail.to_owned());
    bar.enable_steady_tick(Duration::from_millis(90));
    Some(bar)
}

fn template(s: &str) -> ProgressStyle {
    ProgressStyle::with_template(s).unwrap_or_else(|_| ProgressStyle::default_spinner())
}

pub fn download_style(known_size: bool) -> ProgressStyle {
    if known_size {
        template("  {spinner:.cyan} {prefix:.bold} [{bar:24.cyan/dim}] {bytes}/{total_bytes} ({bytes_per_sec})")
    } else {
        template("  {spinner:.cyan} {prefix:.bold} {bytes} ({bytes_per_sec})")
    }
}

fn duration(ms: u128) -> String {
    match ms {
        0..=999 => format!("{ms}ms"),
        1_000..=59_999 => format!("{:.1}s", ms as f64 / 1000.0),
        _ => format!("{}m {:02}s", ms / 60_000, ms / 1_000 % 60),
    }
}

pub fn summary(steps: &[Step], elapsed_ms: u128, path: &Path) {
    let headings = ["Step", "Status", "Discovered Result", "Time", "Artifact"];
    let mut widths = headings.map(measure_text_width);
    let mut rows = Vec::with_capacity(steps.len());
    for step in steps {
        let status = if step.status == "ok" {
            style("✓ ok").green()
        } else {
            style("✗ fail").red()
        };
        let row = [
            style(step.module).bold().to_string(),
            status.bold().to_string(),
            step.metric.clone(),
            duration(step.elapsed_ms),
            step.output
                .as_ref()
                .map_or_else(String::new, |p| p.display().to_string()),
        ];
        for (width, cell) in widths.iter_mut().zip(&row) {
            *width = (*width).max(measure_text_width(cell));
        }
        rows.push(row);
    }

    let stdout = Term::stdout();
    let columns = usize::from(stdout.size().1);
    if stdout.is_term() && widths.iter().sum::<usize>() + 3 * widths.len() + 1 > columns {
        for [name, status, metric, time, _] in rows {
            println!(
                "{}  {}  {time}",
                pad_str(&name, widths[0], Alignment::Left, None),
                status
            );
            let mut line = String::new();
            for field in metric.split(" | ") {
                if !line.is_empty() {
                    if measure_text_width(&line) + 5 + measure_text_width(field) > columns {
                        println!("  {line}");
                        line.clear();
                    } else {
                        line.push_str(" | ");
                    }
                }
                line.push_str(field);
            }
            println!("  {line}");
        }
    } else {
        let rules = widths.map(|w| "─".repeat(w + 2));
        let row = |cells: [String; 5]| {
            let line = std::array::from_fn::<_, 5, _>(|i| {
                let align = if i == 3 {
                    Alignment::Right
                } else {
                    Alignment::Left
                };
                pad_str(&cells[i], widths[i], align, None)
            })
            .join(" │ ");
            println!("│ {line} │");
        };
        println!("╭{}╮", rules.join("┬"));
        row(headings.map(|h| style(h).bold().to_string()));
        println!("├{}┤", rules.join("┼"));
        for cells in rows {
            row(cells);
        }
        println!("╰{}╯", rules.join("┴"));
    }
    println!("Completed in {} | {}", duration(elapsed_ms), path.display());
}

pub fn poem(text: &str) {
    let width = text
        .lines()
        .map(measure_text_width)
        .max()
        .unwrap_or_default();
    let stdout = Term::stdout();
    if stdout.is_term() && width + 4 > usize::from(stdout.size().1) {
        println!("\n{text}");
        return;
    }
    let title = " Poem ";
    println!(
        "\n╭─{}{}╮",
        style(title).cyan().bold(),
        "─".repeat((width + 1).saturating_sub(title.len()))
    );
    for line in text.lines() {
        println!("│ {} │", pad_str(line, width, Alignment::Left, None));
    }
    println!("╰{}╯", "─".repeat(width + 2));
}
