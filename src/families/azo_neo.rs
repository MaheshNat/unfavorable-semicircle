use crate::error::{Result, UfscError};
use crate::signal::sha256_hex;
use crate::transforms::is_text_ascii;
use serde::Serialize;
use std::borrow::Cow;

type Color = [u8; 3];

/// A hex digit takes one of 16 evenly spaced levels in an 8-bit channel.
const LEVEL: u8 = 16;
const CHANNELS: [char; 3] = ['R', 'G', 'B'];
/// Padding a slower video to 30 fps repeats at least one frame in every 30.
const MAX_CADENCE: usize = 30;
/// Windows-1252 leaves these bytes undefined.
const CP1252_GAPS: [u8; 5] = [0x81, 0x8d, 0x8f, 0x90, 0x9d];

#[derive(Serialize)]
pub struct Cadence {
    /// One frame in this many repeats the frame before it.
    pub period: usize,
    pub phase: usize,
}

#[derive(Serialize)]
pub struct Rival {
    pub order: String,
    pub line_end_pairing: f64,
    /// Share of plain ASCII bytes. Not part of the pass rule.
    pub ascii_share: f64,
}

#[derive(Serialize)]
pub struct Book {
    pub title: Option<String>,
    pub author: Option<String>,
    /// A closing line somewhere after the header repeats the title.
    pub closing_line_names_title: bool,
    pub bytes: usize,
    pub sha256: String,
    pub encoding: &'static str,
    /// What the book's own header says. It can disagree with the bytes.
    pub declared_encoding: Option<String>,
    pub frames: usize,
    pub order: String,
    pub cadence: Option<Cadence>,
    /// Largest distance from a level. Eight is halfway to the next one.
    pub worst_deviation: u8,
    pub line_end_pairing: f64,
    pub ascii_share: f64,
    pub stray_control_bytes: usize,
    pub digits_swapped: Rival,
    pub rival_orders: Vec<Rival>,
    /// How often the busiest slot repeats once the real repeats are set aside.
    pub best_rival_repeat_share: f64,
    /// Best line end pairing after dropping the wrong frame in each group.
    pub wrong_phase_pairing: Option<f64>,
}

impl Book {
    pub fn passed(&self) -> bool {
        self.worst_deviation < LEVEL / 2
            && self.stray_control_bytes == 0
            && self.encoding != "unknown"
            && self.line_end_pairing == 1.0
            && self.title.is_some()
            && self.author.is_some()
            && self.closing_line_names_title
            && self
                .rival_orders
                .iter()
                .chain([&self.digits_swapped])
                .all(|r| r.line_end_pairing < self.line_end_pairing)
            && self
                .wrong_phase_pairing
                .is_none_or(|p| p < self.line_end_pairing)
    }
}

fn digit(value: u8) -> u8 {
    (value.saturating_add(LEVEL / 2) / LEVEL).min(15)
}

// Text files end each line with CR LF. Any mistake in the order of the
// digits or the frames splits these pairs or removes them.
fn line_end_pairing(bytes: &[u8]) -> f64 {
    let count = |b| bytes.iter().filter(|&&x| x == b).count();
    let ends = count(b'\r').max(count(b'\n'));
    if ends == 0 {
        return 0.0;
    }
    bytes.windows(2).filter(|w| w == b"\r\n").count() as f64 / ends as f64
}

fn order_name((high, low): (usize, usize)) -> String {
    [CHANNELS[high], CHANNELS[low]].iter().collect()
}

fn read(digits: &[Color], (high, low): (usize, usize)) -> Vec<u8> {
    digits.iter().map(|d| (d[high] << 4) | d[low]).collect()
}

fn rival(digits: &[Color], order: (usize, usize)) -> Rival {
    let bytes = read(digits, order);
    Rival {
        order: order_name(order),
        line_end_pairing: line_end_pairing(&bytes),
        ascii_share: bytes.iter().filter(|&&b| is_text_ascii(b)).count() as f64
            / bytes.len().max(1) as f64,
    }
}

fn drop_slot(digits: &[Color], period: usize, phase: usize) -> Vec<Color> {
    digits
        .iter()
        .enumerate()
        .filter(|(i, _)| i % period != phase)
        .map(|(_, &d)| d)
        .collect()
}

// Double letters and runs of spaces repeat now and then. A padded video
// repeats in the same slot of every group.
fn find_cadence(digits: &[Color]) -> (Option<Cadence>, f64) {
    let repeats: Vec<bool> = digits.windows(2).map(|w| w[0] == w[1]).collect();
    let share = |period: usize, phase: usize| {
        let slot = (1..digits.len()).filter(|i| i % period == phase);
        let (hits, total) = slot.fold((0usize, 0usize), |(h, n), i| {
            (h + usize::from(repeats[i - 1]), n + 1)
        });
        hits as f64 / total.max(1) as f64
    };
    let slots = || (2..=MAX_CADENCE).flat_map(|p| (0..p).map(move |phase| (p, phase)));
    let found = slots()
        .find(|&(p, phase)| share(p, phase) == 1.0)
        .map(|(period, phase)| Cadence { period, phase });
    let best_rival = match &found {
        Some(c) => (0..c.period)
            .filter(|&phase| phase != c.phase)
            .map(|phase| share(c.period, phase))
            .fold(0.0, f64::max),
        None => slots()
            .map(|(p, phase)| share(p, phase))
            .fold(0.0, f64::max),
    };
    (found, best_rival)
}

fn encoding(bytes: &[u8]) -> &'static str {
    if bytes.is_ascii() {
        "ASCII"
    } else if std::str::from_utf8(bytes).is_ok() {
        "UTF-8"
    } else if !bytes.iter().any(|b| CP1252_GAPS.contains(b)) {
        "Windows-1252"
    } else {
        "unknown"
    }
}

fn header_field(lines: &[Cow<str>], name: &str) -> Option<String> {
    lines
        .iter()
        .take_while(|line| !line.starts_with("*** START OF"))
        .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

pub fn decode(colors: &[Color]) -> Result<Book> {
    if colors.len() < 2 * MAX_CADENCE {
        return Err(UfscError::InsufficientSamples {
            required: 2 * MAX_CADENCE,
            actual: colors.len(),
        });
    }
    let digits: Vec<Color> = colors.iter().map(|c| c.map(digit)).collect();
    let (lit, dark): (Vec<usize>, Vec<usize>) =
        (0..3).partition(|&ch| digits.iter().any(|d| d[ch] != 0));
    let (&[a, b], &[unused]) = (lit.as_slice(), dark.as_slice()) else {
        return Err(UfscError::InvalidFormat(format!(
            "expected digits in two color channels, found {}",
            lit.len()
        )));
    };
    let worst_deviation = colors
        .iter()
        .zip(&digits)
        .flat_map(|(c, d)| c.iter().zip(d).map(|(&v, &d)| v.abs_diff(d * LEVEL)))
        .max()
        .unwrap_or(0);

    let (cadence, best_rival_repeat_share) = find_cadence(&digits);
    let kept = match &cadence {
        Some(c) => drop_slot(&digits, c.period, c.phase),
        None => digits.clone(),
    };
    let (forward, backward) = (rival(&kept, (a, b)), rival(&kept, (b, a)));
    let (order, best, digits_swapped) = if forward.line_end_pairing >= backward.line_end_pairing {
        ((a, b), forward, backward)
    } else {
        ((b, a), backward, forward)
    };
    let rival_orders = [(a, unused), (b, unused), (unused, a), (unused, b)]
        .map(|order| rival(&kept, order))
        .into();
    // Dropping the frame just before a repeat leaves the same text, so that
    // slot can't serve as a control.
    let wrong_phase_pairing = cadence.as_ref().and_then(|c| {
        (0..c.period)
            .filter(|&phase| phase != c.phase && (phase + 1) % c.period != c.phase)
            .map(|phase| line_end_pairing(&read(&drop_slot(&digits, c.period, phase), order)))
            .reduce(f64::max)
    });

    let text = read(&kept, order);
    let lines: Vec<Cow<str>> = text
        .split(|&b| b == b'\n')
        .map(|line| String::from_utf8_lossy(line.strip_suffix(b"\r").unwrap_or(line)))
        .collect();
    let title = header_field(&lines, "Title");
    let closing_line_names_title = title.as_ref().is_some_and(|title| {
        let title = title.to_uppercase();
        lines
            .iter()
            .any(|l| l.starts_with("*** END OF") && l.to_uppercase().contains(&title))
    });
    Ok(Book {
        author: header_field(&lines, "Author"),
        declared_encoding: header_field(&lines, "Character set encoding"),
        title,
        closing_line_names_title,
        bytes: text.len(),
        sha256: sha256_hex(&text),
        encoding: encoding(&text),
        frames: colors.len(),
        order: best.order,
        cadence,
        worst_deviation,
        line_end_pairing: best.line_end_pairing,
        ascii_share: best.ascii_share,
        stray_control_bytes: text
            .iter()
            .filter(|&&b| b.is_ascii_control() && !is_text_ascii(b))
            .count(),
        digits_swapped,
        rival_orders,
        best_rival_repeat_share,
        wrong_phase_pairing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page() -> Vec<u8> {
        let mut text = String::from("Title: Field Notes\r\n\r\nAuthor: A. Walker\r\n\r\n");
        text.push_str("*** START OF FIELD NOTES ***\r\n");
        for i in 0..200 {
            text.push_str(&format!(
                "Day {i}: rain on the hill, then a clear night.\r\n"
            ));
        }
        text.push_str("*** END OF FIELD NOTES ***");
        text.into_bytes()
    }

    fn paint(bytes: &[u8], high: usize, low: usize) -> Vec<Color> {
        bytes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let mut color = [0; 3];
                color[high] = (b >> 4) * LEVEL + (i % 3) as u8;
                color[low] = (b & 15) * LEVEL + (i % 4) as u8;
                color
            })
            .collect()
    }

    fn pad(colors: &[Color], source: usize) -> Vec<Color> {
        colors
            .chunks(source)
            .flat_map(|group| {
                let repeat = (group.len() == source).then(|| group[source - 1]);
                group.iter().copied().chain(repeat)
            })
            .collect()
    }

    #[test]
    fn reads_a_padded_page_in_either_channel_order() -> Result<()> {
        for (high, low, name) in [(2, 1, "BG"), (1, 2, "GB")] {
            let book = decode(&pad(&paint(&page(), high, low), 4))?;
            assert_eq!(book.sha256, sha256_hex(&page()));
            assert_eq!(book.order, name);
            assert_eq!(book.title.as_deref(), Some("Field Notes"));
            assert_eq!(book.author.as_deref(), Some("A. Walker"));
            assert_eq!(book.cadence.as_ref().map(|c| c.period), Some(5));
            assert!(book.passed());
        }
        Ok(())
    }

    #[test]
    fn keeps_every_frame_when_none_are_padding() -> Result<()> {
        let mut text = page();
        text.extend(b"\r\n\x93Good night.\x94");
        let book = decode(&paint(&text, 0, 1))?;
        assert_eq!(book.sha256, sha256_hex(&text));
        assert!(book.cadence.is_none());
        assert_eq!(book.encoding, "Windows-1252");
        assert!(book.passed());
        Ok(())
    }

    #[test]
    fn rejects_shuffled_frames() -> Result<()> {
        let page = page();
        // 7 shares no factor with the length, so this visits every byte once.
        let len = page.len() - usize::from(page.len() % 7 == 0);
        let shuffled: Vec<u8> = (0..len).map(|i| page[i * 7 % len]).collect();
        assert!(!decode(&paint(&shuffled, 0, 2))?.passed());
        Ok(())
    }

    #[test]
    fn rejects_a_picture_with_three_live_channels() {
        let colors: Vec<Color> = (0..600u32)
            .map(|i| [i, i * 7, i * 13].map(|v| (v % 256) as u8))
            .collect();
        assert!(decode(&colors).is_err());
    }
}
