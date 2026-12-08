use crate::format::Unicode;
use crate::{Error, Result};

const LANGS: &[&str] = &[
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
];

pub(crate) fn chunks(text: &str, lang: &str) -> Result<Vec<String>> {
    if !LANGS.contains(&lang) {
        return Err(Error::new(format!("unsupported language {lang:?}")));
    }
    let limit = if matches!(lang, "ko" | "ja") {
        120
    } else {
        300
    };
    let mut chunks = Vec::new();
    let mut words = String::new();
    let mut length = 0;
    for line in text.lines() {
        if line.trim().is_empty() && !words.is_empty() {
            chunks.push(std::mem::take(&mut words));
            length = 0;
        }
        for word in line.split_whitespace() {
            let size = word.chars().count();
            if !words.is_empty() && length + 1 + size > limit {
                chunks.push(std::mem::take(&mut words));
                length = 0;
            }
            if !words.is_empty() {
                words.push(' ');
                length += 1;
            }
            if size > limit {
                for ch in word.chars() {
                    if length == limit {
                        chunks.push(std::mem::take(&mut words));
                        length = 0;
                    }
                    words.push(ch);
                    length += 1;
                }
            } else {
                words.push_str(word);
                length += size;
            }
        }
    }
    if !words.is_empty() {
        chunks.push(words);
    }
    if chunks.is_empty() {
        return Err(Error::new("text is empty"));
    }
    Ok(chunks)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StreamPiece {
    pub(crate) text: String,
    pub(crate) pause_ms: u32,
}

const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "st", "inc", "ltd", "fig", "no",
    "e.g", "i.e", "т.д", "т.п", "н.е",
];

fn is_cjk_sentence_end(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？')
}

fn is_sentence_end(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '…' | '。' | '！' | '？' | '؟' | '।')
}

fn is_closing_wrapper(ch: char) -> bool {
    matches!(
        ch,
        '"' | '\'' | '”' | '’' | ')' | ']' | '}' | '»' | '」' | '』' | '】' | '〉' | '》' | '›'
    )
}

fn is_clause_break(ch: char) -> bool {
    matches!(ch, ',' | ';' | ':' | '—' | '–' | '、' | '，' | '；' | '：')
}

fn has_pronounceable_char(s: &str) -> bool {
    s.chars().any(|c| c.is_alphanumeric())
}

fn ends_with_abbreviation(prefix: &str) -> bool {
    let trimmed = prefix.trim_end_matches('.');
    let token = trimmed
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\'' | '«' | '“'))
        .next()
        .unwrap_or("");
    if token.is_empty() {
        return false;
    }
    let lower = token.to_lowercase();
    ABBREVIATIONS.contains(&lower.as_str())
}

/// Split text into sentence-aware streaming pieces tuned for low TTFA.
/// Keeps existing `chunks()` untouched so batch `synthesize()` stays bit-identical.
pub(crate) fn stream_chunks(text: &str, lang: &str) -> Result<Vec<StreamPiece>> {
    if !LANGS.contains(&lang) {
        return Err(Error::new(format!("unsupported language {lang:?}")));
    }
    let cjk = matches!(lang, "ko" | "ja");
    let max_limit: usize = if cjk { 120 } else { 300 };
    let first_clause_limit: usize = if cjk { 50 } else { 120 };
    let min_clause: usize = if cjk { 12 } else { 28 };

    let mut raw_pieces: Vec<StreamPiece> = Vec::new();
    let lines: Vec<&str> = text.lines().collect();

    for (line_idx, raw_line) in lines.iter().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            if let Some(last) = raw_pieces.last_mut() {
                last.pause_ms = last.pause_ms.max(280);
            }
            continue;
        }
        let chars: Vec<char> = line.chars().collect();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            if is_sentence_end(ch) {
                let prev = i.checked_sub(1).map(|k| chars[k]);
                let next = chars.get(i + 1).copied();
                // Guard decimals / versions like 3.14 or v0.2.0.
                let is_decimal = ch == '.'
                    && prev.is_some_and(|c| c.is_ascii_digit())
                    && next.is_some_and(|c| c.is_ascii_digit());
                if is_decimal {
                    i += 1;
                    continue;
                }
                // Consume consecutive terminators (..., ?!, !!) and closing quotes/parens.
                let mut end = i + 1;
                while end < chars.len() && is_sentence_end(chars[end]) {
                    end += 1;
                }
                while end < chars.len() && is_closing_wrapper(chars[end]) {
                    end += 1;
                }
                let boundary_ok = is_cjk_sentence_end(ch)
                    || end >= chars.len()
                    || chars[end].is_whitespace();
                if boundary_ok {
                    let candidate: String = chars[start..end].iter().collect();
                    let is_abbr = ch == '.'
                        && end == i + 1
                        && end < chars.len()
                        && ends_with_abbreviation(&candidate);
                    if !is_abbr && has_pronounceable_char(&candidate) {
                        let trimmed = candidate.trim();
                        if !trimmed.is_empty() {
                            raw_pieces.push(StreamPiece {
                                text: trimmed.to_string(),
                                pause_ms: 220,
                            });
                        }
                        start = end;
                        while start < chars.len() && chars[start].is_whitespace() {
                            start += 1;
                        }
                        i = start;
                        continue;
                    }
                }
            }
            i += 1;
        }
        if start < chars.len() {
            let tail: String = chars[start..].iter().collect();
            let trimmed = tail.trim();
            if !trimmed.is_empty() {
                if has_pronounceable_char(trimmed) {
                    let is_para_end = lines
                        .get(line_idx + 1)
                        .is_some_and(|next_line| next_line.trim().is_empty());
                    raw_pieces.push(StreamPiece {
                        text: trimmed.to_string(),
                        pause_ms: if is_para_end { 280 } else { 220 },
                    });
                } else if let Some(last) = raw_pieces.last_mut() {
                    last.text.push_str(trimmed);
                }
            }
        }
    }

    if raw_pieces.is_empty() {
        return Err(Error::new("text is empty"));
    }

    // Split any overlong sentence at clause, word, or char boundaries (stricter on chunk 0 for TTFA).
    let mut pieces: Vec<StreamPiece> = Vec::with_capacity(raw_pieces.len());
    for raw in raw_pieces {
        let mut remaining = raw.text.as_str();
        let final_pause = raw.pause_ms;
        while !remaining.is_empty() {
            let char_count = remaining.chars().count();
            let soft_limit = if pieces.is_empty() {
                first_clause_limit
            } else {
                max_limit
            };
            if char_count <= soft_limit {
                pieces.push(StreamPiece {
                    text: remaining.trim().to_string(),
                    pause_ms: final_pause,
                });
                break;
            }
            // Find best split point up to max_limit (or soft_limit for first chunk clause split).
            let search_limit = if pieces.is_empty() && char_count > first_clause_limit {
                first_clause_limit.min(max_limit)
            } else {
                max_limit
            };
            let char_indices: Vec<(usize, char)> = remaining.char_indices().collect();
            let cap = search_limit.min(char_indices.len());

            // 1. Prefer clause break punctuation (after min_clause).
            let mut split_at: Option<(usize, u32)> = None;
            for idx in (min_clause..cap).rev() {
                let (_, ch) = char_indices[idx];
                if is_clause_break(ch) {
                    let next_idx = idx + 1;
                    let ok = matches!(ch, '、' | '，' | '；' | '：')
                        || next_idx >= char_indices.len()
                        || char_indices[next_idx].1.is_whitespace();
                    if ok {
                        let byte_end = char_indices
                            .get(next_idx)
                            .map_or(remaining.len(), |&(b, _)| b);
                        if has_pronounceable_char(&remaining[..byte_end]) {
                            split_at = Some((byte_end, 80));
                            break;
                        }
                    }
                }
            }

            // 2. If still over max_limit (or no clause found on first chunk > max_limit), split on whitespace.
            if split_at.is_none() && char_count > max_limit {
                let hard_cap = max_limit.min(char_indices.len());
                for idx in (1..hard_cap).rev() {
                    if char_indices[idx].1.is_whitespace() {
                        let byte_end = char_indices[idx].0;
                        if has_pronounceable_char(&remaining[..byte_end]) {
                            split_at = Some((byte_end, 40));
                            break;
                        }
                    }
                }
                // 3. Fallback: hard character split (e.g. long CJK phrase without punctuation).
                if split_at.is_none() {
                    let byte_end = char_indices
                        .get(hard_cap)
                        .map_or(remaining.len(), |&(b, _)| b);
                    split_at = Some((byte_end, 40));
                }
            }

            if let Some((byte_end, pause)) = split_at {
                let head = remaining[..byte_end].trim();
                let tail = remaining[byte_end..].trim();
                if !head.is_empty() && has_pronounceable_char(head) {
                    pieces.push(StreamPiece {
                        text: head.to_string(),
                        pause_ms: if tail.is_empty() { final_pause } else { pause },
                    });
                }
                remaining = tail;
            } else {
                // First chunk exceeded first_clause_limit but has no clause break and fits in max_limit.
                pieces.push(StreamPiece {
                    text: remaining.trim().to_string(),
                    pause_ms: final_pause,
                });
                break;
            }
        }
    }

    if let Some(last) = pieces.last_mut() {
        last.pause_ms = 0;
    }
    if pieces.is_empty() {
        return Err(Error::new("text is empty"));
    }
    Ok(pieces)
}

fn nfkd(text: &str, unicode: &Unicode) -> String {
    let mut points = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let code = ch as u32;
        if (0xac00..=0xd7a3).contains(&code) {
            let index = code - 0xac00;
            points.push(0x1100 + index / 588);
            points.push(0x1161 + index % 588 / 28);
            if !index.is_multiple_of(28) {
                points.push(0x11a7 + index % 28);
            }
        } else if let Ok(i) = unicode
            .decompositions
            .binary_search_by_key(&code, |&(c, _)| c)
        {
            points.extend_from_slice(&unicode.decompositions[i].1);
        } else {
            points.push(code);
        }
    }
    let rank = |code: u32| {
        unicode
            .combining
            .binary_search_by_key(&code, |&(c, _)| c)
            .map_or(0, |i| unicode.combining[i].1)
    };
    let mut start = 0;
    for i in 0..points.len() {
        if rank(points[i]) == 0 {
            points[start..i].sort_by_key(|&code| rank(code));
            start = i + 1;
        }
    }
    points[start..].sort_by_key(|&code| rank(code));
    points.into_iter().filter_map(char::from_u32).collect()
}

pub(crate) fn tokenize(text: &str, lang: &str, unicode: &Unicode) -> Result<Vec<i64>> {
    let mut cleaned = String::new();
    for c in nfkd(text, unicode).chars() {
        let c = match c {
            '\u{1f1e6}'..='\u{1f1ff}'
            | '\u{1f300}'..='\u{1f64f}'
            | '\u{1f680}'..='\u{1faff}'
            | '\u{2600}'..='\u{27bf}'
            | '©'
            | '\\' => continue,
            '–' | '‑' | '—' => '-',
            '_' | '[' | ']' | '|' | '/' | '#' | '→' | '←' => ' ',
            '“' | '”' => '"',
            '‘' | '’' | '´' | '`' => '\'',
            c => c,
        };
        cleaned.push(c);
    }
    cleaned = cleaned
        .replace('@', " at ")
        .replace("e.g.,", "for example, ")
        .replace("i.e.,", "that is, ");
    for c in [',', '.', '!', '?', ';', ':', '\''] {
        cleaned = cleaned.replace(&format!(" {c}"), &c.to_string());
    }
    let mut prev = '\0';
    cleaned.retain(|c| {
        let keep = c != prev || !matches!(c, '"' | '\'' | '`');
        prev = c;
        keep
    });
    let mut cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.is_empty() {
        return Err(Error::new("text has no pronounceable characters"));
    }
    if !cleaned.ends_with([
        '.', '!', '?', ';', ':', ',', '\'', '"', ')', ']', '}', '…', '。', '」', '』', '】', '〉',
        '》', '›', '»',
    ]) {
        cleaned.push('.');
    }
    let tagged = format!("<{lang}>{cleaned}</{lang}>");
    Ok(tagged
        .chars()
        .map(|c| i64::from(*unicode.index.get(c as usize).unwrap_or(&-1)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_chunks_splits_sentences_and_guards_decimals_abbreviations_and_urls() {
        let pieces = stream_chunks(
            "Привіт, світе! Версія v0.2.0 працює за 3.14 с. Dr. Smith uses github.com daily.",
            "uk",
        )
        .unwrap();
        assert_eq!(pieces.len(), 3);
        assert_eq!(pieces[0].text, "Привіт, світе!");
        assert_eq!(pieces[0].pause_ms, 220);
        assert_eq!(pieces[1].text, "Версія v0.2.0 працює за 3.14 с.");
        assert_eq!(pieces[1].pause_ms, 220);
        assert_eq!(pieces[2].text, "Dr. Smith uses github.com daily.");
        assert_eq!(pieces[2].pause_ms, 0);
    }

    #[test]
    fn stream_chunks_handles_cjk_punctuation_and_paragraphs() {
        let pieces = stream_chunks("こんにちは。今日は良い天気ですね！\n\nまた明日。", "ja").unwrap();
        assert_eq!(pieces.len(), 3);
        assert_eq!(pieces[0].text, "こんにちは。");
        assert_eq!(pieces[1].text, "今日は良い天気ですね！");
        assert_eq!(pieces[1].pause_ms, 280);
        assert_eq!(pieces[2].text, "また明日。");
        assert_eq!(pieces[2].pause_ms, 0);
    }

    #[test]
    fn stream_chunks_splits_long_first_sentence_on_clause_for_low_ttfa() {
        let long = "When the streaming engine starts synthesizing a very long opening sentence, it should emit the first natural clause early, so playback begins quickly without waiting for the end of the paragraph.";
        let pieces = stream_chunks(long, "en").unwrap();
        assert!(pieces.len() >= 2, "expected clause split: {pieces:?}");
        assert!(pieces[0].text.ends_with(','), "first chunk: {:?}", pieces[0]);
        assert_eq!(pieces[0].pause_ms, 80);
        assert_eq!(pieces.last().unwrap().pause_ms, 0);
    }

    #[test]
    fn stream_chunks_rejects_empty_and_preserves_quotes() {
        assert!(stream_chunks("   \n\t  ", "en").is_err());
        let pieces = stream_chunks("He said \"Hello!\" Then he left.", "en").unwrap();
        assert_eq!(pieces.len(), 2);
        assert_eq!(pieces[0].text, "He said \"Hello!\"");
        assert_eq!(pieces[1].text, "Then he left.");
    }
}
