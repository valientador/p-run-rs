//! Zero-dependency pure-Rust port of `patriotyk/ipa-uk`
//! (pinned SHA: 3faf05ec50fd4880965b6c76f8e479a4f82117f5).
//!
//! Converts stressed Ukrainian Cyrillic text (using Unicode U+0301 acute / U+0300 grave,
//! or `+` after a stressed vowel as a convenience helper) into IPA phonemes matching
//! `holos` / `ipa-uk` char-for-char.

pub const ACUTE: char = '\u{0301}';
pub const GRAVE: char = '\u{0300}';

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'ɛ' | 'ɪ' | 'u' | 'ɔ' | 'ɐ' | 'o' | 'ʊ' | 'e' | 'i')
}

fn is_basic_vowel(c: char) -> bool {
    matches!(c, 'a' | 'ɛ' | 'i' | 'ɪ' | 'u' | 'ɔ')
}

fn is_consonant_no_w(c: char) -> bool {
    matches!(
        c,
        'b' | 'd'
            | 'z'
            | 'ʒ'
            | 'ɡ'
            | 'ɦ'
            | 'm'
            | 'n'
            | 'l'
            | 'r'
            | 'p'
            | 'f'
            | 't'
            | 's'
            | 'k'
            | 'x'
            | 'ʃ'
            | 'j'
    )
}

fn is_consonant(c: char) -> bool {
    is_consonant_no_w(c) || matches!(c, 'ʋ' | 'β' | '\u{031E}' | 'w' | 'ʍ')
}

fn is_palatalizable(c: char) -> bool {
    matches!(
        c,
        't' | 'd'
            | 's'
            | 'z'
            | 'n'
            | 'l'
            | 'r'
            | 'b'
            | 'p'
            | 'ʋ'
            | 'f'
            | 'ɡ'
            | 'm'
            | 'k'
            | 'ɦ'
            | 'x'
            | 'ʃ'
            | 'ʒ'
    )
}

fn is_voiced_obstruent(c: char) -> bool {
    matches!(c, 'b' | 'd' | 'z' | 'ʒ' | 'ɡ' | 'ɦ')
}

fn is_stress(c: char) -> bool {
    matches!(c, 'ˈ' | 'ˌ')
}

fn is_stress_or_mono(c: char) -> bool {
    matches!(c, 'ˈ' | 'ˌ' | '⁀')
}

fn is_perm_syl_onset(s: &str) -> bool {
    matches!(
        s,
        "spr"
            | "str"
            | "skr"
            | "spl"
            | "skl"
            | "sp"
            | "st"
            | "sk"
            | "sf"
            | "sx"
            | "pr"
            | "br"
            | "tr"
            | "dr"
            | "kr"
            | "gr"
            | "ɦr"
            | "fr"
            | "xr"
            | "pl"
            | "bl"
            | "kl"
            | "gl"
            | "ɦl"
            | "fl"
            | "xl"
    )
}

fn decompose_grave_and_lower(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            'ѐ' | 'Ѐ' => {
                out.push('е');
                out.push(GRAVE);
            }
            'ѝ' | 'Ѝ' => {
                out.push('и');
                out.push(GRAVE);
            }
            other => {
                for lc in other.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Convert Ukrainian text (with Unicode U+0301 acute / U+0300 grave stress marks)
/// to IPA phonemes matching `ipa_uk.ipa(text, check_accent=False)`.
pub fn ipa(text: &str) -> String {
    ipa_with_options(text, false)
}

/// Same as [`ipa`], optionally applying monosyllabic stressed vowel allophones
/// (matching `ipa_uk.ipa(text, check_accent=True)` without throwing on missing accents).
pub fn ipa_with_options(text: &str, mono_stress_allophones: bool) -> String {
    let lowered = decompose_grave_and_lower(text);

    // Canonicalize whitespace (\s+ -> " ") matching Python `re.sub(r"\s+", " ", text)`
    let mut canon = String::with_capacity(lowered.len());
    let mut in_ws = false;
    for ch in lowered.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                canon.push(' ');
                in_ws = true;
            }
        } else {
            canon.push(ch);
            in_ws = false;
        }
    }

    // Split on [\s\-]+ matching Python `re.split(r"[\s\-]+", text)`
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut in_sep = false;
    for ch in canon.chars() {
        if ch.is_whitespace() || ch == '-' {
            if !in_sep {
                words.push(std::mem::take(&mut cur));
                in_sep = true;
            }
        } else {
            cur.push(ch);
            in_sep = false;
        }
    }
    words.push(cur);

    let mut pronuns = Vec::with_capacity(words.len());
    for word in words {
        pronuns.push(transcribe_word(&word, mono_stress_allophones));
    }
    pronuns.join(" ").replace('#', "")
}

/// Detect whether text contains Ukrainian Cyrillic letters (so the runtime can
/// automatically convert Cyrillic+stress via `ipa-uk`, while passing IPA through verbatim).
pub fn contains_cyrillic(text: &str) -> bool {
    text.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

fn replace_literal(s: &str, from: &str, to: &str) -> String {
    s.replace(from, to)
}

fn transcribe_word(raw_word: &str, mono_stress_allophones: bool) -> String {
    let mut s = String::with_capacity(raw_word.len() + 8);
    s.push('#');
    s.push_str(raw_word);
    s.push('#');

    // 1. Orthographic cluster simplifications (exact order from ipa_uk/__init__.py)
    for (from, to) in [
        ("нтськ", "ньськ"),
        ("стськ", "ськ"),
        ("нтст", "нст"),
        ("стч", "шч"),
        ("стд", "зд"),
        ("стс", "сː"),
        ("#зш", "#шː"),
        ("зш", "жш"),
        ("#зч", "#шч"),
        ("зч", "жч"),
    ] {
        s = replace_literal(&s, from, to);
    }

    // r"([бвгґд])\1" -> r"\1ː"
    s = collapse_doubles(&s, |c| matches!(c, 'б' | 'в' | 'г' | 'ґ' | 'д'));
    // r"([^д]+)жж" -> r"\1жː"
    s = collapse_non_d_pair(&s, 'ж');
    // r"([^д]+)зз" -> r"\1зː"
    s = collapse_non_d_pair(&s, 'з');
    // r"([йклмнпрстфхцчшщ])\1" -> r"\1ː"
    s = collapse_doubles(&s, |c| {
        matches!(
            c,
            'й' | 'к' | 'л' | 'м' | 'н' | 'п' | 'р' | 'с' | 'т' | 'ф' | 'х' | 'ц' | 'ч' | 'ш' | 'щ'
        )
    });
    s = replace_literal(&s, "дждж", "джː");
    s = replace_literal(&s, "дздз", "дзː");

    // 2. Remap ASCII apostrophe to '%'
    s = s.replace('\'', "%");

    // 3. Multi-character then single-character phonetic mappings (exact order!)
    for (from, to) in [("дзь", "d͡zʲ"), ("тьс", "t͡sʲː")] {
        s = replace_literal(&s, from, to);
    }
    for (from, to) in [
        ("дж", "d͡ʒ"),
        ("дз", "d͡z"),
        ("дс", "d͡zs"),
        ("дш", "d͡ʒʃ"),
        ("дч", "d͡ʒt͡ʃ"),
        ("дц", "d͡zt͡s"),
        ("тс", "t͡s"),
        ("тш", "t͡ʃʃ"),
        ("тч", "t͡ʃː"),
        ("тц", "t͡sː"),
    ] {
        s = replace_literal(&s, from, to);
    }
    let mut mapped = String::with_capacity(s.len() * 2);
    for ch in s.chars() {
        match ch {
            'а' => mapped.push('a'),
            'б' => mapped.push('b'),
            'в' => mapped.push('ʋ'),
            'г' => mapped.push('ɦ'),
            'ґ' => mapped.push('ɡ'),
            'д' => mapped.push('d'),
            'е' => mapped.push('ɛ'),
            'є' => mapped.push_str("jɛ"),
            'ж' => mapped.push('ʒ'),
            'з' => mapped.push('z'),
            'и' => mapped.push('ɪ'),
            'і' => mapped.push('i'),
            'ї' => mapped.push_str("ji"),
            'й' => mapped.push('j'),
            'к' => mapped.push('k'),
            'л' => mapped.push('l'),
            'м' => mapped.push('m'),
            'н' => mapped.push('n'),
            'о' => mapped.push('ɔ'),
            'п' => mapped.push('p'),
            'р' => mapped.push('r'),
            'с' => mapped.push('s'),
            'т' => mapped.push('t'),
            'у' => mapped.push('u'),
            'ф' => mapped.push('f'),
            'х' => mapped.push('x'),
            'ц' => mapped.push_str("t͡s"),
            'ч' => mapped.push_str("t͡ʃ"),
            'ш' => mapped.push('ʃ'),
            'щ' => mapped.push_str("ʃt͡ʃ"),
            'ь' => mapped.push('ʲ'),
            'ю' => mapped.push_str("ju"),
            'я' => mapped.push_str("ja"),
            '’' => mapped.push('j'),
            c if c == ACUTE => mapped.push('ˈ'),
            c if c == GRAVE => mapped.push('ˌ'),
            other => mapped.push(other),
        }
    }
    s = mapped;

    // 4. Move stress mark before vowel: ([aɛiɪuɔ])([ˈˌ]) -> \2\1
    s = move_stress_before_vowel(&s);

    // 5. Monosyllabic stress allophone marker if requested
    if mono_stress_allophones {
        let num_vowels = s.chars().filter(|&c| is_basic_vowel(c)).count();
        if num_vowels == 1 {
            let mut tmp = String::with_capacity(s.len() + 4);
            for c in s.chars() {
                if is_basic_vowel(c) {
                    tmp.push('⁀');
                }
                tmp.push(c);
            }
            s = tmp;
        }
    }

    // 6. Palatalizable consonants before /i/ or /j/
    s = palatalize_before_i(&s);
    s = palatalize_before_j(&s);
    s = replace_literal(&s, "ʲːj", "ʲː");
    s = replace_literal(&s, "st͡sʲː", "sʲt͡sʲ");
    s = replace_literal(&s, "st͡sʲ", "sʲt͡sʲ");

    // 7. Voicing assimilation before [bdzʒɡɦ]+ (exact dict order)
    for (voiceless, voiced) in [
        ("p", "b"),
        ("f", "v"),
        ("t", "d"),
        ("tʲ", "dʲ"),
        ("s", "z"),
        ("sʲ", "zʲ"),
        ("ʃ", "ʒ"),
        ("k", "ɡ"),
        ("x", "ɦ"),
        ("t͡s", "d͡z"),
        ("t͡sʲ", "d͡zʲ"),
        ("t͡ʃ", "d͡ʒ"),
        ("ʃt͡ʃ", "ʒd͡ʒ"),
    ] {
        s = apply_voicing(&s, voiceless, voiced);
    }

    // 8. Regressive palatalization (lines 293-299)
    s = regressive_palatal_any(&s, |c| matches!(c, 't' | 'd' | 's' | 'z' | 'n'));
    s = regressive_palatal_affricate(&s, "t͡sʲ");
    s = regressive_palatal_affricate(&s, "d͡zʲ");
    s = regressive_palatal_prefix_any(&s, "t͡s", "t͡sʲ");
    s = regressive_palatal_prefix_any(&s, "d͡z", "d͡zʲ");
    s = replace_literal(&s, "d͡zt͡sʲ", "d͡zʲt͡sʲ");
    s = replace_literal(&s, "t͡sd͡zʲ", "t͡sʲd͡zʲ");

    // 9. Hushing <-> hissing assimilation (lines 303-317)
    for (from, to) in [
        ("ʒt͡sʲ", "zʲt͡sʲ"),
        ("t͡ʃt͡sʲ", "t͡sʲː"),
        ("ʃt͡sʲ", "sʲt͡sʲ"),
        ("ʃsʲ", "sʲː"),
        ("zʒ", "ʒː"),
        ("sʃ", "ʃː"),
        ("zt͡ʃ", "ʒt͡ʃ"),
        ("zd͡ʒ", "ʒd͡ʒ"),
        ("t͡ʒ", "d͡ʒ"),
        ("t͡z", "d͡z"),
    ] {
        s = replace_literal(&s, from, to);
    }

    // 10. Excessive palatalization cleanup: CʲCʲCʲ -> CCʲCʲ
    s = cleanup_triple_palatal(&s);

    // 11. Unstressed vowel allophones (lines 325-331)
    s = apply_unstressed_vowel(&s, 'a', 'ɐ');
    s = apply_unstressed_vowel(&s, 'u', 'ʊ');
    s = apply_o_assimilation(&s);
    s = apply_unstressed_vowel(&s, 'ɛ', 'e');

    // Remove temporary monosyllabic stress marker
    s = s.replace('⁀', "");

    // 12. /ʋ/ and /j/ allophones (lines 340-358)
    s = vocalize_coda(&s, 'ʋ', "u̯");
    s = apply_v_before_w_context(&s);
    s = apply_v_before_voiceless(&s);
    s = vocalize_coda(&s, 'j', "i̯");
    s = apply_word_initial_j(&s);

    // 13. Remove old orthographic apostrophe marker
    s = s.replace('%', "");

    // 14. Move stress mark before syllable onset (lines 364-390)
    s = stress_rule_1(&s);
    s = stress_rule_2(&s);
    s = stress_rule_3_perm_onset(&s);
    s = stress_rule_4a(&s);
    s = stress_rule_4b(&s);
    s = stress_rule_5(&s);
    s = stress_rule_6(&s);

    // r"ʲ?ːʲ" -> "ʲː"
    s = replace_literal(&s, "ʲːʲ", "ʲː");
    s = replace_literal(&s, "ːʲ", "ʲː");

    // 15. Dark [ɫ] for non-palatal /l/: l([^ʲ]) -> ɫ\1
    s = apply_dark_l(&s);

    s
}

fn collapse_doubles(s: &str, pred: impl Fn(char) -> bool) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() && pred(chars[i]) && chars[i] == chars[i + 1] {
            out.push(chars[i]);
            out.push('ː');
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn collapse_non_d_pair(s: &str, target: char) -> String {
    // Python: r"([^д]+)жж" -> r"\1жː" (greedy match of >=1 non-'д' chars followed by target+target)
    // Equivalent to: whenever target+target appears with prev char existing and != 'д', replace with target+'ː'.
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i > 0
            && i + 1 < chars.len()
            && chars[i] == target
            && chars[i + 1] == target
            && chars[i - 1] != 'д'
        {
            out.push(target);
            out.push('ː');
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn move_stress_before_vowel(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() && is_basic_vowel(chars[i]) && is_stress(chars[i + 1]) {
            out.push(chars[i + 1]);
            out.push(chars[i]);
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn palatalize_before_i(s: &str) -> String {
    // r"({palatalizable})([ː]?)([ˈˌ⁀]?)i" -> r"\1ʲ\2\3i"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 8);
    let mut i = 0;
    while i < chars.len() {
        if is_palatalizable(chars[i]) {
            let mut j = i + 1;
            let has_len = j < chars.len() && chars[j] == 'ː';
            if has_len {
                j += 1;
            }
            let stress = if j < chars.len() && is_stress_or_mono(chars[j]) {
                let c = chars[j];
                j += 1;
                Some(c)
            } else {
                None
            };
            if j < chars.len() && chars[j] == 'i' {
                out.push(chars[i]);
                out.push('ʲ');
                if has_len {
                    out.push('ː');
                }
                if let Some(st) = stress {
                    out.push(st);
                }
                out.push('i');
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn palatalize_before_j(s: &str) -> String {
    // r"({palatalizable})([ː]?)j" -> r"\1ʲ\2"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 8);
    let mut i = 0;
    while i < chars.len() {
        if is_palatalizable(chars[i]) {
            let mut j = i + 1;
            let has_len = j < chars.len() && chars[j] == 'ː';
            if has_len {
                j += 1;
            }
            if j < chars.len() && chars[j] == 'j' {
                out.push(chars[i]);
                out.push('ʲ');
                if has_len {
                    out.push('ː');
                }
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn apply_voicing(s: &str, voiceless: &str, voiced: &str) -> String {
    // voiceless + "([bdzʒɡɦ]+)" -> voiced + \1
    let pat: Vec<char> = voiceless.chars().collect();
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + pat.len() < chars.len()
            && chars[i..i + pat.len()] == pat[..]
            && is_voiced_obstruent(chars[i + pat.len()])
        {
            out.push_str(voiced);
            let mut j = i + pat.len();
            while j < chars.len() && is_voiced_obstruent(chars[j]) {
                out.push(chars[j]);
                j += 1;
            }
            i = j;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn regressive_palatal_any(s: &str, pred: impl Fn(char) -> bool) -> String {
    // r"([tdszn])(.)ʲ" -> r"\1ʲ\2ʲ"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 4);
    let mut i = 0;
    while i < chars.len() {
        if i + 2 < chars.len()
            && pred(chars[i])
            && chars[i + 1] != '\n'
            && chars[i + 2] == 'ʲ'
        {
            out.push(chars[i]);
            out.push('ʲ');
            out.push(chars[i + 1]);
            out.push('ʲ');
            i += 3;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn regressive_palatal_affricate(s: &str, affr: &str) -> String {
    // r"([tdsznl])" + affr -> r"\1ʲ" + affr
    let pat: Vec<char> = affr.chars().collect();
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 4);
    let mut i = 0;
    while i < chars.len() {
        if i + 1 + pat.len() <= chars.len()
            && matches!(chars[i], 't' | 'd' | 's' | 'z' | 'n' | 'l')
            && chars[i + 1..i + 1 + pat.len()] == pat[..]
        {
            out.push(chars[i]);
            out.push('ʲ');
            out.push_str(affr);
            i += 1 + pat.len();
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn regressive_palatal_prefix_any(s: &str, prefix: &str, repl_prefix: &str) -> String {
    // prefix + "(.)ʲ" -> repl_prefix + "\1ʲ"
    let pat: Vec<char> = prefix.chars().collect();
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 4);
    let mut i = 0;
    while i < chars.len() {
        if i + pat.len() + 1 < chars.len()
            && chars[i..i + pat.len()] == pat[..]
            && chars[i + pat.len()] != '\n'
            && chars[i + pat.len() + 1] == 'ʲ'
        {
            out.push_str(repl_prefix);
            out.push(chars[i + pat.len()]);
            out.push('ʲ');
            i += pat.len() + 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn cleanup_triple_palatal(s: &str) -> String {
    // r"([^aɛiɪuɔ]+)ʲ([^aɛiɪuɔ]+)ʲ([^aɛiɪuɔ]+)ʲ" -> r"\1\2ʲ\3ʲ"
    // In practice matches sequences of non-basic-vowel chunks terminated by ʲ;
    // implement exact leftmost-greedy matching over non-basic-vowel runs.
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if !is_basic_vowel(chars[i]) {
            // Find the full run of non-basic-vowel chars starting at i.
            let mut end = i;
            while end < chars.len() && !is_basic_vowel(chars[end]) {
                end += 1;
            }
            let slice = &chars[i..end];
            // Collect positions of 'ʲ' inside slice
            let pal_pos: Vec<usize> = slice
                .iter()
                .enumerate()
                .filter_map(|(idx, &c)| (c == 'ʲ').then_some(idx))
                .collect();
            if pal_pos.len() >= 3 {
                // Python greedy: ([^V]+)ʲ([^V]+)ʲ([^V]+)ʲ
                // Greedy first group takes up to the 3rd-from-last ʲ (if >=1 char before it,
                // >=1 char between 1st and 2nd, >=1 char between 2nd and 3rd).
                let mut matched = None;
                let last = pal_pos[pal_pos.len() - 1];
                'outer: for p1 in pal_pos.iter().rev().skip(2).copied() {
                    if p1 == 0 {
                        continue;
                    }
                    for p2 in pal_pos.iter().rev().skip(1).copied() {
                        if p2 <= p1 + 1 || p2 >= last {
                            continue;
                        }
                        if last > p2 + 1 {
                            matched = Some((p1, last));
                            break 'outer;
                        }
                    }
                }
                if let Some((drop_idx, match_end)) = matched {
                    for (k, &c) in slice[..=match_end].iter().enumerate() {
                        if k != drop_idx {
                            out.push(c);
                        }
                    }
                    i += match_end + 1;
                    continue;
                }
            }
            for &c in slice {
                out.push(c);
            }
            i = end;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn apply_unstressed_vowel(s: &str, from: char, to: char) -> String {
    // r"([^ˈˌ⁀])" + from -> r"\1" + to
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() && !is_stress_or_mono(chars[i]) && chars[i + 1] == from {
            out.push(chars[i]);
            out.push(to);
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn apply_o_assimilation(s: &str) -> String {
    // r"ɔ([bdzʒɡɦmnlrpftskxʲʃ͡]+)([ˈˌ⁀][uiʊ])" -> r"o\1\2"
    let is_mid = |c: char| {
        matches!(
            c,
            'b' | 'd'
                | 'z'
                | 'ʒ'
                | 'ɡ'
                | 'ɦ'
                | 'm'
                | 'n'
                | 'l'
                | 'r'
                | 'p'
                | 'f'
                | 't'
                | 's'
                | 'k'
                | 'x'
                | 'ʲ'
                | 'ʃ'
                | '͡'
        )
    };
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == 'ɔ' {
            let mut j = i + 1;
            while j < chars.len() && is_mid(chars[j]) {
                j += 1;
            }
            if j > i + 1
                && j + 1 < chars.len()
                && is_stress_or_mono(chars[j])
                && matches!(chars[j + 1], 'u' | 'i' | 'ʊ')
            {
                out.push('o');
                for &c in &chars[i + 1..j + 2] {
                    out.push(c);
                }
                i = j + 2;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn vocalize_coda(s: &str, target: char, repl: &str) -> String {
    // r"({vowel})target([consonant_no_w#])" -> r"\1" + repl + r"\2"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 4);
    let mut i = 0;
    while i < chars.len() {
        if i + 2 < chars.len()
            && is_vowel(chars[i])
            && chars[i + 1] == target
            && (is_consonant_no_w(chars[i + 2]) || chars[i + 2] == '#')
        {
            out.push(chars[i]);
            out.push_str(repl);
            out.push(chars[i + 2]);
            i += 3;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn apply_v_before_w_context(s: &str) -> String {
    // r"ʋ([ˈˌ]?[ɔuoʊbdzʒɡɦmnlr])" -> r"w\1"
    let is_w_next = |c: char| {
        matches!(
            c,
            'ɔ' | 'u' | 'o' | 'ʊ' | 'b' | 'd' | 'z' | 'ʒ' | 'ɡ' | 'ɦ' | 'm' | 'n' | 'l' | 'r'
        )
    };
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == 'ʋ' {
            let mut j = i + 1;
            let stress = if j < chars.len() && is_stress(chars[j]) {
                let c = chars[j];
                j += 1;
                Some(c)
            } else {
                None
            };
            if j < chars.len() && is_w_next(chars[j]) {
                out.push('w');
                if let Some(st) = stress {
                    out.push(st);
                }
                out.push(chars[j]);
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn apply_v_before_voiceless(s: &str) -> String {
    // r"ʋ([pftskxʃ])" -> r"ʍ\1"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len()
            && chars[i] == 'ʋ'
            && matches!(chars[i + 1], 'p' | 'f' | 't' | 's' | 'k' | 'x' | 'ʃ')
        {
            out.push('ʍ');
            out.push(chars[i + 1]);
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn apply_word_initial_j(s: &str) -> String {
    // r"#j({consonant_no_w})" -> r"#i̯\1"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 2);
    let mut i = 0;
    while i < chars.len() {
        if i + 2 < chars.len()
            && chars[i] == '#'
            && chars[i + 1] == 'j'
            && is_consonant_no_w(chars[i + 2])
        {
            out.push_str("#i̯");
            out.push(chars[i + 2]);
            i += 3;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn stress_rule_1(s: &str) -> String {
    // r"([^#{vowel}]?[ʲː]*)([ˈˌ])" -> r"\2\1"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        // Try matching starting at i: optional (not '#' and not vowel), then [ʲː]*, then [ˈˌ]
        let mut j = i;
        if j < chars.len() && chars[j] != '#' && !is_vowel(chars[j]) && !is_stress(chars[j]) {
            let mut k = j + 1;
            while k < chars.len() && matches!(chars[k], 'ʲ' | 'ː') {
                k += 1;
            }
            if k < chars.len() && is_stress(chars[k]) {
                out.push(chars[k]);
                for &c in &chars[j..k] {
                    out.push(c);
                }
                i = k + 1;
                continue;
            }
        }
        // Optional first char absent: [ʲː]* followed by [ˈˌ]
        while j < chars.len() && matches!(chars[j], 'ʲ' | 'ː') {
            j += 1;
        }
        if j < chars.len() && is_stress(chars[j]) && j > i {
            out.push(chars[j]);
            for &c in &chars[i..j] {
                out.push(c);
            }
            i = j + 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn stress_rule_2(s: &str) -> String {
    // r"([^#{vowel}]͡)([ˈˌ])" -> r"\2\1"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 2 < chars.len()
            && chars[i] != '#'
            && !is_vowel(chars[i])
            && chars[i + 1] == '͡'
            && is_stress(chars[i + 2])
        {
            out.push(chars[i + 2]);
            out.push(chars[i]);
            out.push('͡');
            i += 3;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn stress_rule_3_perm_onset(s: &str) -> String {
    // r"(.)(ʲ?)({consonant})(ʲ?)([ˈˌ])({consonant})"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        let a = chars[i];
        let mut j = i + 1;
        let aj = if j < chars.len() && chars[j] == 'ʲ' {
            j += 1;
            true
        } else {
            false
        };
        if j < chars.len() && is_consonant(chars[j]) {
            let b = chars[j];
            j += 1;
            let bj = if j < chars.len() && chars[j] == 'ʲ' {
                j += 1;
                true
            } else {
                false
            };
            if j + 1 < chars.len() && is_stress(chars[j]) && is_consonant(chars[j + 1]) {
                let st = chars[j];
                let c = chars[j + 1];
                let mut k3 = String::with_capacity(6);
                k3.push(a);
                k3.push(b);
                k3.push(c);
                let mut k2 = String::with_capacity(4);
                k2.push(b);
                k2.push(c);
                if is_perm_syl_onset(&k3) {
                    out.push(st);
                    out.push(a);
                    if aj {
                        out.push('ʲ');
                    }
                    out.push(b);
                    if bj {
                        out.push('ʲ');
                    }
                    out.push(c);
                } else if is_perm_syl_onset(&k2) || c == 'j' {
                    out.push(a);
                    if aj {
                        out.push('ʲ');
                    }
                    out.push(st);
                    out.push(b);
                    if bj {
                        out.push('ʲ');
                    }
                    out.push(c);
                } else {
                    out.push(a);
                    if aj {
                        out.push('ʲ');
                    }
                    out.push(b);
                    if bj {
                        out.push('ʲ');
                    }
                    out.push(st);
                    out.push(c);
                }
                i = j + 2;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn stress_rule_4a(s: &str) -> String {
    // r"([^#{vowel}]͡)([ˈˌ])(.ʲ?j)" -> r"\2\1\3"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 3 < chars.len()
            && chars[i] != '#'
            && !is_vowel(chars[i])
            && chars[i + 1] == '͡'
            && is_stress(chars[i + 2])
        {
            let mut k = i + 4;
            let has_pal = k < chars.len() && chars[k] == 'ʲ';
            if has_pal {
                k += 1;
            }
            if k < chars.len() && chars[k] == 'j' {
                out.push(chars[i + 2]);
                out.push(chars[i]);
                out.push('͡');
                for &c in &chars[i + 3..=k] {
                    out.push(c);
                }
                i = k + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn stress_rule_4b(s: &str) -> String {
    // r"([^#{vowel}]͡)([ˈˌ])(.ʲ?)" -> r"\1\3\2"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 3 < chars.len()
            && chars[i] != '#'
            && !is_vowel(chars[i])
            && chars[i + 1] == '͡'
            && is_stress(chars[i + 2])
        {
            let mut k = i + 4;
            if k < chars.len() && chars[k] == 'ʲ' {
                k += 1;
            }
            out.push(chars[i]);
            out.push('͡');
            for &c in &chars[i + 3..k] {
                out.push(c);
            }
            out.push(chars[i + 2]);
            i = k;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn stress_rule_5(s: &str) -> String {
    // r"#([^#{vowel}]+)([ˈˌ])" -> r"#\2\1"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '#' {
            let j = i + 1;
            // Find the rightmost stress within the non-'#'/non-vowel run (greedy [^#V]+)
            let mut end = j;
            while end < chars.len() && chars[end] != '#' && !is_vowel(chars[end]) {
                end += 1;
            }
            let mut last_st = None;
            for k in (j + 1..end).rev() {
                if is_stress(chars[k]) {
                    last_st = Some(k);
                    break;
                }
            }
            if let Some(st_idx) = last_st {
                out.push('#');
                out.push(chars[st_idx]);
                for &c in &chars[j..st_idx] {
                    out.push(c);
                }
                i = st_idx + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn stress_rule_6(s: &str) -> String {
    // r"#([ui]̯)([ˈˌ])" -> r"#\2\1"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 3 < chars.len()
            && chars[i] == '#'
            && matches!(chars[i + 1], 'u' | 'i')
            && chars[i + 2] == '\u{032F}'
            && is_stress(chars[i + 3])
        {
            out.push('#');
            out.push(chars[i + 3]);
            out.push(chars[i + 1]);
            out.push('\u{032F}');
            i += 4;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn apply_dark_l(s: &str) -> String {
    // r"l([^ʲ])" -> r"ɫ\1"
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() && chars[i] == 'l' && chars[i + 1] != 'ʲ' {
            out.push('ɫ');
            out.push(chars[i + 1]);
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}
