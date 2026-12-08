const ABBREVIATIONS = new Set([
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "st", "inc", "ltd", "fig", "no",
    "e.g", "i.e", "т.д", "т.п", "н.е",
]);

const SENTENCE_END = /[.!?…。！？؟।]/;
const CJK_SENTENCE_END = /[。！？]/;
const CLOSING_WRAPPER = /["'”’)\]}»」』】〉》›]/;
const CLAUSE_BREAK = /[,;:—–、，；：]/;
const PRONOUNCEABLE = /[\p{L}\p{N}]/u;

function isWhitespace(ch) {
    return ch !== undefined && /\s/.test(ch);
}

function endsWithAbbreviation(prefix) {
    const trimmed = prefix.replace(/\.+$/, "");
    const parts = trimmed.split(/[\s(["'«“]/);
    const token = parts[parts.length - 1] ?? "";
    return token.length > 0 && ABBREVIATIONS.has(token.toLowerCase());
}

/**
 * Adaptive incremental sentence/clause segmenter for LLM token streams.
 * Emits a shorter first phrase for low TTFA, then full natural sentences,
 * guarding decimals, versions, URLs, abbreviations, and CJK punctuation.
 */
export class IncrementalSegmenter {
    #buffer = "";
    #emitted = 0;
    #maxLimit;
    #firstClauseLimit;
    #minClause;

    constructor({ language = "uk" } = {}) {
        const cjk = language === "ko" || language === "ja";
        this.#maxLimit = cjk ? 120 : 300;
        this.#firstClauseLimit = cjk ? 45 : 100;
        this.#minClause = cjk ? 10 : 24;
    }

    push(delta) {
        if (typeof delta !== "string" || delta.length === 0) return [];
        this.#buffer += delta;
        return this.#drain(false);
    }

    flush() {
        return this.#drain(true);
    }

    reset() {
        this.#buffer = "";
        this.#emitted = 0;
    }

    #emit(segment, out) {
        const text = segment.trim();
        if (text && PRONOUNCEABLE.test(text)) {
            out.push(text);
            this.#emitted += 1;
        }
    }

    #drain(finalFlush) {
        const out = [];
        while (this.#buffer.length > 0) {
            this.#buffer = this.#buffer.replace(/^\s+/, "");
            if (!this.#buffer) break;

            const chars = Array.from(this.#buffer);
            const cut = this.#findSentenceCut(chars, finalFlush);
            if (cut > 0) {
                const head = chars.slice(0, cut).join("");
                this.#buffer = chars.slice(cut).join("");
                this.#emit(head, out);
                continue;
            }

            const softLimit = this.#emitted === 0 ? this.#firstClauseLimit : this.#maxLimit;
            if (chars.length > softLimit) {
                const clauseCut = this.#findClauseCut(chars, Math.min(softLimit, this.#maxLimit));
                if (clauseCut > 0) {
                    const head = chars.slice(0, clauseCut).join("");
                    this.#buffer = chars.slice(clauseCut).join("");
                    this.#emit(head, out);
                    continue;
                }
            }

            if (chars.length > this.#maxLimit) {
                let wordCut = 0;
                for (let i = this.#maxLimit - 1; i >= 1; i--) {
                    if (isWhitespace(chars[i])) {
                        wordCut = i;
                        break;
                    }
                }
                const hardCut = wordCut > 0 ? wordCut : this.#maxLimit;
                const head = chars.slice(0, hardCut).join("");
                this.#buffer = chars.slice(hardCut).join("");
                this.#emit(head, out);
                continue;
            }

            if (finalFlush) {
                const rest = this.#buffer;
                this.#buffer = "";
                this.#emit(rest, out);
            }
            break;
        }
        return out;
    }

    #findSentenceCut(chars, finalFlush) {
        for (let i = 0; i < chars.length; i++) {
            const ch = chars[i];
            if (ch === "\n") {
                const candidate = chars.slice(0, i).join("");
                if (PRONOUNCEABLE.test(candidate)) return i + 1;
                continue;
            }
            if (!SENTENCE_END.test(ch)) continue;
            const prev = i > 0 ? chars[i - 1] : undefined;
            const next = chars[i + 1];
            // Guard decimals and version strings like 3.14 or v0.2.0.
            if (ch === "." && prev !== undefined && /[0-9]/.test(prev) && next !== undefined && /[0-9]/.test(next)) {
                continue;
            }
            let end = i + 1;
            while (end < chars.length && SENTENCE_END.test(chars[end])) end++;
            while (end < chars.length && CLOSING_WRAPPER.test(chars[end])) end++;

            const atEnd = end >= chars.length;
            const boundaryOk = CJK_SENTENCE_END.test(ch)
                || isWhitespace(chars[end])
                || (finalFlush && atEnd);
            // If we're not flushing and an ASCII terminator sits at the very end of the buffer,
            // wait for the next token so we don't split "3." + "14" or "Dr." + " Smith".
            if (!boundaryOk) continue;

            const candidate = chars.slice(0, end).join("");
            if (ch === "." && end === i + 1 && !atEnd && endsWithAbbreviation(candidate)) {
                continue;
            }
            if (PRONOUNCEABLE.test(candidate)) return end;
        }
        return 0;
    }

    #findClauseCut(chars, limit) {
        const cap = Math.min(limit, chars.length);
        for (let i = cap - 1; i >= this.#minClause; i--) {
            const ch = chars[i];
            if (!CLAUSE_BREAK.test(ch)) continue;
            const next = chars[i + 1];
            const ok = /[、，；：]/.test(ch) || next === undefined || isWhitespace(next);
            if (!ok) continue;
            const candidate = chars.slice(0, i + 1).join("");
            if (PRONOUNCEABLE.test(candidate)) return i + 1;
        }
        return 0;
    }
}
