import type { RetrievedSource } from "@/lib/schemas";

export const CITE_HREF_PREFIX = "#omni-cite-";

export interface CitationSegment {
  type: "text" | "citation";
  text: string;
  citationId?: number;
  source?: RetrievedSource;
}

interface MarkdownToken {
  isCode: boolean;
  value: string;
}

/**
 * Splits Markdown into protected code regions (fenced blocks, 4-space/tab indented
 * code blocks after blank lines, and CommonMark multi-backtick inline code spans)
 * versus prose regions eligible for inline `[n]` citation replacement.
 */
function splitMarkdownPreservingCode(markdown: string): MarkdownToken[] {
  const tokens: MarkdownToken[] = [];
  const pushToken = (isCode: boolean, chunk: string) => {
    if (!chunk) return;
    const prev = tokens[tokens.length - 1];
    if (prev && prev.isCode === isCode) {
      prev.value += chunk;
    } else {
      tokens.push({ isCode, value: chunk });
    }
  };

  let i = 0;
  let atLineStart = true;
  let prevLineBlank = true;
  let inIndentedCode = false;

  while (i < markdown.length) {
    if (atLineStart) {
      const lineEndIdx = markdown.indexOf("\n", i);
      const rawLineEnd = lineEndIdx === -1 ? markdown.length : lineEndIdx + 1;
      const lineSlice = markdown.slice(i, rawLineEnd);

      // 1. Fenced code block: up to 3 spaces + 3 or more ` or ~
      const fenceMatch = /^ {0,3}(`{3,}|~{3,})/.exec(lineSlice);
      if (fenceMatch && fenceMatch[1]) {
        const fenceSeq = fenceMatch[1];
        const fenceChar = fenceSeq[0] ?? "`";
        const fenceLen = fenceSeq.length;
        let scan = rawLineEnd;
        let closeEnd = markdown.length;

        while (scan < markdown.length) {
          const nl = markdown.indexOf("\n", scan);
          const end = nl === -1 ? markdown.length : nl + 1;
          const candidate = markdown.slice(scan, end);
          const closeRe = new RegExp(
            `^ {0,3}${fenceChar}{${fenceLen},}[ \\t]*\\r?\\n?$`
          );
          if (closeRe.test(candidate)) {
            closeEnd = end;
            break;
          }
          scan = end;
        }

        pushToken(true, markdown.slice(i, closeEnd));
        i = closeEnd;
        atLineStart = true;
        prevLineBlank = false;
        inIndentedCode = false;
        continue;
      }

      // 2. Indented code line (4 spaces or tab) following a blank line or another indented code line
      const isBlankLine = /^[ \t]*\r?\n?$/.test(lineSlice);
      const isIndented = /^(?: {4}|\t)/.test(lineSlice);
      if (isIndented && (prevLineBlank || inIndentedCode) && !isBlankLine) {
        pushToken(true, lineSlice);
        i = rawLineEnd;
        atLineStart = true;
        inIndentedCode = true;
        prevLineBlank = false;
        continue;
      }

      if (isBlankLine) {
        pushToken(inIndentedCode, lineSlice);
        i = rawLineEnd;
        atLineStart = true;
        prevLineBlank = true;
        continue;
      }

      inIndentedCode = false;
      prevLineBlank = false;
    }

    const ch = markdown[i] ?? "";
    if (ch === "\n") {
      pushToken(false, "\n");
      i += 1;
      atLineStart = true;
      continue;
    }

    atLineStart = false;

    // 3. Escaped character (e.g. \`)
    if (ch === "\\" && i + 1 < markdown.length) {
      pushToken(false, markdown.slice(i, i + 2));
      i += 2;
      continue;
    }

    // 4. CommonMark inline code span opened by k >= 1 backticks
    if (ch === "`") {
      let tickCount = 0;
      while (i + tickCount < markdown.length && markdown[i + tickCount] === "`") {
        tickCount += 1;
      }

      let cursor = i + tickCount;
      let matchedCloseEnd = -1;

      while (cursor < markdown.length) {
        // Inline code spans do not cross blank paragraph breaks (\n\n)
        if (
          markdown[cursor] === "\n" &&
          (markdown[cursor + 1] === "\n" ||
            (markdown[cursor + 1] === "\r" && markdown[cursor + 2] === "\n"))
        ) {
          break;
        }
        if (markdown[cursor] === "`") {
          let runLen = 0;
          while (
            cursor + runLen < markdown.length &&
            markdown[cursor + runLen] === "`"
          ) {
            runLen += 1;
          }
          if (runLen === tickCount) {
            matchedCloseEnd = cursor + runLen;
            break;
          }
          cursor += runLen;
          continue;
        }
        cursor += 1;
      }

      if (matchedCloseEnd !== -1) {
        pushToken(true, markdown.slice(i, matchedCloseEnd));
        i = matchedCloseEnd;
        continue;
      }

      // Unmatched backtick run -> literal text
      pushToken(false, markdown.slice(i, i + tickCount));
      i += tickCount;
      continue;
    }

    pushToken(false, ch);
    i += 1;
  }

  return tokens;
}

function findBalancedBracketEnd(text: string, openIdx: number): number {
  if (text[openIdx] !== "[") return -1;
  let depth = 0;
  for (let idx = openIdx; idx < text.length; idx += 1) {
    const c = text[idx];
    if (c === "\\") {
      idx += 1;
      continue;
    }
    if (c === "\n" && text[idx + 1] === "\n") {
      return -1;
    }
    if (c === "[") {
      depth += 1;
    } else if (c === "]") {
      depth -= 1;
      if (depth === 0) {
        return idx;
      }
    }
  }
  return -1;
}

function findBalancedParenEnd(text: string, openIdx: number): number {
  if (text[openIdx] !== "(") return -1;
  let depth = 0;
  for (let idx = openIdx; idx < text.length; idx += 1) {
    const c = text[idx];
    if (c === "\\") {
      idx += 1;
      continue;
    }
    if (c === "\n") {
      return -1;
    }
    if (c === "(") {
      depth += 1;
    } else if (c === ")") {
      depth -= 1;
      if (depth === 0) {
        return idx;
      }
    }
  }
  return -1;
}

function replaceCitationsInPlainText(
  segment: string,
  validIds: ReadonlySet<number> | null
): string {
  let out = "";
  let i = 0;

  while (i < segment.length) {
    // Protect line-start reference definitions: `   [1]: https://...`
    if (i === 0 || segment[i - 1] === "\n") {
      const defMatch = /^ {0,3}\[[^\]\n]+\]:/.exec(segment.slice(i));
      if (defMatch) {
        const nlIdx = segment.indexOf("\n", i);
        const endLine = nlIdx === -1 ? segment.length : nlIdx + 1;
        out += segment.slice(i, endLine);
        i = endLine;
        continue;
      }
    }

    const ch = segment[i] ?? "";

    // Escaped character (`\[1]` -> keep literal)
    if (ch === "\\" && i + 1 < segment.length) {
      out += segment.slice(i, i + 2);
      i += 2;
      continue;
    }

    // Markdown image syntax: `![alt](url)` or `![alt][ref]` or `![1]`
    if (ch === "!" && segment[i + 1] === "[") {
      const altClose = findBalancedBracketEnd(segment, i + 1);
      if (altClose !== -1) {
        const afterAlt = altClose + 1;
        const nextAfterAlt = segment[afterAlt] ?? "";
        if (nextAfterAlt === "(") {
          const parenClose = findBalancedParenEnd(segment, afterAlt);
          if (parenClose !== -1) {
            out += segment.slice(i, parenClose + 1);
            i = parenClose + 1;
            continue;
          }
        } else if (nextAfterAlt === "[") {
          const refClose = findBalancedBracketEnd(segment, afterAlt);
          if (refClose !== -1) {
            out += segment.slice(i, refClose + 1);
            i = refClose + 1;
            continue;
          }
        }
        out += segment.slice(i, afterAlt);
        i = afterAlt;
        continue;
      }
    }

    if (ch !== "[") {
      out += ch;
      i += 1;
      continue;
    }

    // Protect double-bracket wiki/anchor syntax `[[1]]`
    const doubleBracketMatch = /^\[\[\d{1,3}\]\]/.exec(segment.slice(i));
    if (doubleBracketMatch) {
      const tok = doubleBracketMatch[0];
      // If followed by `(`, consume `(dest)` too so pre-injected `[[1]](#omni-cite-1)` stays idempotent
      const afterDouble = i + tok.length;
      if (segment[afterDouble] === "(") {
        const parenClose = findBalancedParenEnd(segment, afterDouble);
        if (parenClose !== -1) {
          out += segment.slice(i, parenClose + 1);
          i = parenClose + 1;
          continue;
        }
      }
      out += tok;
      i = afterDouble;
      continue;
    }

    const closeIdx = findBalancedBracketEnd(segment, i);
    if (closeIdx === -1) {
      out += ch;
      i += 1;
      continue;
    }

    const afterBracketIdx = closeIdx + 1;
    const nextChar = segment[afterBracketIdx] ?? "";
    const bracketGroup = segment.slice(i, afterBracketIdx);

    // 1. Inline Markdown link `[label](url)` — including nested `[Report [1]](url)`!
    if (nextChar === "(") {
      const parenClose = findBalancedParenEnd(segment, afterBracketIdx);
      if (parenClose !== -1) {
        out += segment.slice(i, parenClose + 1);
        i = parenClose + 1;
        continue;
      }
    }

    // 2. Reference definition `[label]: url`
    if (nextChar === ":") {
      out += bracketGroup;
      i = afterBracketIdx;
      continue;
    }

    const numericMatch = /^\[(\d{1,3})\]$/.exec(bracketGroup);

    // 3. Reference-style Markdown link `[non-numeric label][1]` -> keep untouched
    if (!numericMatch) {
      if (nextChar === "[") {
        const refClose = findBalancedBracketEnd(segment, afterBracketIdx);
        if (refClose !== -1) {
          out += segment.slice(i, refClose + 1);
          i = refClose + 1;
          continue;
        }
      }
      // Non-numeric bracketed text not followed by `(` or `[` -> recurse inside inner text?
      // No: plain bracketed prose like `[Reuters [1]]` without `(url)` can safely transform inner `[1]`
      // by advancing past the outer `[` one char!
      out += "[";
      i += 1;
      continue;
    }

    // 4. Standalone or chained numeric citation `[1]` or `[1][2]`
    const numStr = numericMatch[1] ?? "";
    const citationId = Number.parseInt(numStr, 10);

    if (validIds !== null && !validIds.has(citationId)) {
      out += bracketGroup;
      i = afterBracketIdx;
      continue;
    }

    out += `[[${citationId}]](${CITE_HREF_PREFIX}${citationId})`;
    i = afterBracketIdx;
  }

  return out;
}

/**
 * Converts numeric inline citation markers like `[1]` or `[1][2]` in Markdown text
 * into safe internal anchor links (`[[1]](#omni-cite-1)`) while preserving fenced code,
 * multi-backtick inline code, indented code blocks, inline links (including nested
 * brackets `[Title [1]](url)`), reference links (`[text][1]`), and definitions.
 */
export function injectCitationAnchorLinks(
  markdown: string,
  sources: readonly RetrievedSource[]
): string {
  if (!markdown) return "";
  const validIds =
    sources.length > 0
      ? new Set<number>(sources.map((s) => s.citation_id))
      : null;

  const tokens = splitMarkdownPreservingCode(markdown);
  return tokens
    .map((tok) =>
      tok.isCode ? tok.value : replaceCitationsInPlainText(tok.value, validIds)
    )
    .join("");
}

export function extractCitationIdFromHref(
  href: string | undefined
): number | null {
  if (!href || !href.startsWith(CITE_HREF_PREFIX)) {
    return null;
  }
  const suffix = href.slice(CITE_HREF_PREFIX.length);
  if (!/^\d{1,3}$/.test(suffix)) {
    return null;
  }
  const parsed = Number.parseInt(suffix, 10);
  return Number.isSafeInteger(parsed) && parsed >= 1 ? parsed : null;
}

export function splitTextCitations(
  text: string,
  sourceMap: ReadonlyMap<number, RetrievedSource>
): CitationSegment[] {
  const segments: CitationSegment[] = [];
  const pushText = (chunk: string) => {
    if (!chunk) return;
    const prev = segments[segments.length - 1];
    if (prev && prev.type === "text") {
      prev.text += chunk;
    } else {
      segments.push({ type: "text", text: chunk });
    }
  };

  const regex = /\[(\d{1,3})\]/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(text)) !== null) {
    const numStr = match[1];
    if (!numStr) continue;
    const citationId = Number.parseInt(numStr, 10);
    const source = sourceMap.get(citationId);

    if (match.index > lastIndex) {
      pushText(text.slice(lastIndex, match.index));
    }

    if (source) {
      segments.push({
        type: "citation",
        text: match[0],
        citationId,
        source,
      });
    } else {
      pushText(match[0]);
    }
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < text.length) {
    pushText(text.slice(lastIndex));
  }
  return segments;
}
