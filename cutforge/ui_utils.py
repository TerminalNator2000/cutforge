"""Shared Studio UI JavaScript utilities and auditable UI scope sweeper (v2.9.1).

Loaded via `<script src="/static/ui-utils.js"></script>` BEFORE every Studio page script so
canonical helpers (`escapeHtml`, `fmtClock`, `fmtBytes`) live in one shared place with zero
per-page duplicates.
"""

from __future__ import annotations

import re
from typing import Any


SHARED_UI_UTILS_URL = "/static/ui-utils.js"

SHARED_UI_UTILS_JS = """/* CutForge Studio Shared UI Utilities (v2.9.1) */
"use strict";

function escapeHtml(val) {
  return String(val == null ? "" : val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtClock(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  const m = String(Math.floor(total / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return m + ":" + s;
}

function fmtBytes(n) {
  if (!n || n <= 0) return "0 B";
  if (n >= 1000000) return (n / 1000000).toFixed(2) + " MB";
  if (n >= 1000) return (n / 1000).toFixed(1) + " KB";
  return n + " B";
}

if (typeof window !== "undefined") {
  window.escapeHtml = escapeHtml;
  window.fmtClock = fmtClock;
  window.fmtBytes = fmtBytes;
}
"""


_JS_BUILTINS_AND_KEYWORDS: frozenset[str] = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "return",
        "new",
        "typeof",
        "await",
        "async",
        "of",
        "function",
        "String",
        "Number",
        "Boolean",
        "Array",
        "Object",
        "JSON",
        "Math",
        "Date",
        "Image",
        "Uint8Array",
        "Error",
        "Promise",
        "URL",
        "URLSearchParams",
        "FormData",
        "FileReader",
        "AudioContext",
        "webkitAudioContext",
        "MediaRecorder",
        "Blob",
        "Set",
        "Map",
        "btoa",
        "atob",
        "encodeURIComponent",
        "decodeURIComponent",
        "parseInt",
        "parseFloat",
        "isNaN",
        "setInterval",
        "clearInterval",
        "setTimeout",
        "clearTimeout",
        "requestAnimationFrame",
        "cancelAnimationFrame",
        "fetch",
        "alert",
        "confirm",
        "prompt",
    }
)


def _strip_js_literals_and_comments(js: str) -> str:
    """Strip comments, string literals, and regex literals while preserving `${...}` code."""
    out: list[str] = []
    i = 0
    n = len(js)
    stack: list[str] = ["code"]
    brace_depth: list[int] = [0]
    prev_sig = ""

    while i < n:
        st = stack[-1]
        ch = js[i]

        if st == "tpl":
            if ch == "\\":
                i += 2
                continue
            if ch == "`":
                stack.pop()
                brace_depth.pop()
                out.append(" ")
                prev_sig = "`"
                i += 1
                continue
            if ch == "$" and i + 1 < n and js[i + 1] == "{":
                stack.append("expr")
                brace_depth.append(1)
                out.append(" ")
                prev_sig = "{"
                i += 2
                continue
            i += 1
            continue

        # Line comment
        if ch == "/" and i + 1 < n and js[i + 1] == "/":
            while i < n and js[i] != "\n":
                i += 1
            continue
        # Block comment
        if ch == "/" and i + 1 < n and js[i + 1] == "*":
            i += 2
            while i + 1 < n and not (js[i] == "*" and js[i + 1] == "/"):
                i += 1
            i += 2
            continue
        # Regex literal (heuristic: `/` after operator/delimiter/start, not identifier/`)`/`]`)
        if ch == "/" and prev_sig in ("", "(", ",", "=", ":", "[", "!", "&", "|", "?", ";", "{", "}", "\n"):
            i += 1
            in_class = False
            while i < n and js[i] != "\n":
                if js[i] == "\\":
                    i += 2
                    continue
                if js[i] == "[":
                    in_class = True
                elif js[i] == "]":
                    in_class = False
                elif js[i] == "/" and not in_class:
                    i += 1
                    while i < n and js[i].isalpha():
                        i += 1
                    break
                i += 1
            out.append(" ")
            prev_sig = "r"
            continue
        # Quoted string literal
        if ch in ("'", '"'):
            q = ch
            i += 1
            while i < n:
                if js[i] == "\\":
                    i += 2
                    continue
                if js[i] == q:
                    i += 1
                    break
                i += 1
            out.append(" ")
            prev_sig = q
            continue
        # Template literal start
        if ch == "`":
            stack.append("tpl")
            brace_depth.append(0)
            out.append(" ")
            i += 1
            continue

        if st == "expr":
            if ch == "{":
                brace_depth[-1] += 1
            elif ch == "}":
                brace_depth[-1] -= 1
                if brace_depth[-1] == 0:
                    stack.pop()
                    brace_depth.pop()
                    out.append(" ")
                    prev_sig = "}"
                    i += 1
                    continue

        out.append(ch)
        if not ch.isspace():
            prev_sig = ch
        i += 1

    return "".join(out)


def audit_ui_script_scope(html: str, shared_js: str = SHARED_UI_UTILS_JS) -> dict[str, Any]:
    """Audit all inline script function calls against shared + page-defined identifiers and DOM IDs."""
    # Verify shared script tag is loaded BEFORE the inline <script>
    shared_tag_pos = html.find(f'<script src="{SHARED_UI_UTILS_URL}"></script>')
    inline_pos = html.find("<script>")
    shared_loaded_before = shared_tag_pos != -1 and inline_pos != -1 and shared_tag_pos < inline_pos

    inline_script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0] if inline_pos != -1 else ""
    shared_code = _strip_js_literals_and_comments(shared_js)
    page_code = _strip_js_literals_and_comments(inline_script)

    shared_defs = set(re.findall(r"(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\(", shared_code))
    page_fn_defs = set(re.findall(r"(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\(", page_code))
    page_var_defs = set(re.findall(r"\b(?:const|let|var)\s+([A-Za-z_]\w*)\b", page_code))

    duplicates = sorted(shared_defs & page_fn_defs)
    all_defined = shared_defs | page_fn_defs | page_var_defs

    called = sorted(set(re.findall(r"(?<![.\w$])([A-Za-z_]\w*)\s*\(", page_code)))
    unresolved = sorted(c for c in called if c not in all_defined and c not in _JS_BUILTINS_AND_KEYWORDS)

    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', inline_script))
    missing_dom_ids = sorted(js_ids - html_ids)

    return {
        "shared_loaded_before": shared_loaded_before,
        "shared_functions": sorted(shared_defs),
        "page_functions": sorted(page_fn_defs),
        "duplicate_helpers": duplicates,
        "called_free_identifiers": called,
        "unresolved_calls": unresolved,
        "missing_dom_ids": missing_dom_ids,
        "ok": shared_loaded_before and not duplicates and not unresolved and not missing_dom_ids,
    }
