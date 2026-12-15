"""Read and check the answers of the AI reviewers (plain code, no AI).

extract_json(text)       the one JSON object in a model's answer. Models sometimes put text around it or wrap it
                         in ```json ... ``` fences; that is accepted. Anything else (no object, two different
                         objects, broken or cut-off JSON, a list instead of an object) is refused with a readable
                         reason, which the stage sends back to the model in a "format retry".
schema_errors(obj, schema)   what is wrong with the answer's shape, one readable line per problem, each starting
                         with where in the answer it is (e.g. "criteria[2].answer: 'maybe' is not one of [...]").
quote_found(quote, text) whether a quote given by a model really is in the paper's text (so invented quotes are
                         flagged). The comparison uses only letters and digits, because the PDF text often
                         differs from what a model writes in ways that do not matter: words glued together by
                         the PDF ("VariantsofViTareevaluated"), line breaks, hyphenation at line ends, ligatures
                         ("ﬁ"), superscript marks ("10^{6}"), unknown symbols ("�"), spaces and punctuation.
quote_page(quote, pages) the first page that contains the quote.
"""
import json
import re
import unicodedata
from functools import lru_cache

# --- the JSON object in an answer --------------------------------------------------------------------------------
_SHOW = 60   # characters of the answer shown around a JSON error


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(f'the key "{key}" appears twice in the same object')
        out[key] = value
    return out


def _no_constants(name):
    raise ValueError(f"{name} is not allowed in JSON (write a number or null)")


_DECODER = json.JSONDecoder(object_pairs_hook=_no_duplicates, parse_constant=_no_constants)


def _closing_brace(text, start):
    """Index of the "}" that closes the "{" at text[start], or -1 if it is never closed (strings are skipped)."""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _where(text, pos):
    line = text.count("\n", 0, pos) + 1
    column = pos - (text.rfind("\n", 0, pos) + 1) + 1
    around = text[max(0, pos - _SHOW // 2): pos + _SHOW // 2].replace("\n", " ")
    return f"line {line}, column {column}, near «{around}»"


def _decode_error(text, start, error):
    if isinstance(error, json.JSONDecodeError):
        return f"{error.msg} (at {_where(text, error.pos)})"
    return f"{error} (in the object starting at {_where(text, start)})"


def extract_json(text):
    """The JSON object in a model's answer, as a dict.

    Accepted: the object alone; inside ```json ... ``` fences; with text before or after it.
    Refused (ValueError with a readable reason): an empty answer, no object, an object that is not valid JSON or
    is cut off, two different objects, a JSON list or other value instead of an object, a key given twice in the
    same object, NaN/Infinity."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The answer is empty: there is no JSON object in it")
    text = text.lstrip("\ufeff")
    objects, other_json, first_error = [], [], None
    i, n = 0, len(text)
    while i < n:
        j_obj, j_list = text.find("{", i), text.find("[", i)
        candidates = [j for j in (j_obj, j_list) if j >= 0]
        if not candidates:
            break
        j = min(candidates)
        if text[j] == "[":
            # a JSON list: noted (an answer that is only a list is refused below) and skipped as a whole, so the
            # objects inside it are never taken for the answer; "[" in ordinary text ("[1]", "[see]") is passed over
            try:
                value, end = _DECODER.raw_decode(text, j)
            except ValueError:
                i = j + 1
                continue
            if any(isinstance(v, dict) for v in value):
                other_json.append("a list")
            i = end
            continue
        try:
            value, end = _DECODER.raw_decode(text, j)
        except ValueError as e:
            close = _closing_brace(text, j)
            if close < 0:   # never closed: the answer was cut off (or a lone "{" in the text)
                first_error = first_error or ("cut", _decode_error(text, j, e))
                break
            # not valid JSON: skip the whole {...}, so objects nested inside it are not taken for the answer
            first_error = first_error or ("invalid", _decode_error(text, j, e))
            i = close + 1
            continue
        objects.append(value)
        i = end

    distinct = []
    for obj in objects:
        if obj not in distinct:
            distinct.append(obj)
    if len(distinct) == 1 and not (first_error and first_error[0] == "cut"):
        return distinct[0]
    if len(distinct) > 1:
        raise ValueError(f"The answer contains {len(distinct)} different JSON objects; it must contain exactly one")
    if distinct:   # one complete object and one cut off
        raise ValueError("The answer contains a complete JSON object and a second one that is cut off: "
                         f"{first_error[1]}")
    if first_error:
        kind, detail = first_error
        if kind == "cut":
            raise ValueError("The JSON object is incomplete: a '{' is never closed with '}' (the answer may have "
                             f"been cut off): {detail}")
        raise ValueError(f"The JSON object is not valid JSON: {detail}")
    if other_json:
        raise ValueError("The answer is a JSON list, not a JSON object {...}")
    stripped = re.sub(r"^```[A-Za-z]*\s*|\s*```$", "", text.strip())
    try:
        value = json.loads(stripped)
    except ValueError:
        raise ValueError("No JSON object {...} was found in the answer") from None
    kind = {list: "a list", str: "a text", bool: "true/false", type(None): "null"}.get(type(value), "a number")
    raise ValueError(f"The answer is JSON, but {kind}, not an object {{...}}")


# --- schema check -------------------------------------------------------------------------------------------------
_MAX_MESSAGE = 300


def json_path(parts):
    """["criteria", 2, "answer"] -> "criteria[2].answer"; [] -> "top level"."""
    out = ""
    for p in parts:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out or "top level"


def _sort_key(error):
    return tuple((0, p, "") if isinstance(p, int) else (1, 0, str(p)) for p in error.absolute_path), error.message


def schema_errors(obj, schema):
    """Problems with the shape of obj under a JSON schema (Draft 2020-12), as readable lines "<where>: <problem>",
    e.g. "criteria[2].answer: 'maybe' is not one of ['yes', 'no', 'unclear']". [] if obj follows the schema.
    Raises ValueError if the schema itself is not a valid schema (a settings problem, not the model's)."""
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as e:
        raise ValueError(f"The JSON schema is not valid: {e.message} (at {json_path(list(e.absolute_path))})") from None
    validator = Draft202012Validator(schema)
    out = []
    for error in sorted(validator.iter_errors(obj), key=_sort_key):
        message = error.message
        if len(message) > _MAX_MESSAGE:
            message = message[: _MAX_MESSAGE - 1] + "…"
        line = f"{json_path(list(error.absolute_path))}: {message}"
        if line not in out:
            out.append(line)
    return out


# --- quotes -------------------------------------------------------------------------------------------------------
_SUPERSCRIPT_MARKS = re.compile(r"\^\{|\}")
_SUPERSCRIPT_GROUP = re.compile(r"\^\{[^{}\n]{0,40}\}")                     # "^{55}", "^{a,b}"
_BRACKET_CITATION = re.compile(r"\[\s*\d{1,4}(?:\s*[-–—,;]\s*\d{1,4})*\s*\]")   # "[12]", "[3, 4]", "[5–7]"
# an ellipsis: "...", "…", ". . .", "[...]", "(…)"
ELLIPSIS = re.compile(r"[\[(]\s*(?:…|(?:\.\s*){3,})\s*[\])]|…|\.(?:\s*\.){2,}")


def normalize_for_match(s):
    """The letters and digits of s only, in lower case (NFKC, casefold, superscript marks "^{" "}" removed).
    So glued words, line breaks, hyphenation, spaces, punctuation and ligatures do not matter."""
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = _SUPERSCRIPT_MARKS.sub("", s)
    return "".join(ch for ch in s if ch.isalnum())


def _ascii_letters(s):
    """A looser form, tried second: accents and every non-Latin letter or symbol removed ("µL" -> "l", "café" ->
    "cafe"), so a symbol the PDF text lost ("5 �L" where the paper shows "5 µL") does not hide a real quote."""
    s = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", str(s))).casefold()
    s = _SUPERSCRIPT_MARKS.sub("", s)
    return "".join(ch for ch in s if ch.isascii() and ch.isalnum())


@lru_cache(maxsize=16)
def _text_forms(text):
    """The paper text in each form a quote is compared with: as it is; without superscript groups (reference
    numbers such as "^{55}" that a model leaves out); without bracketed reference numbers ("[12]"); without both."""
    no_sup = _SUPERSCRIPT_GROUP.sub("", text)
    variants = (text, no_sup, _BRACKET_CITATION.sub("", text), _BRACKET_CITATION.sub("", no_sup))
    forms = []
    for norm in (normalize_for_match, _ascii_letters):
        for variant in dict.fromkeys(variants):
            forms.append((norm, norm(variant)))
    return tuple(forms)


def _quote_min_chars():
    import review_settings
    return review_settings.section("ai_calls")["quote_min_chars"]


def _parts_in_order(parts, haystack):
    pos = 0
    for part in parts:
        k = haystack.find(part, pos)
        if k < 0:
            return False
        pos = k + len(part)
    return True


def quote_found(quote, text, min_chars=None):
    """Is the quote in the text? Only letters and digits are compared (see normalize_for_match).

    None   the quote is empty, or too short to check: fewer than min_chars letters and digits (default: the
           setting quote_min_chars). With an ellipsis ("...", "…"), the quote is split there and only the parts
           with at least min_chars letters and digits are checked; None if there is no such part.
    True   the quote (every checked part, in order) is in the text.
    False  it is not: the model may have invented or reworded it."""
    if not isinstance(quote, str):
        return None
    if min_chars is None:
        min_chars = _quote_min_chars()
    min_chars = max(1, int(min_chars))
    if len(normalize_for_match(quote)) < min_chars:
        return None
    raw_parts = [p for p in ELLIPSIS.split(quote) if len(normalize_for_match(p)) >= min_chars]
    if not raw_parts:
        return None
    if not isinstance(text, str) or not text:
        return False
    for norm, haystack in _text_forms(text):
        parts = [norm(p) for p in raw_parts]
        if all(parts) and _parts_in_order(parts, haystack):
            return True
    return False


def quote_page(quote, pages, min_chars=None):
    """The number of the first page whose text contains the quote; pages = [(page_number, text), ...].
    A quote that runs over a page break counts for the page where it starts. None if the quote is not found
    (or is too short to check)."""
    pages = list(pages)
    for number, text in pages:
        if quote_found(quote, text, min_chars):
            return number
    for (number, text), (_, following) in zip(pages, pages[1:]):
        if quote_found(quote, f"{text}\n{following}", min_chars):
            return number
    return None
