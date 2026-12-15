"""Tests for helpers/ai_output.py: finding the JSON object in a model's answer, the schema check, and the
quote check against the paper text (robust to how PDF text looks). Synthetic texts only."""
import json

import pytest

import ai_output as ao
import review_settings

OBJ = {"paper_id": "R00001", "decision": "include", "criteria": [{"code": "E1", "answer": "yes"}]}
TEXT = json.dumps(OBJ)


# =====================================================================================================================
# extract_json
# =====================================================================================================================
@pytest.mark.parametrize("answer", [
    TEXT,
    f"  \n{TEXT}\n ",
    f"```json\n{TEXT}\n```",
    f"```JSON\n{TEXT}\n```",
    f"```\n{TEXT}\n```",
    f"Here is my assessment:\n```json\n{json.dumps(OBJ, indent=2)}\n```\nLet me know if you need more.",
    f"Sure! {TEXT} Hope this helps.",
    f"﻿{TEXT}",
    f"```json\n{TEXT}",                                # opening fence, no closing fence
    f"{TEXT}\n\nNote: criterion {{E3}} was hard to judge.",   # a stray {...} after the object is ignored
    f"See [1] and [E2, E3] first.\n{TEXT}",            # brackets in the text are not JSON lists of objects
    f"{TEXT}\n```json\n{TEXT}\n```",                   # the same object twice
])
def test_extract_json_accepts(answer):
    assert ao.extract_json(answer) == OBJ


def test_nested_braces_and_brackets_inside_strings():
    obj = {"quote": "the set {a, b} and \"x}\" [1] ```", "notes": "{not json} [", "n": [1, {"k": "}"}]}
    assert ao.extract_json(f"answer: {json.dumps(obj)} done") == obj


def test_unicode_is_kept():
    obj = {"quote": "5 µL of E. coli – 97.5 % ≥ baseline", "ok": True, "x": None}
    assert ao.extract_json(json.dumps(obj, ensure_ascii=False)) == obj


@pytest.mark.parametrize("answer, message", [
    ("", "empty"),
    ("   \n", "empty"),
    (None, "empty"),
    ("I think the paper should be included.", "No JSON object"),
    ("Sorry, here is my answer: {not json", "incomplete"),
    ('{"paper_id": "R1", "criteria": [{"code": "E1", "answer": "yes"}, {"code": "E2"', "incomplete"),
    ('```json\n{"paper_id": "R1", "decision": "incl', "cut off"),
    ('{"a": 1, "b": 2,}', "not valid JSON"),
    ("{'a': 1}", "not valid JSON"),
    ('{"a": 1} {"b": 2}', "2 different JSON objects"),
    ('{"a": 1}\n{"a": 2}', "exactly one"),
    ('[{"a": 1}]', "JSON list"),
    ('```json\n[{"a": 1}, {"b": 2}]\n```', "JSON list"),
    ("[1, 2, 3]", "but a list"),
    ("42", "but a number"),
    ('"just text"', "but a text"),
    ("null", "but null"),
    ("true", "but true/false"),
    ('{"a": NaN}', "NaN is not allowed"),
    ('{"a": Infinity}', "not allowed"),
    ('{"a": 1, "a": 2}', 'the key "a" appears twice'),
    ('{"a": 1} and then {"b": ', "cut off"),
    ("{“a”: 1}", "not valid JSON"),                    # curly quotes
])
def test_extract_json_refuses_with_a_reason(answer, message):
    with pytest.raises(ValueError, match=message):
        ao.extract_json(answer)


def test_inner_objects_of_a_broken_answer_are_never_returned():
    # the outer object is invalid (trailing comma) but contains a valid inner object: refuse, do not return the inner one
    with pytest.raises(ValueError, match="not valid JSON"):
        ao.extract_json('{"paper_id": "R1", "criteria": [{"code": "E1", "answer": "yes"}],}')
    with pytest.raises(ValueError, match="incomplete"):
        ao.extract_json('{"paper_id": "R1", "criteria": [{"code": "E1", "answer": "yes"}, ')


def test_error_message_shows_where():
    with pytest.raises(ValueError, match=r"line 2, column \d+, near «"):
        ao.extract_json('{"a": 1,\n "b": oops}')


def test_extract_json_on_long_answers_is_fast():
    big = {"criteria": [{"code": f"E{i}", "reason": "x" * 200, "quote": "{" * 3 + "}" * 3} for i in range(500)]}
    answer = "Some text with { stray } braces. " * 200 + json.dumps(big)
    assert ao.extract_json(answer) == big


# =====================================================================================================================
# schema_errors
# =====================================================================================================================
SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object", "additionalProperties": False,
    "required": ["paper_id", "decision", "criteria"],
    "properties": {
        "paper_id": {"type": "string"},
        "decision": {"enum": ["include", "exclude", "unsure"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "criteria": {"type": "array", "minItems": 1, "items": {
            "type": "object", "required": ["code", "answer"], "additionalProperties": False,
            "properties": {"code": {"type": "string"}, "answer": {"enum": ["yes", "no", "unclear"]},
                           "page": {"type": ["integer", "null"]}}}}}}


def test_valid_object_has_no_errors():
    assert ao.schema_errors(OBJ, SCHEMA) == []


def test_schema_errors_are_readable_and_located():
    obj = {"paper_id": 7, "decision": "maybe", "extra": 1,
           "criteria": [{"code": "E1", "answer": "yes"}, {"code": "E2", "answer": "yes"},
                        {"code": "E3", "answer": "maybe", "page": "2"}]}
    errors = ao.schema_errors(obj, SCHEMA)
    assert "criteria[2].answer: 'maybe' is not one of ['yes', 'no', 'unclear']" in errors
    assert "criteria[2].page: '2' is not of type 'integer', 'null'" in errors
    assert "paper_id: 7 is not of type 'string'" in errors
    assert "decision: 'maybe' is not one of ['include', 'exclude', 'unsure']" in errors
    assert any(e.startswith("top level: Additional properties are not allowed ('extra'") for e in errors)
    assert [e.split(":")[0] for e in errors] == ["top level", "criteria[2].answer", "criteria[2].page",
                                                 "decision", "paper_id"]          # in the order of the answer


def test_missing_fields_are_reported_at_the_top_level():
    assert ao.schema_errors({"criteria": []}, SCHEMA) == [
        "top level: 'decision' is a required property", "top level: 'paper_id' is a required property",
        "criteria: [] should be non-empty"]


def test_errors_are_in_document_order():
    obj = {"paper_id": "R", "decision": "include",
           "criteria": [{"code": "E1", "answer": "x"} for _ in range(12)]}
    errors = ao.schema_errors(obj, SCHEMA)
    assert [e.split(".")[0] for e in errors] == [f"criteria[{i}]" for i in range(12)]   # [2] before [10]


def test_non_object_and_long_messages():
    assert ao.schema_errors([1, 2], SCHEMA) == ["top level: [1, 2] is not of type 'object'"]
    long = {"paper_id": "x" * 2000, "decision": "include", "criteria": [{"code": "E1", "answer": "yes"}]}
    schema = {**SCHEMA, "properties": {**SCHEMA["properties"], "paper_id": {"type": "string", "maxLength": 10}}}
    (error,) = ao.schema_errors(long, schema)
    assert error.startswith("paper_id: 'xxx") and len(error) <= len("paper_id: ") + 300


def test_invalid_schema_is_a_settings_error():
    with pytest.raises(ValueError, match="The JSON schema is not valid"):
        ao.schema_errors({}, {"type": "objekt"})


def test_json_path():
    assert ao.json_path([]) == "top level"
    assert ao.json_path(["criteria", 2, "answer"]) == "criteria[2].answer"
    assert ao.json_path([0, "a"]) == "[0].a"


@pytest.mark.parametrize("name", ["screening_output.schema.json"])
def test_the_pipeline_schemas_are_valid_schemas(name):
    schema = review_settings.load_json(name)
    assert isinstance(ao.schema_errors({}, schema), list)


# =====================================================================================================================
# normalize_for_match / quote_found / quote_page
# =====================================================================================================================
def test_normalize_for_match():
    assert ao.normalize_for_match("Variants of ViT  are\nevaluated.") == "variantsofvitareevaluated"
    assert ao.normalize_for_match("identi-\nfication") == "identification"
    assert ao.normalize_for_match("ﬁeld ﬂow") == "fieldflow"                  # ligatures (NFKC)
    assert ao.normalize_for_match("10^{6} CFU/mL") == "106cfuml"               # superscript marks removed, content kept
    assert ao.normalize_for_match("STRASSE Straße") == "strassestrasse"         # casefold
    assert ao.normalize_for_match("１２３ＡＢＣ") == "123abc"                       # full-width (NFKC)
    assert ao.normalize_for_match("a � b “c” – d") == "abcd"
    assert ao.normalize_for_match("") == ""


# what the PDF text looks like (as measured in the corpus) vs what a model quotes
PAPER = ("Abstract\nVariantsofViTareevaluated on the hyperspectral dataset, and the best model reached an accu-\n"
         "racy of 97.5% on held-out strains. We used EfficientDet-D2^{55} as the detector and a culture volume of "
         "5 �L per well. The ﬁnal classiﬁer was trained for 10^{6} iterations [12].\nCells were imaged at 40× "
         "magnification.")


@pytest.mark.parametrize("quote", [
    "Variants of ViT are evaluated on the hyperspectral dataset",       # glued words in the PDF text
    "the best model reached an accuracy of 97.5% on held-out strains",  # hyphenation at a line end
    "the best model reached an accuracy of 97.5 % on held‑out strains",  # other spaces and dashes
    "We used EfficientDet-D2^{55} as the detector",                     # with the superscript mark
    "We used EfficientDet-D2 as the detector",                          # the model leaves out the reference number
    "We used EfficientDet-D255 as the detector",                        # superscript merged, as PDF readers often do
    "a culture volume of 5 µL per well",                                # the PDF lost the symbol ("�")
    "The final classifier was trained for 10^6 iterations",             # ligatures in the PDF text
    "The ﬁnal classiﬁer was trained for 10⁶ iterations",                # superscript digit in the quote (NFKC)
    "trained for 10^{6} iterations [12]",
    "The final classifier was trained for 10^{6} iterations. Cells were imaged at 40× magnification",
    "VARIANTS OF VIT ARE EVALUATED",
])
def test_quote_found_despite_pdf_text_differences(quote):
    assert ao.quote_found(quote, PAPER, min_chars=12) is True


@pytest.mark.parametrize("quote", [
    "Variants of ViT are evaluated on the multispectral dataset",       # one word changed
    "the best model reached an accuracy of 98.5% on held-out strains",  # a number changed
    "We used YOLOv5 as the detector",
    "Cells were imaged at 60× magnification",
])
def test_changed_or_invented_quotes_are_not_found(quote):
    assert ao.quote_found(quote, PAPER, min_chars=12) is False


def test_ellipsis_parts_must_all_be_found_in_order():
    q = "Variants of ViT are evaluated ... reached an accuracy of 97.5%"
    assert ao.quote_found(q, PAPER, min_chars=12) is True
    assert ao.quote_found("Variants of ViT are evaluated … reached an accuracy of 97.5%", PAPER, 12) is True
    assert ao.quote_found("Variants of ViT are evaluated [...] reached an accuracy of 97.5%", PAPER, 12) is True
    assert ao.quote_found("Variants of ViT are evaluated . . . reached an accuracy of 97.5%", PAPER, 12) is True
    assert ao.quote_found("reached an accuracy of 97.5% ... Variants of ViT are evaluated", PAPER, 12) is False
    assert ao.quote_found("Variants of ViT are evaluated ... reached an accuracy of 99.9%", PAPER, 12) is False


def test_short_ellipsis_parts_are_skipped():
    assert ao.quote_found("Abstract ... Variants of ViT are evaluated", PAPER, 12) is True   # "Abstract" < 12 letters
    assert ao.quote_found("Abstract ... Cells ... imaged", PAPER, 12) is None               # no part long enough


@pytest.mark.parametrize("quote", ["", "   ", "97.5%", "ViT is used", "— … —", None, 42])
def test_quotes_too_short_or_not_text_give_none(quote):
    assert ao.quote_found(quote, PAPER, min_chars=12) is None


def test_min_chars_counts_letters_and_digits_only():
    assert ao.quote_found("Cells   were", PAPER, min_chars=9) is True         # 9 letters
    assert ao.quote_found("Cells   were", PAPER, min_chars=10) is None
    assert ao.quote_found("Cells were imaged", PAPER, min_chars=0) is True     # 0 behaves like 1


def test_min_chars_default_comes_from_the_settings(monkeypatch):
    monkeypatch.setattr(ao, "_quote_min_chars", lambda: 40)
    assert ao.quote_found("Variants of ViT are evaluated", PAPER) is None
    monkeypatch.setattr(ao, "_quote_min_chars", lambda: 5)
    assert ao.quote_found("Variants of ViT are evaluated", PAPER) is True


def test_real_setting_is_used():
    assert ao._quote_min_chars() == review_settings.section("ai_calls")["quote_min_chars"]


def test_empty_text_means_not_found():
    assert ao.quote_found("Variants of ViT are evaluated", "", 12) is False
    assert ao.quote_found("Variants of ViT are evaluated", None, 12) is False


def test_quote_page():
    pages = [(1, "Title page\nVariantsofViTareevaluated here."), (2, "Methods: we used EfficientDet-D2^{55} as the"),
             (3, "detector in all runs. Results follow."), (4, "Variants of ViT are evaluated again.")]
    assert ao.quote_page("Variants of ViT are evaluated", pages, 12) == 1
    assert ao.quote_page("we used EfficientDet-D2 as the", pages, 12) == 2
    assert ao.quote_page("as the detector in all runs", pages, 12) == 2      # over a page break: the starting page
    assert ao.quote_page("not in the paper at all", pages, 12) is None
    assert ao.quote_page("runs", pages, 12) is None                          # too short
    assert ao.quote_page("Variants of ViT are evaluated", [], 12) is None


def test_quote_found_on_a_long_text_is_fast():
    import time
    text = (PAPER + "\n") * 2000            # about 800,000 characters
    t0 = time.monotonic()
    for _ in range(20):
        assert ao.quote_found("Cells were imaged at 40× magnification", text, 12) is True
    assert ao.quote_found("this sentence is nowhere in the text", text, 12) is False
    assert time.monotonic() - t0 < 10
