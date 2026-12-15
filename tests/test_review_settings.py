"""Tests for helpers/review_settings.py: settings of stages 1-4 (run folders, reviewers, settings-change check,
code fingerprint, prompt templates). Every test works on a copy of config.toml in tmp_path."""
import re
import shutil

import pytest

import review_settings as R


@pytest.fixture
def cfg(tmp_path):
    """A private copy of the real config.toml, and a clean settings cache before and after."""
    path = tmp_path / "config.toml"
    shutil.copy(R.CONFIG_FILE, path)
    R.reload_settings()
    yield path
    R.reload_settings()


def test_an_edited_setting_stops_the_next_step(cfg):
    R.run_paths(path=cfg)                                  # the run reads its settings
    text = cfg.read_text()
    cfg.write_text(re.sub(r"^max_parallel_papers\s*=\s*\d+", "max_parallel_papers     = 2", text, count=1, flags=re.M))
    with pytest.raises(RuntimeError, match="was changed after the pipeline loaded its settings"):
        R.run_paths(path=cfg)
    R.reload_settings()                                    # what a restart of the kernel does
    assert R.section("ai_calls", path=cfg)["max_parallel_papers"] == 2


def test_a_comment_only_edit_is_fine(cfg):
    R.run_paths(path=cfg)
    cfg.write_text(cfg.read_text() + "\n# a note added by a person\n")
    R.run_paths(path=cfg)                                  # no error: the settings themselves did not change


def test_a_half_saved_file_gives_a_clear_message(cfg):
    R.run_paths(path=cfg)
    cfg.write_text(cfg.read_text()[:500])                  # cut in the middle of a line
    with pytest.raises(RuntimeError, match="cannot be read right now|was changed after"):
        R.run_paths(path=cfg)


def test_settings_are_read_once_per_run(cfg):
    first = R.section("ai_calls", path=cfg)
    cfg.write_text(cfg.read_text().replace("api_retries             = 3", "api_retries             = 0", 1))
    assert R.section("ai_calls", path=cfg) == first        # one consistent set of settings within a run
    first["api_retries"] = 99                              # a caller changing its copy does not change the cache
    assert R.section("ai_calls", path=cfg)["api_retries"] == 3


def test_code_fingerprint_is_short_and_stable():
    fp = R.code_fingerprint()
    assert re.fullmatch(r"[0-9a-f]{16}", fp)
    assert R.code_fingerprint() == fp


def test_run_paths_moves_every_output_folder_under_another_root(cfg, tmp_path):
    default = R.run_paths(path=cfg)
    other = R.run_paths(tmp_path / "my_run", path=cfg)
    assert other.out_root == (tmp_path / "my_run").resolve()
    for key in ("text_dir", "qa_dir", "screening_dir", "extraction_dir", "log_dir", "search_dir", "tiab_dir"):
        assert getattr(other, key).relative_to(other.out_root) == getattr(default, key).relative_to(default.out_root)
    assert other.included_pdf_dir.parent == other.screening_dir
    assert other.api_log.name == "api_calls.jsonl" and other.event_log.name == "run_events.jsonl"


def test_mock_reviewers_need_no_key_and_say_so(cfg):
    revs = R.reviewers(mock=True, path=cfg)
    assert {r["provider"] for r in revs.values()} == {"mock"}
    lines = R.describe_reviewers(revs)
    assert all("mock" in line and "region" not in line for line in lines)


def test_a_wrong_reviewer_setting_is_named(cfg):
    cfg.write_text(re.sub(r'^provider\s*=\s*"bedrock"', 'provider    = "bedrok"', cfg.read_text(), count=1, flags=re.M))
    with pytest.raises(ValueError, match=r"\[reviewers\.A\] provider"):
        R.reviewers(path=cfg)


def test_prompt_templates_split_and_refuse_unknown_placeholders():
    system, user = R.split_prompt("a note for people\n[[SYSTEM]]\nYou review {{topic}}.\n[[USER]]\nPaper {{paper_id}}")
    assert system == "You review {{topic}}." and user == "Paper {{paper_id}}"
    assert R.fill_prompt(user, {"paper_id": "P1"}) == "Paper P1"
    with pytest.raises(ValueError, match="no value"):
        R.fill_prompt(system, {"paper_id": "P1"})
    with pytest.raises(ValueError):
        R.split_prompt("no markers here")
