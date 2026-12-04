from __future__ import annotations

from pathlib import Path

import pytest

from localllmax.config import load_config
from tests.conftest import BASE_CONFIG, managed_profiles


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "::"])
def test_proxy_refuses_to_listen_beyond_localhost(tmp_path: Path, host: str) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG.replace('host = "127.0.0.1"', f'host = "{host}"'))

    with pytest.raises(ValueError, match="localhost"):
        load_config(config_file)


def test_config_saved_with_a_utf8_byte_order_mark_loads(tmp_path: Path) -> None:
    # Windows PowerShell 5.1 and Notepad write UTF-8 with a BOM.
    config_file = tmp_path / "localllmax.toml"
    config_file.write_bytes(b"\xef\xbb\xbf" + BASE_CONFIG.encode())

    assert "qwen3.8-passthrough" in load_config(config_file).profiles


@pytest.mark.parametrize("switch", ["retrieval", "lookup_tool"])
@pytest.mark.parametrize("value", ["true", "false"])
def test_a_managed_only_switch_on_a_passthrough_profile_is_refused(tmp_path: Path, switch: str, value: str) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG + f"{switch} = {value}\n")

    with pytest.raises(ValueError, match=f"'qwen3.8-passthrough' sets `{switch}`, which only managed profiles have"):
        load_config(config_file)


@pytest.mark.parametrize("switch", ["retrieval", "lookup_tool"])
def test_managed_profiles_have_retrieval_and_the_lookup_tool_unless_switched_off(tmp_path: Path, switch: str) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG + managed_profiles().replace('default_thinking_level = "off"', f"{switch} = false"))

    profiles = load_config(config_file).profiles

    assert getattr(profiles["qwen3.8-managed"], switch)
    assert not getattr(profiles["qwen3.8-fast"], switch)
    assert not getattr(profiles["qwen3.8-passthrough"], switch)


def test_profile_of_an_unknown_kind_is_refused(tmp_path: Path) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG.replace('kind = "passthrough"', 'kind = "smart"'))

    with pytest.raises(ValueError, match="kind"):
        load_config(config_file)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_proxy_accepts_loopback_hosts(tmp_path: Path, host: str) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG.replace('host = "127.0.0.1"', f'host = "{host}"'))

    assert load_config(config_file).proxy.host == host


@pytest.mark.parametrize(
    ("setting", "named"),
    [
        ("answer_room_fraction = 0.0", "answer_room_fraction"),
        ("answer_room_fraction = 1.0", "answer_room_fraction"),
        ("answer_room_fraction = 1.5", "answer_room_fraction"),
        ('answer_room_fraction = "half"', "answer_room_fraction"),
        ("min_answer_tokens = 0", "min_answer_tokens"),
        ("min_answer_tokens = 512.5", "min_answer_tokens"),
        ("min_budget_tokens = -1", "min_budget_tokens"),
        ("min_budget_tokens = true", "min_budget_tokens"),
    ],
)
def test_answer_room_settings_out_of_range_are_refused(tmp_path: Path, setting: str, named: str) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG + f"\n[thinking]\n{setting}\n")

    with pytest.raises(ValueError, match=named):
        load_config(config_file)


RETRIEVAL_SETTINGS = (
    "retrieval_relevance_floor",
    "query_embedding_timeout_seconds",
    "retrieval_allowance_tokens",
    "snippet_clip_chars",
    "short_query_chars",
    "max_lookups_per_reply",
)


def test_retrieval_settings_have_defaults(tmp_path: Path) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG + managed_profiles())

    managed = load_config(config_file).managed

    assert [getattr(managed, name) for name in RETRIEVAL_SETTINGS] == [0.5, 0.5, 1000, 1200, 200, 3]


def test_retrieval_settings_can_be_set(tmp_path: Path) -> None:
    values = [0.35, 1.5, 600, 800, 120, 1]
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(
        BASE_CONFIG
        + managed_profiles()
        + "[managed]\n"
        + "".join(f"{name} = {value}\n" for name, value in zip(RETRIEVAL_SETTINGS, values))
    )

    managed = load_config(config_file).managed

    assert [getattr(managed, name) for name in RETRIEVAL_SETTINGS] == values


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("retrieval_relevance_floor = 1.5", "a cosine similarity, from -1 to 1"),
        ("query_embedding_timeout_seconds = 0", "must be above 0"),
        ("retrieval_allowance_tokens = 0", "must be above 0"),
        ("snippet_clip_chars = 0", "must be above 0"),
        ("short_query_chars = -1", "can't be below 0"),
        ("max_lookups_per_reply = -1", "can't be below 0"),
        ("retrieval_allowance_tokens = 200", r"snippet_clip_chars \(1200, about 300 tokens\) must fit"),
    ],
)
def test_out_of_range_retrieval_settings_are_refused(tmp_path: Path, setting: str, message: str) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG + managed_profiles() + f"[managed]\n{setting}\n")

    with pytest.raises(ValueError, match=message):
        load_config(config_file)


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ('ultra = "xhigh"', "names unknown thinking level 'ultra'"),
        ('off = "low"', "thinking level 'off' has no thinking to tell"),
        ("high = 3", "must be the template's name for the level"),
        ('high = ""', "must be the template's name for the level"),
    ],
)
def test_a_template_effort_table_that_cant_apply_is_refused(tmp_path: Path, table: str, message: str) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG + f"\n[thinking.template_effort]\n{table}\n")

    with pytest.raises(ValueError, match=message):
        load_config(config_file)


@pytest.mark.parametrize("value", ["-1", "1.5", "true"])
def test_a_line_end_wait_that_isn_t_a_whole_number_of_tokens_is_refused(tmp_path: Path, value: str) -> None:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(BASE_CONFIG + f"\n[thinking]\nline_end_wait_tokens = {value}\n")

    with pytest.raises(ValueError, match="line_end_wait_tokens"):
        load_config(config_file)
