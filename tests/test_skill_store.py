"""
P6 (2026-09-26): Test-Suite für den Skill-Store + Toolkit-Handler + Write-Gate.

Deckung:
- skill_store: Validierung, Frontmatter-Parsing, list/read,
  propose/commit (save/delete), Atomic-Write, Traversal-Schutz,
  Relevanz-Matching, Prompt-Block-Bau.
- AgentToolkit: Dispatch-Registrierung, Handler-Verhalten,
  Write-Gate-Semantik (pending → confirm → commit / deny).
- Profile/Schemas: main_chat enthält alle 4 Tools, subagent nur read-only,
  Schemas vorhanden.

Alle Tests laufen in einem temporären Skills-Root (APP_SKILLS_DIR),
berühren also nie die echte config/skills/.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# Projekt-Root sicher auf PYTHON-Pfad (wie andere Test-Suites)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agent import skill_store  # noqa: E402


@pytest.fixture
def skills_root(tmp_path, monkeypatch):
    """Isolierter Skills-Root für jeden Test."""
    root = tmp_path / "skills"
    root.mkdir()
    monkeypatch.setenv("APP_SKILLS_DIR", str(root))
    return root


def _seed_skill(root: Path, name: str = "git-rebase-cleanup",
                description: str = "Sauberes Rebase-Verfahren vor dem Push",
                trigger: str = "Rebase, Push, Konflikte auflösen",
                content: str = "1. Branch prüfen\n2. Rebase\n3. Konflikte lösen") -> Path:
    from datetime import datetime
    lines = [
        "---",
        f"name: {name}",
        f"description: {description}",
        f"trigger: {trigger}",
        f"created: {datetime.now().strftime('%Y-%m-%d')}",
        "source: test",
        "---",
        "",
        content,
        "",
    ]
    path = root / f"{name}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# skill_store: Lesen
# ---------------------------------------------------------------------------

class TestListSkills:
    def test_empty_dir(self, skills_root):
        assert skill_store.list_skills(skills_root) == []

    def test_missing_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv("APP_SKILLS_DIR", str(tmp_path / "nope"))
        assert skill_store.list_skills() == []

    def test_lists_seeded_skill(self, skills_root):
        _seed_skill(skills_root)
        refs = skill_store.list_skills(skills_root)
        assert len(refs) == 1
        assert refs[0].name == "git-rebase-cleanup"
        assert "Rebase" in refs[0].description
        assert refs[0].size_bytes > 0


class TestReadSkill:
    def test_read_content(self, skills_root):
        _seed_skill(skills_root)
        result = skill_store.read_skill("git-rebase-cleanup", skills_root)
        assert result["success"] is True
        assert "Branch prüfen" in result["content"]
        assert result["sha256"]
        assert "DATEN" in result["data_policy"]

    def test_read_missing(self, skills_root):
        result = skill_store.read_skill("does-not-exist", skills_root)
        assert result["success"] is False
        assert result["error_class"] == "skill_not_found"

    def test_read_truncation(self, skills_root):
        _seed_skill(skills_root, content="x" * 5000)
        result = skill_store.read_skill("git-rebase-cleanup", skills_root, max_chars=1000)
        assert result["success"] is True
        assert result["truncated"] is True
        assert len(result["content"]) == 1000

    def test_path_traversal_blocked(self, skills_root):
        # Store wirft ValueError; die Toolkit-Schicht fängt das (error_class).
        with pytest.raises(ValueError):
            skill_store.read_skill("../secret", skills_root)


# ---------------------------------------------------------------------------
# skill_store: Validierung + Write
# ---------------------------------------------------------------------------

class TestValidation:
    def test_invalid_names(self):
        for bad in ["", "../escape", "x" * 100, "-starts-with-dash"]:
            with pytest.raises(ValueError):
                skill_store._validate_name(bad)

    def test_valid_names_normalized(self):
        assert skill_store._validate_name("My Skill") == "my-skill"
        assert skill_store._validate_name("git-rebase-cleanup") == "git-rebase-cleanup"
        assert skill_store._validate_name("A_B/c") == "a_b-c"

    def test_empty_content_rejected(self, skills_root):
        with pytest.raises(ValueError):
            skill_store.propose_save("demo", "   ", root=skills_root)

    def test_oversized_content_rejected(self, skills_root):
        with pytest.raises(ValueError):
            skill_store.propose_save("demo", "x" * (skill_store.MAX_SKILL_BYTES + 1),
                                    root=skills_root)

    def test_delete_missing_raises(self, skills_root):
        with pytest.raises(ValueError):
            skill_store.propose_delete("does-not-exist", skills_root)


class TestCommitSave:
    def test_save_writes_file_with_frontmatter(self, skills_root):
        op = skill_store.propose_save(
            "my-workflow",
            "Schritt 1\nSchritt 2",
            description="Workflow für X",
            trigger="X wird angefragt",
            root=skills_root,
        )
        assert not (skills_root / "my-workflow.md").exists()  # NOCH kein Write
        result = skill_store.commit_save(op, root=skills_root)
        assert result["success"] is True
        assert result["action"] == "create"
        assert (skills_root / "my-workflow.md").is_file()
        text = (skills_root / "my-workflow.md").read_text(encoding="utf-8")
        assert "name: my-workflow" in text
        assert "Schritt 1" in text

    def test_save_overwrite_updates(self, skills_root):
        _seed_skill(skills_root, name="demo")
        op = skill_store.propose_save("demo", "neuer Inhalt", root=skills_root)
        result = skill_store.commit_save(op, root=skills_root)
        assert result["action"] == "save"
        assert result["pre_sha256"]
        assert "neuer Inhalt" in (skills_root / "demo.md").read_text(encoding="utf-8")

    def test_no_temp_files_left(self, skills_root):
        op = skill_store.propose_save("demo", "Inhalt", root=skills_root)
        skill_store.commit_save(op, root=skills_root)
        leftovers = [p.name for p in skills_root.iterdir() if p.name.endswith(".tmp")]
        assert leftovers == []


class TestCommitDelete:
    def test_delete_removes_file(self, skills_root):
        _seed_skill(skills_root, name="doomed")
        op = skill_store.propose_delete("doomed", root=skills_root)
        result = skill_store.commit_delete(op, root=skills_root)
        assert result["success"] is True
        assert not (skills_root / "doomed.md").exists()

    def test_delete_missing(self, skills_root):
        # propose_delete wirft für fehlende Skills — commit mit manuellem Op:
        op = skill_store.PendingSkillOperation(action="delete", name="ghost")
        result = skill_store.commit_delete(op, root=skills_root)
        assert result["success"] is False
        assert result["error_class"] == "skill_not_found"


# ---------------------------------------------------------------------------
# Relevanz-Matching + Prompt-Block
# ---------------------------------------------------------------------------

class TestRelevance:
    def test_no_match(self, skills_root):
        _seed_skill(skills_root)
        assert skill_store.find_relevant_skills("kompletir anderes Thema xyz",
                                                skills_root) == []

    def test_match_by_description(self, skills_root):
        _seed_skill(skills_root)
        hits = skill_store.find_relevant_skills(
            "Rebase-Verfahren anwenden und Pushen", skills_root)
        assert len(hits) >= 1
        assert hits[0]["name"] == "git-rebase-cleanup"

    def test_prompt_block_contains_skill(self, skills_root):
        _seed_skill(skills_root)
        block = skill_store.build_skill_prompt_block(
            "Rebase-Verfahren Konflikte auflösen", skills_root)
        assert "SKILLS" in block
        assert "git-rebase-cleanup" in block
        assert "DATEN" in block  # Injectionschutz-Markierung
        assert "save_skill" in block  # Lern-Hinweis im Block

    def test_prompt_block_empty_when_no_match(self, skills_root):
        _seed_skill(skills_root)
        assert skill_store.build_skill_prompt_block("vollkommen fremdes thema",
                                                    skills_root) == ""


# ---------------------------------------------------------------------------
# Toolkit-Handler + Write-Gate
# ---------------------------------------------------------------------------

class TestToolkitHandlers:
    @pytest.fixture
    def toolkit(self, skills_root):
        from agent_toolkit import AgentToolkit
        return AgentToolkit()  # Handler laufen ohne LLM-Client

    def test_dispatch_registered(self):
        import inspect
        from agent_toolkit import AgentToolkit
        src = inspect.getsource(AgentToolkit.execute_tool)
        for tool in ("list_skills", "read_skill", "save_skill", "delete_skill"):
            assert f'"{tool}": self._{tool}' in src

    def test_list_skills_handler(self, toolkit, skills_root):
        _seed_skill(skills_root)
        result = toolkit._list_skills({})
        assert result["success"] is True
        assert result["count"] == 1
        assert result["skills"][0]["name"] == "git-rebase-cleanup"

    def test_read_skill_missing_name(self, toolkit):
        result = toolkit._read_skill({})
        assert result["success"] is False
        assert result["error_class"] == "missing_parameter"

    def test_save_skill_creates_pending_not_file(self, toolkit, skills_root):
        result = toolkit._save_skill({
            "name": "new-proc",
            "content": "Schritt A\nSchritt B",
            "description": "Neues Verfahren",
        })
        assert result["success"] is True
        assert result["status"] == "pending_user_confirmation"
        assert not (skills_root / "new-proc.md").exists()  # Write-Gate hält
        assert toolkit.get_pending_skill_op()["action"] == "save"

    def test_save_skill_empty_content(self, toolkit):
        result = toolkit._save_skill({"name": "x", "content": ""})
        assert result["success"] is False

    def test_delete_skill_creates_pending(self, toolkit, skills_root):
        _seed_skill(skills_root, name="doomed")
        result = toolkit._delete_skill({"name": "doomed"})
        assert result["success"] is True
        assert result["status"] == "pending_user_confirmation"
        assert (skills_root / "doomed.md").exists()  # NOCH NICHT gelöscht
        assert toolkit.get_pending_skill_op()["action"] == "delete"

    def test_confirm_without_pending(self, toolkit):
        result = toolkit.confirm_skill_op()
        assert result["success"] is False
        assert result["error_class"] == "no_pending_skill_op"

    def test_full_gate_flow_save(self, toolkit, skills_root):
        toolkit._save_skill({"name": "gated", "content": "Inhalt"})
        assert not (skills_root / "gated.md").exists()
        result = toolkit.confirm_skill_op()
        assert result["success"] is True
        assert (skills_root / "gated.md").is_file()
        assert toolkit.get_pending_skill_op() is None  # Gate geleert

    def test_full_gate_flow_delete(self, toolkit, skills_root):
        _seed_skill(skills_root, name="gated")
        toolkit._delete_skill({"name": "gated"})
        assert (skills_root / "gated.md").exists()
        result = toolkit.confirm_skill_op()
        assert result["success"] is True
        assert not (skills_root / "gated.md").exists()


# ---------------------------------------------------------------------------
# Profile + Schemas
# ---------------------------------------------------------------------------

class TestProfilesAndSchemas:
    def test_main_chat_has_all_skill_tools(self):
        from agent.tool_profiles import get_profile
        profile = get_profile("main_chat")
        for tool in ("list_skills", "read_skill", "save_skill", "delete_skill"):
            assert tool in profile.allowed_tools

    def test_subagent_read_only_skill_access(self):
        from agent.tool_profiles import get_profile
        profile = get_profile("subagent")
        assert "list_skills" in profile.allowed_tools
        assert "read_skill" in profile.allowed_tools
        assert "save_skill" not in profile.allowed_tools
        assert "delete_skill" not in profile.allowed_tools

    def test_schemas_present(self):
        from agent.tool_schemas import get_tool_schema_by_name
        for tool in ("list_skills", "read_skill", "save_skill", "delete_skill"):
            schema = get_tool_schema_by_name(tool)
            assert schema is not None
            assert schema["function"]["name"] == tool

    def test_save_skill_schema_requires_name_and_content(self):
        from agent.tool_schemas import get_tool_schema_by_name
        schema = get_tool_schema_by_name("save_skill")
        assert schema is not None
        assert "name" in schema["function"]["parameters"]["required"]
        assert "content" in schema["function"]["parameters"]["required"]
