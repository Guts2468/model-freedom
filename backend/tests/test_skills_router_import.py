from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.context_compiler import compile_context
from app.main import create_app
from app.skill_router import route_skills
from app.skills import import_skills_from_dir, load_skill, save_skill


def _sample_skills():
    return [
        {
            "id": "code-review",
            "name": "Code Review",
            "description": "Structured code review checklist for correctness, security, and maintainability.",
            "content": "When asked to review code: read the whole file first.",
        },
        {
            "id": "debugging",
            "name": "Systematic Debugging",
            "description": "Four-phase debugging: reproduce, isolate, hypothesize, verify the fix.",
            "content": "When debugging a failure: reproduce it first.",
        },
        {
            "id": "concise",
            "name": "Concise Technical Answers",
            "description": "Lead with the answer, then give concrete steps or code.",
            "content": "Answer style rules.",
        },
    ]


def test_route_skills_matches_only_relevant_skills():
    skills = _sample_skills()
    assert route_skills(skills, "please review this function for security issues") == ["code-review"]
    assert route_skills(skills, "hello there, nice weather today") == []
    routed = route_skills(skills, "I need help debugging a crash")
    assert routed and routed[0] == "debugging"
    assert "code-review" not in routed


def test_import_skills_from_dir_recursive_and_skip(tmp_path: Path):
    source = tmp_path / "superpowers"
    (source / "brainstorming").mkdir(parents=True)
    (source / "brainstorming" / "SKILL.md").write_text(
        "---\nname: Brainstorming\ndescription: Ask questions before building.\n---\n\n"
        "# Brainstorming\n\nAsk clarifying questions first.\n",
        encoding="utf-8",
    )
    (source / "flat-skill.md").write_text(
        "---\nname: Flat Skill\ndescription: A flat markdown skill.\n---\n\nUse bullet points.\n",
        encoding="utf-8",
    )
    (source / "README.md").write_text("# Readme\n\nNot a skill.\n", encoding="utf-8")

    library = tmp_path / "library"
    result = import_skills_from_dir(library, source)
    assert result["imported_count"] == 2
    assert set(result["imported"]) == {"brainstorming", "flat-skill"}

    loaded = load_skill(library, "brainstorming")
    assert loaded is not None
    assert loaded["name"] == "Brainstorming"
    assert loaded["content"].startswith("Ask clarifying questions first.")
    assert load_skill(library, "flat-skill")["name"] == "Flat Skill"

    again = import_skills_from_dir(library, source)
    assert again["imported_count"] == 0
    assert again["skipped_count"] == 2

    (source / "brainstorming" / "SKILL.md").write_text(
        "---\nname: Brainstorming\ndescription: Updated description.\n---\n\nNew body.\n",
        encoding="utf-8",
    )
    overwritten = import_skills_from_dir(library, source, overwrite=True)
    assert overwritten["imported_count"] == 2
    assert load_skill(library, "brainstorming")["description"] == "Updated description."


def test_skills_import_api(tmp_path: Path):
    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    source = tmp_path / "skills-src"
    (source / "demo").mkdir(parents=True)
    (source / "demo" / "SKILL.md").write_text(
        "---\nname: Demo Skill\ndescription: Demo description.\n---\n\nDemo body.\n",
        encoding="utf-8",
    )
    with TestClient(app) as client:
        relative = client.post("/api/skills/import", json={"path": "relative/dir"})
        assert relative.status_code == 400
        missing = client.post("/api/skills/import", json={"path": str(tmp_path / "nope")})
        assert missing.status_code == 400

        imported = client.post("/api/skills/import", json={"path": str(source)})
        assert imported.status_code == 201
        body = imported.json()
        assert body["imported_count"] == 1
        assert body["imported"] == ["demo"]

        listed = client.get("/api/skills").json()
        assert "demo" in [skill["id"] for skill in listed]

        repeat = client.post("/api/skills/import", json={"path": str(source)}).json()
        assert repeat["imported_count"] == 0
        assert repeat["skipped_count"] == 1

        sources = client.get("/api/skills/import-sources").json()
        assert isinstance(sources, list)


def _compile(app, skills_dir: Path, message: str, explicit: list[str] | None = None):
    payload = SimpleNamespace(
        system_prompt="BASE",
        history=[],
        parameters=None,
        skills=explicit or [],
        use_tools=False,
    )
    return compile_context(
        app.state.store,
        {"loaded": True, "backend": "llama_server", "parameters": {"n_ctx": 4096}},
        4096,
        payload,
        skills_dir,
        [],
        message,
        [],
        None,
        allow_compaction=False,
        tools_enabled=False,
    )


def test_skill_router_injects_only_matching_skills(tmp_path: Path):
    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    skills_dir = tmp_path / "skills"
    save_skill(skills_dir, "debugging", "Systematic Debugging", "Four-phase debugging: reproduce, isolate, hypothesize, verify the fix.", "When debugging: reproduce first.")
    save_skill(skills_dir, "code-review", "Code Review", "Structured code review checklist for correctness and security.", "When asked to review code: read it first.")

    matched = _compile(app, skills_dir, "I need help debugging a crash")
    assert matched["routed_skills"] == ["debugging"]
    system = matched["messages"][0]["content"]
    assert "## Skill: Systematic Debugging" in system
    assert "## Skill: Code Review" not in system

    unrelated = _compile(app, skills_dir, "what is the capital of France")
    assert unrelated["routed_skills"] == []
    assert "## Skill: Systematic Debugging" not in unrelated["messages"][0]["content"]

    explicit = _compile(app, skills_dir, "what is the capital of France", explicit=["code-review"])
    assert explicit["routed_skills"] == []
    assert "## Skill: Code Review" in explicit["messages"][0]["content"]

    app.state.store.set_setting("skill_router_enabled", False)
    disabled = _compile(app, skills_dir, "I need help debugging a crash")
    assert disabled["routed_skills"] == []
    assert "## Skill: Systematic Debugging" not in disabled["messages"][0]["content"]
