"""Repository-level mechanical invariants replacing prose rules in Markdown docs.

Runs with Python standard library only (compatible with both ``unittest`` and ``pytest``).
"""

from __future__ import annotations

import ast
import pathlib
import re
import tomllib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _iter_repo_markdown_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for path in sorted(REPO_ROOT.rglob("*.md")):
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part.startswith(".") or part == "third_party" for part in rel_parts):
            continue
        files.append(path)
    return files


def _github_heading_slug(heading: str) -> str:
    # Strip inline markdown formatting and LaTeX dollar signs for GitHub-style slug matching.
    cleaned = re.sub(r"[`*_~$]", "", heading.strip().lower())
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    cleaned = re.sub(r"\s+", "-", cleaned).strip("-")
    return cleaned


def _extract_heading_slugs(text: str) -> set[str]:
    slugs: set[str] = set()
    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^#{1,6}\s+(.+)$", stripped)
        if m:
            slugs.add(_github_heading_slug(m.group(1)))
    return slugs


def _registered_train_config_names() -> set[str]:
    names: set[str] = set()
    for rel in (
        "src/openpi/training/config.py",
        "src/openpi/training/misc/roboarena_config.py",
    ):
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else ""
                )
                if func_name == "TrainConfig":
                    for kw in node.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            names.add(kw.value.value)
    return names


def _serve_policy_default_port() -> int:
    path = REPO_ROOT / "scripts/serve_policy.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Args":
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "port"
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, int)
                ):
                    return stmt.value.value
    raise AssertionError("Could not find Args.port default in scripts/serve_policy.py")


class TestRepoInvariants(unittest.TestCase):
    def test_pyproject_testpaths_includes_tests(self) -> None:
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        testpaths = data["tool"]["pytest"]["ini_options"]["testpaths"]
        self.assertIn("tests", testpaths, "pyproject.toml pytest testpaths must include 'tests'")

    def test_pre_commit_workflow_covers_master_branch(self) -> None:
        workflow = (REPO_ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8")
        self.assertRegex(workflow, r"(?m)^\s*-\s*master\s*$")

    def test_serve_policy_default_checkpoint_has_no_duplicate_keys_and_covers_all_envs(self) -> None:
        path = REPO_ROOT / "scripts/serve_policy.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        env_members: set[str] = set()
        default_keys: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "EnvMode":
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            if isinstance(target, ast.Name):
                                env_members.add(target.id)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "DEFAULT_CHECKPOINT":
                assert isinstance(node.value, ast.Dict)
                for key in node.value.keys:
                    assert isinstance(key, ast.Attribute)
                    default_keys.append(key.attr)

        self.assertEqual(len(default_keys), len(set(default_keys)), f"Duplicate keys in DEFAULT_CHECKPOINT: {default_keys}")
        self.assertEqual(set(default_keys), env_members, "DEFAULT_CHECKPOINT must cover every EnvMode member")

    def test_markdown_local_links_and_anchors_resolve(self) -> None:
        broken: list[str] = []
        link_re = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")
        for md in _iter_repo_markdown_files():
            text = md.read_text(encoding="utf-8")
            for _label, target in link_re.findall(text):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                path_part, _, anchor = target.partition("#")
                target_file = md if not path_part else (md.parent / path_part).resolve()
                if not target_file.exists():
                    broken.append(f"{md.relative_to(REPO_ROOT)} -> {target} (missing file)")
                    continue
                if anchor and target_file.suffix == ".md":
                    slugs = _extract_heading_slugs(target_file.read_text(encoding="utf-8"))
                    if anchor.lower() not in slugs:
                        broken.append(f"{md.relative_to(REPO_ROOT)} -> {target} (missing anchor #{anchor})")
        self.assertEqual(broken, [], "Broken local Markdown links/anchors:\n" + "\n".join(broken))

    def test_markdown_script_paths_exist(self) -> None:
        missing: list[str] = []
        url_re = re.compile(r"https?://\S+")
        path_re = re.compile(r"\b((?:scripts|examples)/[A-Za-z0-9_./-]+\.(?:py|sh|yml|yaml|txt))\b")
        for md in _iter_repo_markdown_files():
            text = url_re.sub("", md.read_text(encoding="utf-8"))
            for rel_path in path_re.findall(text):
                if "<" in rel_path or "{" in rel_path or rel_path == "scripts/main.py":
                    # scripts/main.py in examples/droid/README.md refers to $DROID_ROOT/scripts/main.py
                    continue
                if not (REPO_ROOT / rel_path).exists():
                    missing.append(f"{md.relative_to(REPO_ROOT)} references missing path: {rel_path}")
        self.assertEqual(missing, [], "Missing script/file paths referenced in Markdown:\n" + "\n".join(missing))

    def test_markdown_cli_config_names_exist(self) -> None:
        registered = _registered_train_config_names()
        unknown: list[str] = []
        patterns = (
            re.compile(r"--policy\.config(?:=|\s+)([A-Za-z0-9_-]+)"),
            re.compile(r"--config-name(?:=|\s+)([A-Za-z0-9_-]+)"),
            re.compile(r"scripts/train\.py\s+([A-Za-z0-9_-]+)"),
        )
        for md in _iter_repo_markdown_files():
            text = md.read_text(encoding="utf-8")
            for pat in patterns:
                for cfg in pat.findall(text):
                    if cfg not in registered:
                        unknown.append(f"{md.relative_to(REPO_ROOT)} references unknown config '{cfg}'")
        self.assertEqual(unknown, [], "Unknown config names in Markdown CLI commands:\n" + "\n".join(unknown))

    def test_documented_serve_policy_port_matches_code(self) -> None:
        default_port = _serve_policy_default_port()
        mismatches: list[str] = []
        port_re = re.compile(r"(?:listens on port\s+|default:\s*)(\d{4,5})", re.IGNORECASE)
        for rel in ("README.md", "docs/remote_inference.md"):
            path = REPO_ROOT / rel
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            for match in port_re.findall(text):
                if int(match) != default_port:
                    mismatches.append(f"{rel} documents port {match}, but scripts/serve_policy.py defaults to {default_port}")
        self.assertEqual(mismatches, [], "\n".join(mismatches))

    def test_markdown_no_known_api_typos(self) -> None:
        banned = (
            ("Pi0config(", "Use Pi0Config("),
            ("pi0.Pi0Config(", "Use pi0_config.Pi0Config("),
            ("UR5Inputs(action_dim=", "UR5Inputs has no action_dim field"),
        )
        hits: list[str] = []
        for md in _iter_repo_markdown_files():
            text = md.read_text(encoding="utf-8")
            for needle, hint in banned:
                if needle in text:
                    hits.append(f"{md.relative_to(REPO_ROOT)} contains '{needle}' ({hint})")
        self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
