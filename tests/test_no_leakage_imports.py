"""
Architectural guard: enforces canonical-architecture.md Section 4's import
boundaries mechanically.

Scope, stated explicitly: this is a lightweight AST-based check of Python
IMPORT STATEMENTS only (per the M0 task's own instruction not to build a
sophisticated AST/linting framework). It deliberately does NOT scan for
attribute-access patterns like `import simulator; simulator.hidden_state.x()`,
and it does NOT check raw file-path string literals for forbidden data-store
paths (there is no Python-importable "data" package -- data/observable and
data/ground_truth are read via file paths, not import statements). That
complementary RUNTIME check ("a full feature-frame build never opens a file
under data/ground_truth/") is named in canonical-architecture.md Section 28
as a separate test, deferred until real feature-building code exists to
instrument (M3+) -- writing it now against empty stub modules would not
prove anything.

"models do not import raw data stores" is enforced by construction of the
Ranker interface (models/base.py -- score() takes a DataFrame argument, never
a file path), by this import check catching any accidental simulator import,
and by the Section 28 runtime test once there is a feature pipeline to run.
"""

import ast
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SIMULATOR_INTERNALS = {
    "simulator.hidden_state",
    "simulator.suitability",
    "simulator.world_builder",
    "simulator.candidate_filter",
    "simulator.exposure_policy",
    "simulator.behavior_model",
    "simulator.worker_gen",
    "simulator.customer_gen",
    "simulator.task_gen",
    "simulator.persistence",
}

# features/ and models/ may not reach ANY simulator internal.
FORBIDDEN_FOR_FEATURES = set(SIMULATOR_INTERNALS)
FORBIDDEN_FOR_MODELS = set(SIMULATOR_INTERNALS)

# demo/ is allowed exactly one simulator symbol: candidate_filter
# (observable-only logic -- canonical-architecture.md Section 4).
FORBIDDEN_FOR_DEMO = SIMULATOR_INTERNALS - {"simulator.candidate_filter"}

# evaluation/ is allowed exactly one simulator symbol: replay
# (canonical-architecture.md Sections 4, 13, 22).
FORBIDDEN_FOR_EVALUATION = set(SIMULATOR_INTERNALS)


def _imported_modules(py_file: Path) -> set:
    """
    Return the set of dotted module paths this file imports, covering:
      import simulator.hidden_state
      from simulator.hidden_state import generate_worker_traits
      from simulator import hidden_state
    """
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                modules.add(node.module)
                for alias in node.names:
                    modules.add(f"{node.module}.{alias.name}")
    return modules


def _display_path(py_file: Path) -> str:
    """Relative to REPO_ROOT when possible (real package files); absolute
    otherwise (files under a pytest tmp_path used by the self-tests below)."""
    try:
        return str(py_file.relative_to(REPO_ROOT))
    except ValueError:
        return str(py_file)


def _check_directory(directory: Path, forbidden: set) -> list:
    violations = []
    if not directory.exists():
        return violations
    for py_file in sorted(directory.rglob("*.py")):
        imported = _imported_modules(py_file)
        hit = imported & forbidden
        if hit:
            violations.append(
                f"{_display_path(py_file)} imports forbidden module(s): {sorted(hit)}"
            )
    return violations


def test_features_package_has_no_forbidden_imports():
    violations = _check_directory(REPO_ROOT / "features", FORBIDDEN_FOR_FEATURES)
    assert not violations, "\n".join(violations)


def test_models_package_has_no_forbidden_imports():
    violations = _check_directory(REPO_ROOT / "models", FORBIDDEN_FOR_MODELS)
    assert not violations, "\n".join(violations)


def test_demo_package_only_allows_candidate_filter():
    violations = _check_directory(REPO_ROOT / "demo", FORBIDDEN_FOR_DEMO)
    assert not violations, "\n".join(violations)


# marketplace/ (the product layer, docs/marketplace.md) may use research code
# ONLY in its recommender adapter, and there only these three audited,
# observable-only components. Every other marketplace module imports none.
MARKETPLACE_RESEARCH_PACKAGES = ("simulator", "features", "models", "evaluation", "experiments", "demo")
MARKETPLACE_ADAPTER_ALLOWED = {"simulator.candidate_filter", "features.feature_sets", "evaluation.harness"}


def _marketplace_violations(directory: Path) -> list:
    violations = []
    for py_file in sorted(directory.rglob("*.py")):
        allowed = MARKETPLACE_ADAPTER_ALLOWED if py_file.name == "recommender.py" else set()
        research = {m for m in _imported_modules(py_file) if m.split(".")[0] in MARKETPLACE_RESEARCH_PACKAGES}
        # `from simulator import candidate_filter` also records bare "simulator";
        # a parent package is not itself a use. `from evaluation.harness import
        # rank_candidates` records names inside an allowed module.
        hit = {
            m for m in research
            if not any(m == a or m.startswith(f"{a}.") or a.startswith(f"{m}.") for a in allowed)
        }
        if hit:
            violations.append(f"{_display_path(py_file)} imports forbidden research module(s): {sorted(hit)}")
    return violations


def test_marketplace_imports_research_only_through_its_recommender_adapter():
    violations = _marketplace_violations(REPO_ROOT / "marketplace")
    assert not violations, "\n".join(violations)


def test_marketplace_checker_detects_forbidden_imports(tmp_path):
    (tmp_path / "recommender.py").write_text(
        "from simulator import candidate_filter\nfrom simulator import hidden_state\nimport experiments.run_single\n"
    )
    (tmp_path / "routes.py").write_text("from features.feature_sets import FEATURE_SETS\n")
    violations = "\n".join(_marketplace_violations(tmp_path))
    assert "simulator.hidden_state" in violations
    assert "experiments.run_single" in violations
    assert "routes.py" in violations and "features.feature_sets" in violations
    assert "simulator.candidate_filter" not in violations


def test_evaluation_boundary_only_allows_replay():
    """
    evaluation/ (including funnel_metrics.py specifically) may import
    simulator.replay, but must not import simulator.hidden_state,
    simulator.suitability, simulator.world_builder, or
    simulator.behavior_model directly -- the evaluator only ever receives the
    narrow replay function (canonical-architecture.md Sections 4, 22).
    """
    violations = _check_directory(REPO_ROOT / "evaluation", FORBIDDEN_FOR_EVALUATION)
    assert not violations, "\n".join(violations)


def test_checker_actually_detects_a_planted_forbidden_import():
    """
    Guard against a silently-inert checker: plant a deliberately forbidden
    import in a temporary file and confirm the scanner flags it. Without this
    test, the four tests above could all pass merely because the checker
    itself does nothing.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "bad_direct_import.py").write_text(
            "import simulator.hidden_state\n"
        )
        (tmp_path / "bad_from_import.py").write_text(
            "from simulator.suitability import compute_suitability\n"
        )
        (tmp_path / "bad_from_package_import.py").write_text(
            "from simulator import world_builder\n"
        )
        violations = _check_directory(tmp_path, SIMULATOR_INTERNALS)
        assert len(violations) == 3, f"expected 3 violations, found: {violations}"


def test_checker_does_not_flag_the_word_simulator_in_comments_or_docstrings():
    """
    Guard against the "overly simplistic substring search" failure mode the
    M0 task explicitly warned against: a comment or docstring mentioning
    simulator.hidden_state must NOT trip the checker.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "clean.py").write_text(
            '"""\n'
            "This module must never import simulator.hidden_state or "
            "simulator.suitability.\n"
            '"""\n'
            "# see simulator.world_builder for the generation order\n"
            "import pandas as pd\n"
        )
        violations = _check_directory(tmp_path, SIMULATOR_INTERNALS)
        assert not violations, violations


def test_evaluation_replay_import_itself_is_allowed():
    """
    Sanity check the other direction: importing simulator.replay must NOT be
    flagged for evaluation/, since it is the one sanctioned back-edge
    (canonical-architecture.md Section 4).
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "funnel_metrics.py").write_text(
            "from simulator.replay import replay_funnel\n"
        )
        violations = _check_directory(tmp_path, FORBIDDEN_FOR_EVALUATION)
        assert not violations, violations
