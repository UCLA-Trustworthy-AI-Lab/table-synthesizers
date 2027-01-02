"""Map source folders, test files and test ids to model names.

CI uses this to test only the models that a change touches:

- select(changed_files) gives the scope of a CI run: "full" (shared code
  changed, so test every model), "models" (test only the listed models) or
  "none" (nothing that tests cover changed).
- model_for_nodeid(nodeid) gives the model that one pytest test belongs to.
  tests/conftest.py uses it for the --models option.

Names must match exactly. Substring matches would give PATECTGAN tests to
CTGAN and DPCART tests to CART.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

MODELS = [
    "Identity", "TVAE", "SMOTE", "CART", "DPCART", "AIM",
    "TabDDPM", "AutoDiff", "CTGAN", "PATECTGAN", "TabSyn", "LTM_VAE",
    "ARF", "NFlow", "BayesianNetwork", "GREAT",
    "TabDiff", "TabPFGen", "GaussianCopula", "TabPFNUnsupervised", "CLLM",
]
_MODEL_SET = set(MODELS)

# Dependency groups. "core" is install_requires in setup.cfg; every other
# group is an extra with the same name (pip install "table-synthesizers[aim]"). A later
# step builds one image per group, so CI can rebuild only what changed.
GROUPS = ["core", "tabsyn", "aim", "synthcity", "tabpfn", "llm"]
MODEL_GROUP = {
    "Identity": "core", "TVAE": "core", "CTGAN": "core", "PATECTGAN": "core",
    "CART": "core", "DPCART": "core", "TabDDPM": "core", "AutoDiff": "core",
    "SMOTE": "core", "GaussianCopula": "core",
    "TabSyn": "tabsyn", "TabDiff": "tabsyn",
    "AIM": "aim",
    "ARF": "synthcity", "NFlow": "synthcity", "BayesianNetwork": "synthcity",
    "GREAT": "synthcity",
    "TabPFGen": "tabpfn", "TabPFNUnsupervised": "tabpfn",
    "CLLM": "llm",
    # LTM_VAE: no group until its code is on main (PR #19).
}

# Not a model: the scripts/ folder and its unit tests. --models accepts it,
# so a change to scripts/ runs only those tests.
TOOLING = "tooling"

# src/stg/<folder>/ -> model (folder names that differ from the model name)
DIR_MODEL = {name: name for name in MODELS}
DIR_MODEL["identity"] = "Identity"

# Test modules that test one model.
MODULE_MODEL = {
    "test_identity_integration": "Identity", "test_identity_unit": "Identity",
    "test_ctgan": "CTGAN", "test_ctgan_integration": "CTGAN",
    "test_patectgan": "PATECTGAN", "test_patectgan_integration": "PATECTGAN",
    "test_tvae": "TVAE", "test_tvae_integration": "TVAE",
    "test_cart": "CART", "test_cart_integration": "CART",
    "test_dpcart": "DPCART", "test_dpcart_integration": "DPCART",
    "test_smote": "SMOTE", "test_smote_integration": "SMOTE",
    "test_aim": "AIM", "test_aim_integration": "AIM",
    "test_tabddpm": "TabDDPM", "test_tabddpm_integration": "TabDDPM",
    "test_autodiff": "AutoDiff", "test_autodiff_integration": "AutoDiff",
    "test_tabsyn": "TabSyn", "test_tabsyn_integration": "TabSyn", "test_tabsyn_fixed": "TabSyn",
    "test_tabsyn_seed": "TabSyn",
    "test_ltm_vae": "LTM_VAE",
    "test_arf": "ARF", "test_arf_integration": "ARF",
    "test_nflow": "NFlow", "test_nflow_integration": "NFlow",
    "test_bayesian_network": "BayesianNetwork",
    "test_bayesian_network_integration": "BayesianNetwork",
    "test_great": "GREAT", "test_great_integration": "GREAT",
    "test_tabdiff": "TabDiff", "test_tabdiff_integration": "TabDiff",
    "test_tabdiff_seed": "TabDiff", "test_tabdiff_spawn": "TabDiff",
    "test_tabpfgen": "TabPFGen", "test_tabpfgen_integration": "TabPFGen",
    "test_gaussian_copula": "GaussianCopula",
    "test_gaussian_copula_integration": "GaussianCopula",
    "test_tabpfn_unsupervised": "TabPFNUnsupervised",
    "test_cllm": "CLLM",
    "test_ci_gpu_parts": TOOLING,
    "test_env_check": TOOLING,
    "test_model_map": TOOLING,
    "test_model_status": TOOLING,
    "test_read_publish_run": TOOLING,
    "test_prune_images": TOOLING,
    "test_quality_report": TOOLING,
    "test_ruleset": TOOLING,
    "test_workflow_injection": TOOLING,
}

# Changes to these paths affect every model, so CI tests everything.
_FULL_PREFIXES = (
    "docker/", "requirements", "setup.cfg", "pyproject.toml", ".dockerignore",
    "config/", "tests/", ".github/workflows/ci-cd.yaml",
    # The images train with main.py (no TEST_<STAGE>_ON flag).
    "main.py",
)


def model_for_param(param: str) -> Optional[str]:
    """Model named in a pytest parametrize id such as "TabDiff0" or "CTGAN-adult"."""
    for token in param.split("-"):
        candidate = re.sub(r"\d+$", "", token)
        if candidate in _MODEL_SET:
            return candidate
    return None


def model_for_module(module: str) -> Optional[str]:
    return MODULE_MODEL.get(module)


def model_for_nodeid(nodeid: str) -> Optional[str]:
    """Model that the pytest test with this node id tests, or None."""
    path = nodeid.split("::", 1)[0]
    module = path.rsplit("/", 1)[-1].removesuffix(".py")
    model = model_for_module(module)
    if model:
        return model          # a one-model module; its ids may name other models
    match = re.search(r"\[(.*)\]$", nodeid)
    return model_for_param(match.group(1)) if match else None


def _model_for_file(path: str) -> Tuple[bool, Optional[str]]:
    """(affects every model, model) for one changed file."""
    parts = path.split("/")
    if len(parts) >= 4 and parts[0] == "src" and parts[1] == "stg":
        model = DIR_MODEL.get(parts[2])
        return (model is None, model)        # unknown folder: shared code
    if len(parts) >= 2 and parts[0] == "src":
        return (True, None)                  # src/stg/*.py and other package code
    if parts[0] == "tests":
        module = parts[-1].removesuffix(".py")
        model = model_for_module(module)
        return (model is None, model)        # shared test code: test everything
    if parts[0] == "scripts" or path.startswith(".github/rulesets/"):
        return (False, TOOLING)              # tests/unit/test_ruleset.py checks rulesets
    if path.startswith(_FULL_PREFIXES):
        return (True, None)
    if path.startswith(".github/workflows/"):
        return (False, TOOLING)              # tests/unit/test_workflow_injection.py checks them
    return (False, None)                     # docs


def select(changed_files: Iterable[str]) -> Tuple[str, List[str]]:
    """Scope of a CI run for these changed files: ("full"|"models"|"none", models)."""
    models = set()
    for path in changed_files:
        affects_all, model = _model_for_file(path)
        if affects_all:
            return ("full", [])
        if model:
            models.add(model)
    if models:
        return ("models", sorted(models))
    return ("none", [])


def parse_models(text: str) -> set:
    """Parse a comma-separated --models value. Unknown names are an error."""
    names = {name.strip() for name in text.split(",") if name.strip()}
    unknown = names - _MODEL_SET - {TOOLING}
    if unknown:
        raise ValueError(f"Unknown model(s) for --models: {', '.join(sorted(unknown))}")
    return names


def keep_nodeid(nodeid: str, models: set) -> bool:
    """True if this test belongs to one of the selected models."""
    return model_for_nodeid(nodeid) in models


def groups_for(models: Iterable[str]) -> List[str]:
    """Dependency groups of these models, in GROUPS order. A model without a group is an error."""
    models = list(models)
    unknown = [m for m in models if m not in MODEL_GROUP]
    if unknown:
        raise ValueError(f"No dependency group for: {', '.join(sorted(unknown))}")
    wanted = {MODEL_GROUP[m] for m in models}
    return [g for g in GROUPS if g in wanted]


def github_outputs(changed_files: Iterable[str]) -> List[str]:
    """Lines for $GITHUB_OUTPUT: scope, models, and heavy (run the image stages)."""
    scope, models = select(changed_files)
    heavy = scope == "full" or (scope == "models" and models != [TOOLING])
    return [f"scope={scope}", f"models={','.join(models)}", f"heavy={str(heavy).lower()}"]


def manual_outputs(text: str) -> List[str]:
    """Lines for $GITHUB_OUTPUT on a manual run: the named models, or all if none.

    Unknown names are an error, so a typo stops the run instead of testing nothing.
    """
    names = parse_models(text)
    if not names:
        return ["scope=full", "models=", "heavy=true"]
    order = MODELS + [TOOLING]
    models = sorted(names, key=order.index)
    return ["scope=models", f"models={','.join(models)}", "heavy=true"]


def group_output(group: str, scope: str, models: str, heavy: str) -> str:
    """Line for $GITHUB_OUTPUT: the models of one dependency group that this run tests.

    Empty when the run tests none of them, so CI can skip that group's image.
    """
    if heavy != "true" or scope not in ("full", "models"):
        picked: List[str] = []
    elif scope == "full":
        picked = [m for m in MODELS if MODEL_GROUP.get(m) == group]
    else:
        wanted = parse_models(models)
        picked = [m for m in MODELS if m in wanted and MODEL_GROUP.get(m) == group]
    return f"{group}={','.join(picked)}"


if __name__ == "__main__":
    # CI: git diff --name-only BASE HEAD | python tests/model_map.py >> "$GITHUB_OUTPUT"
    # Manual run: python tests/model_map.py --models "TVAE,CTGAN" >> "$GITHUB_OUTPUT"
    # One group: python tests/model_map.py --group synthcity SCOPE MODELS HEAVY
    import sys

    if len(sys.argv) == 6 and sys.argv[1] == "--group":
        print(group_output(*sys.argv[2:6]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--models":
        try:
            print("\n".join(manual_outputs(sys.argv[2])))
        except ValueError as err:
            sys.exit(str(err))
    else:
        files = [line.strip() for line in sys.stdin if line.strip()]
        print("\n".join(github_outputs(files)))
