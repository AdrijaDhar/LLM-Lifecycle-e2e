"""terraeval_rl: a verifiable reward for generated Terraform, built on the real
tools - `terraform plan` and `opa eval` - not a text-similarity proxy.

Pipeline (reproduces IaC-Eval's own scoring, see docs/lessons.md B0):

    model HCL -> [strip its provider/terraform blocks, inject our own -
                  credential-free, deterministic] -> terraform init (cached)
              -> terraform plan -> terraform show -json -> opa eval (Rego intent)

Reward is STAGED, not all-or-nothing - a plan that's syntactically/schema valid
but misses the policy intent still earns partial credit. An all-or-nothing
reward risks the classic RLVR collapse: if every sampled completion in a GRPO
group scores exactly 0, there's no advantage signal to learn from. Staging
keeps a gradient available even when nothing in a group is fully correct yet.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

# Our own provider config - credential-free, deterministic. We inject this
# ourselves rather than trust whatever provider block a model generates: the
# modern AWS provider (v6+) calls STS to validate credentials even for `plan`
# unless these skip_* flags are set, and letting the *thing being scored*
# also control the scoring environment's credentials is bad harness design
# regardless.
FORGE_PROVIDER_BLOCK = """
terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region                      = "us-east-1"
  access_key                  = "fake"
  secret_key                  = "fake"
  skip_credentials_validation = true
  skip_requesting_account_id  = true
  skip_metadata_api_check     = true
  skip_region_validation      = true
}
"""

_BLOCK_HEAD = re.compile(r'(?:^|\n)\s*(provider\s+"aws"|terraform)\s*\{')


def _strip_top_level_blocks(hcl: str) -> str:
    """Remove every top-level `provider "aws" { ... }` and `terraform { ... }`
    block via brace-depth tracking - a plain regex can't handle nested braces
    (e.g. `assume_role { ... }` inside a provider block)."""
    out = hcl
    while True:
        m = _BLOCK_HEAD.search(out)
        if not m:
            return out
        start = m.start(1)
        i = m.end()
        depth = 1
        while i < len(out) and depth > 0:
            if out[i] == "{":
                depth += 1
            elif out[i] == "}":
                depth -= 1
            i += 1
        out = out[:start] + out[i:]


def prepare_hcl(model_hcl: str) -> str:
    """Strip the model's own provider/terraform blocks and prepend ours."""
    return FORGE_PROVIDER_BLOCK + "\n" + _strip_top_level_blocks(model_hcl)


@dataclass
class PlanResult:
    success: bool
    output: str
    error: str
    timed_out: bool = False


def run_plan(hcl: str, workdir: Path, timeout: float = 100.0) -> tuple[PlanResult, Path | None]:
    """Write hcl to workdir/main.tf, init + plan. Returns (result, plan_out_path)."""
    (workdir / "main.tf").write_text(hcl, encoding="utf-8", errors="ignore")

    init = subprocess.run(
        ["terraform", "init", "-input=false", "-no-color"],
        cwd=workdir, capture_output=True, text=True, timeout=timeout,
    )
    if init.returncode != 0:
        return PlanResult(False, init.stdout, init.stderr), None

    plan_out = workdir / "plan.out"
    try:
        plan = subprocess.run(
            ["terraform", "plan", "-out", str(plan_out), "-input=false", "-no-color"],
            cwd=workdir, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return PlanResult(False, "", "plan timed out", timed_out=True), None

    if plan.returncode != 0:
        return PlanResult(False, plan.stdout, plan.stderr), None
    return PlanResult(True, "success", "no error"), plan_out


def plan_to_json(plan_out: Path, workdir: Path) -> dict | None:
    result = subprocess.run(
        ["terraform", "show", "-json", str(plan_out)],
        cwd=workdir, capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return None


def _flatten_bools(value) -> list[bool]:
    """Recursively pull every boolean leaf out of OPA's nested result value -
    IaC-Eval's own convention: policy passes iff every rule it defines is true."""
    out: list[bool] = []
    if isinstance(value, bool):
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            out.extend(_flatten_bools(v))
    elif isinstance(value, list):
        for v in value:
            out.extend(_flatten_bools(v))
    return out


def opa_eval(plan_json: dict, rego_policy: str, workdir: Path) -> tuple[bool | None, str]:
    """Returns (passed, detail). passed=None means OPA itself errored (policy
    file didn't parse, etc.) - distinct from passed=False (parsed fine, a rule
    failed)."""
    plan_path = workdir / "plan.json"
    policy_path = workdir / "policy.rego"
    plan_path.write_text(json.dumps(plan_json), encoding="utf-8")
    policy_path.write_text(rego_policy, encoding="utf-8", errors="ignore")

    is_v1 = "import rego.v1" in rego_policy
    cmd = ["opa", "eval"]
    if not is_v1:
        cmd.append("--v0-compatible")
    cmd += ["-i", str(plan_path), "-d", str(policy_path), "data"]

    result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None, f"opa produced no parseable output: {result.stdout[:500]} {result.stderr[:500]}"

    if "errors" in parsed:
        return None, f"opa parse/eval error: {parsed['errors']}"
    try:
        value = parsed["result"][0]["expressions"][0]["value"]
    except (KeyError, IndexError):
        return None, f"unexpected opa result shape: {parsed}"

    leaves = _flatten_bools(value)
    if not leaves:
        return None, f"policy defined no boolean rules to check: {value}"
    passed = all(leaves)
    return passed, ("all rules passed" if passed else f"rule violation: {value}")


@dataclass
class RewardResult:
    reward: float
    plan_success: bool
    policy_success: bool | None  # None = plan failed (never reached OPA) or OPA errored
    detail: str


def score(
    model_hcl: str,
    rego_policy: str,
    *,
    plan_weight: float = 1.0,
    policy_weight: float = 3.0,
    timeout: float = 100.0,
    keep_tmp: bool = False,
) -> RewardResult:
    """The reward function: 0 if plan fails, plan_weight if plan succeeds but the
    policy doesn't, plan_weight + policy_weight if both succeed."""
    hcl = prepare_hcl(model_hcl)

    with tempfile.TemporaryDirectory(prefix="terraeval_") as tmp:
        workdir = Path(tmp)
        try:
            plan_result, plan_out = run_plan(hcl, workdir, timeout=timeout)
        except subprocess.TimeoutExpired:
            return RewardResult(0.0, False, None, "terraform init timed out")

        if not plan_result.success:
            return RewardResult(0.0, False, None, f"plan failed: {plan_result.error[:800]}")

        plan_json = plan_to_json(plan_out, workdir)
        if plan_json is None:
            return RewardResult(plan_weight, True, None, "plan succeeded but `terraform show -json` failed")

        passed, detail = opa_eval(plan_json, rego_policy, workdir)
        if passed is None:
            return RewardResult(plan_weight, True, None, detail)
        if passed:
            return RewardResult(plan_weight + policy_weight, True, True, detail)
        return RewardResult(plan_weight, True, False, detail)


def max_reward(plan_weight: float = 1.0, policy_weight: float = 3.0) -> float:
    return plan_weight + policy_weight
