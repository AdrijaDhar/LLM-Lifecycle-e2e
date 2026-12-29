"""Tests for the terraeval_rl reward harness.

The pure-Python pieces (block stripping, bool-flattening) are always tested.
The end-to-end `score()` tests need real `terraform`/`opa` binaries and
network access (to fetch the AWS provider once) - skipped automatically if
those aren't available, so this doesn't break CI environments without them.

Run: uv run pytest -q tests/test_terra_harness.py
"""

from __future__ import annotations

import shutil

import pytest

from forge.terra.harness import (
    FORGE_PROVIDER_BLOCK,
    _flatten_bools,
    _strip_top_level_blocks,
    max_reward,
    prepare_hcl,
    score,
)

HAS_TOOLS = shutil.which("terraform") is not None and shutil.which("opa") is not None
needs_tools = pytest.mark.skipif(not HAS_TOOLS, reason="terraform/opa not installed")


# --- pure-Python pieces: no subprocess needed -------------------------------

def test_strip_removes_simple_provider_block() -> None:
    hcl = 'provider "aws" {\n  region = "us-east-1"\n}\n\nresource "x" "y" {}'
    out = _strip_top_level_blocks(hcl)
    assert "provider" not in out
    assert 'resource "x" "y" {}' in out


def test_strip_handles_nested_braces() -> None:
    # assume_role {} nested inside provider "aws" {} - a naive regex would stop
    # at the FIRST closing brace and leave garbage behind.
    hcl = (
        'provider "aws" {\n'
        '  region = "us-east-1"\n'
        "  assume_role {\n"
        '    role_arn = "arn:aws:iam::123:role/x"\n'
        "  }\n"
        "}\n\n"
        'resource "aws_s3_bucket" "b" {}'
    )
    out = _strip_top_level_blocks(hcl)
    assert "assume_role" not in out
    assert "provider" not in out
    assert 'resource "aws_s3_bucket" "b" {}' in out


def test_strip_removes_terraform_block_too() -> None:
    hcl = (
        'terraform {\n  required_providers {\n    aws = { source = "hashicorp/aws" }\n  }\n}\n\n'
        'resource "x" "y" {}'
    )
    out = _strip_top_level_blocks(hcl)
    assert "required_providers" not in out
    assert 'resource "x" "y" {}' in out


def test_strip_is_noop_without_those_blocks() -> None:
    hcl = 'resource "aws_s3_bucket" "b" {\n  bucket = "my-bucket"\n}'
    assert _strip_top_level_blocks(hcl) == hcl


def test_prepare_hcl_injects_our_provider() -> None:
    out = prepare_hcl('resource "x" "y" {}')
    assert "skip_credentials_validation" in out
    assert 'resource "x" "y" {}' in out


def test_flatten_bools_nested() -> None:
    value = {"a": True, "b": {"c": False, "d": True}, "e": [True, False]}
    assert sorted(_flatten_bools(value)) == [False, False, True, True, True]


def test_flatten_bools_all_true() -> None:
    assert _flatten_bools({"a": True, "b": {"c": True}}) == [True, True]


def test_flatten_bools_ignores_non_bool_leaves() -> None:
    # a policy might also expose non-boolean debug values - only booleans count
    value = {"a": True, "note": "some string", "count": 3}
    assert _flatten_bools(value) == [True]


# --- end-to-end: real terraform + opa, real IaC-Eval example ----------------

GOOD_HCL = """
resource "aws_elastic_beanstalk_application" "tftest" {
  name        = "tf-test-name"
  description = "tf-test-desc"
}
"""

GOOD_REGO = """
package terraform.validation

default is_configuration_valid = false
default is_valid_eb_app = false

is_valid_eb_app {
    some i
    resource := input.configuration.root_module.resources[i]
    resource.type == "aws_elastic_beanstalk_application"
    resource.expressions.name
}

is_configuration_valid {
    is_valid_eb_app
}
"""

WRONG_RESOURCE_HCL = """
resource "aws_s3_bucket" "b" {
  bucket = "my-unrelated-bucket"
}
"""

BROKEN_HCL = "resource this is not valid { hcl at all ("


@needs_tools
def test_score_full_success_on_real_iac_eval_example() -> None:
    result = score(GOOD_HCL, GOOD_REGO)
    assert result.plan_success is True
    assert result.policy_success is True
    assert result.reward == max_reward()


@needs_tools
def test_score_plan_succeeds_but_policy_fails() -> None:
    # valid terraform, but the wrong resource type for what the policy checks
    result = score(WRONG_RESOURCE_HCL, GOOD_REGO)
    assert result.plan_success is True
    assert result.policy_success is False
    assert result.reward == 1.0  # plan_weight only


@needs_tools
def test_score_broken_hcl_gets_zero() -> None:
    result = score(BROKEN_HCL, GOOD_REGO)
    assert result.plan_success is False
    assert result.policy_success is None
    assert result.reward == 0.0
