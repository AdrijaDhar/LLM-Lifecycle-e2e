"""Pull real, permissively-licensed .tf files from GitHub for the SFT corpus.

Why GitHub search instead of an HF dataset: The Stack v2's bulk content needs
a Software Heritage agreement; its HF listing (and the-stack-smol) are gated
(need an HF account to accept terms - not set up here); codeparrot/github-code
uses a legacy loading script the current `datasets` library no longer
supports. Pulling directly from GitHub's API sidesteps all three and gives us
direct control over license filtering.

Uses `gh` (already authenticated in this environment) rather than a bare HTTP
client - reuses its auth handling, and GitHub's code search only lets an
authenticated user do 30 req/min anyway, so nothing is lost.

Strategy: GitHub's code search caps any single query at 1000 results, so one
`extension:tf` query alone would barely scratch the surface and be dominated
by whatever repos rank highest for that exact query. We instead run many
queries - one per common AWS Terraform resource type - and dedupe across them,
which both gets more total files and naturally diversifies the resource types
covered (directly useful later: IaC-Eval's own scenarios are AWS-resource
specific).

    uv run python scripts/download_terraform_corpus.py --target-files 8000
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]

# SPDX ids we're comfortable training on. NOASSERTION / null (no license
# declared) are excluded - that's "all rights reserved" by default, not
# permissive. Copyleft (GPL/AGPL) excluded too, to keep this uncomplicated.
PERMISSIVE_LICENSES = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "mpl-2.0", "0bsd", "unlicense"}

# One query per resource type diversifies results past GitHub's 1000-per-query
# cap and biases toward AWS content, matching IaC-Eval's own scope.
RESOURCE_TYPES = [
    "aws_instance", "aws_s3_bucket", "aws_lambda_function", "aws_iam_role", "aws_iam_policy",
    "aws_security_group", "aws_vpc", "aws_subnet", "aws_route_table", "aws_internet_gateway",
    "aws_nat_gateway", "aws_rds_instance", "aws_db_instance", "aws_dynamodb_table",
    "aws_ecs_service", "aws_ecs_cluster", "aws_eks_cluster", "aws_cloudwatch_log_group",
    "aws_cloudwatch_metric_alarm", "aws_sns_topic", "aws_sqs_queue", "aws_route53_record",
    "aws_route53_zone", "aws_elastic_beanstalk_application", "aws_autoscaling_group",
    "aws_lb", "aws_elb", "aws_cloudfront_distribution", "aws_api_gateway_rest_api",
    "aws_ecr_repository", "aws_kms_key", "aws_secretsmanager_secret", "aws_ssm_parameter",
    "aws_efs_file_system", "aws_elasticache_cluster", "aws_sagemaker_notebook_instance",
    "aws_glue_job", "aws_kinesis_stream", "aws_codebuild_project", "aws_codepipeline",
    "aws_acm_certificate", "aws_vpc_endpoint", "aws_launch_template", "aws_iam_instance_profile",
]

_SEARCH_PAUSE_S = 2.2  # 30 req/min cap -> stay safely under it


def _gh_json(args: list[str]):
    result = subprocess.run(["gh", "api"] + args, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return None


def search_files(resource_type: str, max_pages: int = 3) -> list[dict]:
    items = []
    for page in range(1, max_pages + 1):
        q = f'extension:tf resource "{resource_type}" language:HCL'
        data = _gh_json(["-X", "GET", "search/code", "-f", f"q={q}", "-f", f"page={page}", "-f", "per_page=100"])
        time.sleep(_SEARCH_PAUSE_S)
        if not data or not data.get("items"):
            break
        for it in data["items"]:
            items.append({"repo": it["repository"]["full_name"], "path": it["path"], "sha": it["sha"]})
        if len(data["items"]) < 100:
            break
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-files", type=int, default=8000)
    ap.add_argument("--max-pages-per-query", type=int, default=3, help="100 results/page, GitHub caps at 1000/query")
    ap.add_argument("--max-file-kb", type=int, default=200)
    ap.add_argument("--shard-size", type=int, default=2000, help="docs per output shard")
    args = ap.parse_args()

    out_dir = REPO_ROOT / "data" / "terra" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    seen: set[tuple[str, str]] = set()
    for shard in out_dir.glob("shard_*.jsonl"):
        with shard.open() as f:
            for line in f:
                rec = json.loads(line)
                seen.add((rec["repo"], rec["path"]))
    if seen:
        print(f"resuming: {len(seen):,} files already saved")

    print(f"searching across {len(RESOURCE_TYPES)} resource-type queries "
          f"(~{_SEARCH_PAUSE_S}s/request, {args.max_pages_per_query} pages each)...")
    candidates: dict[tuple[str, str], str] = {}  # (repo, path) -> sha
    for rt in tqdm(RESOURCE_TYPES, desc="search"):
        for item in search_files(rt, args.max_pages_per_query):
            key = (item["repo"], item["path"])
            if key not in seen:
                candidates[key] = item["sha"]
        if len(candidates) >= args.target_files * 3:  # headroom for license rejects
            break
    print(f"found {len(candidates):,} unique candidate files "
          f"across {len({r for r, _ in candidates})} repos")

    license_cache: dict[str, str | None] = {}
    n_written = n_no_license = n_too_big = n_fetch_fail = 0

    existing_shards = sorted(out_dir.glob("shard_*.jsonl"))
    if existing_shards:
        last_shard = existing_shards[-1]
        shard_idx = int(last_shard.stem.split("_")[1])
        shard_count = sum(1 for _ in last_shard.open())
        shard_f = last_shard.open("a", encoding="utf-8")
    else:
        shard_idx = 0
        shard_count = 0
        shard_f = (out_dir / f"shard_{shard_idx:05d}.jsonl").open("w", encoding="utf-8")

    pbar = tqdm(candidates.items(), desc="fetch", total=len(candidates))
    for (repo, path), sha in pbar:
        if n_written >= args.target_files:
            break

        if repo not in license_cache:
            info = _gh_json([f"/repos/{repo}"])
            spdx = (info or {}).get("license", {}) or {}
            spdx_id = (spdx.get("spdx_id") or "").lower()
            license_cache[repo] = spdx_id if spdx_id in PERMISSIVE_LICENSES else None
        license_id = license_cache[repo]
        if license_id is None:
            n_no_license += 1
            continue

        blob = _gh_json([f"/repos/{repo}/git/blobs/{sha}"])
        if not blob or blob.get("encoding") != "base64":
            n_fetch_fail += 1
            continue
        try:
            content = base64.b64decode(blob["content"]).decode("utf-8", errors="ignore")
        except Exception:
            n_fetch_fail += 1
            continue
        if len(content.encode("utf-8")) > args.max_file_kb * 1024:
            n_too_big += 1
            continue

        rec = {"repo": repo, "path": path, "license": license_id, "content": content}
        shard_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_written += 1
        shard_count += 1
        if shard_count >= args.shard_size:
            shard_f.close()
            shard_idx += 1
            shard_f = (out_dir / f"shard_{shard_idx:05d}.jsonl").open("w", encoding="utf-8")
            shard_count = 0
        pbar.set_postfix(kept=n_written, no_license=n_no_license)

    shard_f.close()
    print(f"\nwrote {n_written:,} files "
          f"(rejected: {n_no_license:,} no permissive license, {n_too_big:,} too large, {n_fetch_fail:,} fetch failed)")
    print(f"-> data/terra/raw/  ({shard_idx + 1} shards)")


if __name__ == "__main__":
    main()
