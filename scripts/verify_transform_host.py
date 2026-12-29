"""Admit only a successful Atlas Windows NVIDIA run of the pinned RITK workflow."""
import json
import os
import re
import subprocess
import time

REPO = "ryancinsight/atlas"
WORKFLOW = "ryancinsight/ritk/.github/workflows/transform-qualification.yml"
OWNER = "ryancinsight"


def api(path):
    return json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/{path}"], timeout=45
    ))


def matches(run, revision):
    """Both the caller ref and the resolved reusable workflow must pin this head."""
    return (
        run["repository"]["full_name"] == REPO
        and run["head_repository"]["full_name"] == REPO
        and run["actor"]["login"] == OWNER
        and run["head_branch"] == f"qualification/ritk-transform-{revision}"
        and run["event"] == "push"
        and run["path"] == ".github/workflows/ritk-transform.yml"
        and any(
            item["sha"] == revision and item["path"] == f"{WORKFLOW}@{revision}"
            for item in run.get("referenced_workflows", [])
        )
    )


def verified(job):
    """A skipped or hosted job, absent GPU check or missing accuracy step fails."""
    passed = {s["name"] for s in job["steps"] if s["conclusion"] == "success"}
    return (
        job["conclusion"] == "success"
        and {"self-hosted", "Windows", "X64"} <= set(job["labels"])
        and {"Verify runner and toolchain", "Check release accuracy and measure sequential CPU inference"} <= passed
    )


def main():
    revision = os.environ["REVISION"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a full commit ID")
    branch = f"qualification/ritk-transform-{revision}"
    until = time.monotonic() + 65 * 60
    while time.monotonic() < until:
        listing = api(f"actions/runs?branch={branch}&event=push&per_page=10")
        for item in listing["workflow_runs"]:
            if item["path"] != ".github/workflows/ritk-transform.yml":
                continue
            run = api(f"actions/runs/{item['id']}")
            if run["status"] != "completed":
                break
            if not matches(run, revision) or run["conclusion"] != "success":
                raise SystemExit(f"Missing or failed pinned qualification: {run['html_url']}")
            jobs = api(f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs")
            if not any(verified(job) for job in jobs["jobs"]):
                raise SystemExit("No successful Windows NVIDIA release tests and timings")
            print(f"Verified {revision} on Windows NVIDIA: {run['html_url']}")
            return
        time.sleep(60)
    raise SystemExit(f"No completed Atlas qualification for {revision}")


if __name__ == "__main__":
    main()
