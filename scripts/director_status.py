"""Read-only, local status report for a Director project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import director_contracts as dc
from director_schema import MILESTONES
from rig_errors import RigError


def _artifact_report(root, refs):
    """Check exact referenced bytes with Director's bounded, no-follow reader."""
    reports = []
    for artifact in refs:
        try:
            dc._read_artifact(root, artifact)
        except RigError as exc:
            reports.append({"path": artifact["path"], "verified": False,
                            "diagnostic": str(exc)})
        else:
            reports.append({"path": artifact["path"], "verified": True,
                            "diagnostic": None})
    return reports


def _unique_references(value):
    """Keep the first occurrence of each full artifact reference."""
    refs = []
    seen = set()
    for artifact in dc.artifact_references(value):
        identity = json.dumps(artifact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if identity not in seen:
            seen.add(identity)
            refs.append(artifact)
    return refs


def build_report(project, root):
    """Return recorded project claims plus independent current evidence checks."""
    by_name = {item["name"]: item for item in project["milestones"]}
    milestones = []
    for name in MILESTONES:
        item = by_name[name]
        # The v1 contract has no v2 report fields. Keep that absence unknown.
        has_v2_report = project["schema_version"] == 2
        evidence = item.get("evidence", [])
        checks = _artifact_report(root, evidence)
        all_refs = _unique_references(item)
        artifact_checks = _artifact_report(root, all_refs)
        milestones.append({
            "name": name,
            "status": item["status"],
            "scope": item.get("scope"),
            "authority": item.get("authority"),
            "diagnostics": item.get("diagnostics", []),
            "failure_reason": item.get("failure_reason") if has_v2_report else None,
            "remaining_work": item.get("remaining_work") if has_v2_report else None,
            "required_inputs": item.get("required_inputs") if has_v2_report else None,
            "artifact_refs": item.get("artifact_refs") if has_v2_report else None,
            "validation_results": item.get("validation_results") if has_v2_report else None,
            "evidence": evidence,
            "evidence_refs": item.get("evidence_refs") if has_v2_report else None,
            "evidence_checks": checks,
            "evidence_verified": all(check["verified"] for check in checks) if checks else None,
            "artifact_checks": artifact_checks,
            "artifacts_verified": all(check["verified"] for check in artifact_checks) if artifact_checks else None,
        })
    return {"project_id": project["id"], "schema_version": project["schema_version"],
            "status": project["status"], "milestones": milestones}


def _text(report):
    lines = [f"Project {report['project_id']} (schema v{report['schema_version']}): {report['status']}"]
    for item in report["milestones"]:
        lines.append(f"\n{item['name']}: {item['status']}")
        lines.append(f"  scope: {item['scope'] if item['scope'] is not None else 'unknown'}")
        lines.append(f"  authority: {item['authority'] if item['authority'] is not None else 'unknown'}")
        for diagnostic in item["diagnostics"]:
            lines.append("  diagnostic: " + json.dumps(diagnostic, ensure_ascii=False, sort_keys=True))
        for key in ("failure_reason", "remaining_work"):
            if item[key] is not None:
                lines.append(f"  {key}: {json.dumps(item[key], ensure_ascii=False)}")
            elif report["schema_version"] == 1:
                lines.append(f"  {key}: unknown")
        if item["artifact_checks"]:
            evidence_paths = {ref["path"] for ref in item["evidence"]}
            for check in item["artifact_checks"]:
                state = "verified" if check["verified"] else "not verified"
                kind = "evidence" if check["path"] in evidence_paths else "input/artifact/validation reference"
                lines.append(f"  {kind} {check['path']}: {state}")
                if check["diagnostic"]:
                    lines.append(f"    {check['diagnostic']}")
        else:
            lines.append("  evidence: none recorded")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="Director project JSON file")
    parser.add_argument("--root", default=".", help="supplied root for referenced artifact checks")
    parser.add_argument("--json", action="store_true", help="write deterministic JSON")
    args = parser.parse_args(argv)
    try:
        project = dc.load_document(args.project)
        if project["kind"] != "director-project":
            raise RigError("DIRECTOR_KIND", "Input is not a Director project.", stage="director")
        report = build_report(project, Path(args.root))
        output = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n" if args.json else _text(report)
        sys.stdout.write(output)
        return 0
    except RigError as exc:
        print(f"{exc.report['code']}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
