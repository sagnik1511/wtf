"""Read-only configuration preflight; never constructs a world or learner."""

import argparse
import json

from wtf.config import load


def main():
    """Check every requested environment before returning a process status."""
    parser = argparse.ArgumentParser(
        description="Validate fresh environment configurations without running them"
    )
    parser.add_argument("environment", nargs="*", help="JSON paths or bundled presets")
    parser.add_argument(
        "--all-presets", action="store_true", help="Also check every bundled preset"
    )
    parser.add_argument("--json", action="store_true", help="Print a JSON result list")
    args = parser.parse_args()
    sources = list(args.environment)
    if args.all_presets:
        # Preset enumeration is startup-only and supports installed wheels.
        # pylint: disable=import-outside-toplevel
        from wtf.resources import preset_names

        sources.extend(preset_names())
    if not sources:
        parser.error("provide an environment or --all-presets")
    reports = []
    for source in dict.fromkeys(sources):
        try:
            config = load(source)
        except (ValueError, OSError, UnicodeError) as error:
            reports.append({"source": source, "valid": False, "error": str(error)})
        else:
            reports.append(
                {
                    "source": source,
                    "valid": True,
                    "name": config["name"],
                    "species": list(config["species"]),
                    "brains": {k: v["type"] for k, v in config["brains"].items()},
                }
            )
    if args.json:
        print(json.dumps(reports, allow_nan=False, indent=2))
    else:
        for report in reports:
            detail = report.get("error", report.get("name"))
            print(
                f"{'VALID' if report['valid'] else 'INVALID'} {report['source']}: {detail}"
            )
    if any(not report["valid"] for report in reports):
        raise SystemExit(2)
