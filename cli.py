"""
Command-line entry point.

Examples:
    export VLLM_KEY=your_token_here
    python cli.py --input line.mp4 --analyses oee workforce robotics \\
        --start "2026-06-27 08:00" --granularity hour \\
        --html report.html --json report.json

The input file is read from disk and converted to a base64 data URL, which is the
agent's native input format (the same data URLs can be passed directly from a web
client without going through the filesystem).
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from agent import ALL_ANALYSES, ProductionEfficiencyAgent
from report import render_html


def file_to_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime is None:
        mime = "video/mp4" if path.suffix.lower() == ".mp4" else "application/octet-stream"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def parse_start(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(f"Unrecognised datetime: {value}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Production line efficiency analysis agent")
    p.add_argument("--input", required=True, help="Path to an image or .mp4 video")
    p.add_argument(
        "--analyses", nargs="+", default=list(ALL_ANALYSES),
        choices=list(ALL_ANALYSES), help="Which analyses to run",
    )
    p.add_argument("--start", type=parse_start, default=None,
                   help="Wall-clock start of the footage, e.g. '2026-06-27 08:00'")
    p.add_argument("--granularity", default="hour",
                   choices=["hour", "shift", "day", "week"],
                   help="Workforce coverage bucketing")
    p.add_argument("--no-synthesis", action="store_true",
                   help="Skip the LLM root-cause/recommendation synthesis step")
    p.add_argument("--html", default=None, help="Write an HTML report to this path")
    p.add_argument("--json", default=None, help="Write the raw JSON report to this path")
    args = p.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input not found: {in_path}", file=sys.stderr)
        return 2

    data_url = file_to_data_url(in_path)

    agent = ProductionEfficiencyAgent()
    report = agent.analyze(
        data_url,
        analyses=args.analyses,
        source_label=in_path.name,
        start_datetime=args.start,
        coverage_granularity=args.granularity,
        synthesise=not args.no_synthesis,
    )

    report_dict = report.model_dump(exclude_none=True)
    if args.json:
        Path(args.json).write_text(json.dumps(report_dict, indent=2, default=str), encoding="utf-8")
        print(f"Wrote JSON report -> {args.json}")
    if args.html:
        Path(args.html).write_text(render_html(report), encoding="utf-8")
        print(f"Wrote HTML report -> {args.html}")
    if not args.json and not args.html:
        print(json.dumps(report_dict, indent=2, default=str))

    # Console headline.
    if report.oee:
        print(
            f"\nOEE: {report.oee.oee*100:.1f}%  "
            f"(A {report.oee.availability*100:.0f}% · "
            f"P {report.oee.performance*100:.0f}% · "
            f"Q {report.oee.quality*100:.0f}%)  "
            f"bottleneck={report.oee.bottleneck_machine_id}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
