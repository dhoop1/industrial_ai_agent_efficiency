"""
HTML report renderer (Falconi visual identity).

Brand rules applied (hardcoded, no CSS variables):
  - off-white background #EAEBE9 (not pure white)
  - olive #7A7423 as base, lime #A7E82B only as an accent (never lime text on off-white)
  - Manrope typeface, rounded corners on cards, no chart grid lines, minimalist
"""

from __future__ import annotations

import html
from typing import List

from schemas import AgentReport

# Falconi palette (Brand Book 2021) — hardcoded per brand guidance.
OLIVE = "#7A7423"
LIME = "#A7E82B"
OFFWHITE = "#EAEBE9"
BLACK = "#000000"
ORANGE = "#FF7628"
BLUE = "#61C2FF"
CARD_BG = "#FFFFFF"


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _kpi(label: str, value: str, accent: str = OLIVE) -> str:
    return f"""
    <div class="kpi">
      <div class="kpi-value" style="color:{accent}">{html.escape(value)}</div>
      <div class="kpi-label">{html.escape(label)}</div>
    </div>"""


def _bar(label: str, ratio: float, color: str) -> str:
    width = max(0.0, min(1.0, ratio)) * 100
    return f"""
    <div class="bar-row">
      <div class="bar-label">{html.escape(label)}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:{width:.1f}%;background:{color}"></div>
      </div>
      <div class="bar-val">{_pct(ratio)}</div>
    </div>"""


def _oee_section(r: AgentReport) -> str:
    o = r.oee
    if not o:
        return ""
    cause_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td style='text-align:right'>{v:.1f}s</td></tr>"
        for k, v in sorted(o.downtime_by_cause_s.items(), key=lambda kv: kv[1], reverse=True)
    ) or "<tr><td colspan='2'>No discrete downtime events detected.</td></tr>"

    stops = "".join(
        f"<tr><td>{e.start_s:.1f}–{e.end_s:.1f}s</td><td>{html.escape(e.cause.value)}</td>"
        f"<td>{html.escape(e.cause_detail)}</td></tr>"
        for e in o.stop_events[:12]
    ) or "<tr><td colspan='3'>None</td></tr>"

    return f"""
    <section class="card">
      <h2>OEE — Overall Equipment Effectiveness</h2>
      <p class="muted">Bottleneck: <strong>{html.escape(str(o.bottleneck_machine_id))}</strong> — {html.escape(o.bottleneck_rationale)}</p>
      <div class="kpi-grid">
        {_kpi("OEE", _pct(o.oee), OLIVE)}
        {_kpi("Availability", _pct(o.availability), OLIVE)}
        {_kpi("Performance", _pct(o.performance), OLIVE)}
        {_kpi("Quality", _pct(o.quality), OLIVE)}
      </div>
      <div class="bars">
        {_bar("Availability", o.availability, OLIVE)}
        {_bar("Performance", o.performance, ORANGE)}
        {_bar("Quality", o.quality, BLUE)}
      </div>
      <div class="two-col">
        <div>
          <h3>Downtime by cause</h3>
          <table><tbody>{cause_rows}</tbody></table>
          <p class="muted">Run {o.run_time_s:.0f}s · Down {o.downtime_s:.0f}s · Planned {o.planned_production_time_s:.0f}s</p>
        </div>
        <div>
          <h3>Quality &amp; speed</h3>
          <table><tbody>
            <tr><td>Good units (est.)</td><td style="text-align:right">{o.good_units}</td></tr>
            <tr><td>Defective (est.)</td><td style="text-align:right">{o.defective_units}</td></tr>
            <tr><td>Rework signals</td><td style="text-align:right">{o.rework_units_est}</td></tr>
          </tbody></table>
          <p class="muted">{html.escape(o.speed_loss_notes)}</p>
        </div>
      </div>
      <h3>Stop events (first 12)</h3>
      <table><thead><tr><th>Window</th><th>Cause</th><th>Detail</th></tr></thead>
      <tbody>{stops}</tbody></table>
    </section>"""


def _workforce_section(r: AgentReport) -> str:
    w = r.workforce
    if not w:
        return ""
    acts = "".join(
        f"<tr><td>{html.escape(k)}</td><td style='text-align:right'>{_pct(v)}</td></tr>"
        for k, v in sorted(w.activity_distribution.items(), key=lambda kv: kv[1], reverse=True)
    ) or "<tr><td colspan='2'>No worker activity observed.</td></tr>"

    buckets = "".join(
        f"<tr><td>{html.escape(b.label)}</td><td style='text-align:right'>{b.avg_workers:.1f}</td>"
        f"<td style='text-align:right'>{b.active_stations:.1f}</td>"
        f"<td style='text-align:right'>{_pct(b.coverage_ratio)}</td></tr>"
        for b in w.coverage_by_bucket[:24]
    ) or "<tr><td colspan='4'>No buckets.</td></tr>"

    return f"""
    <section class="card">
      <h2>Workforce coverage</h2>
      <div class="kpi-grid">
        {_kpi("Avg operators", f"{w.avg_workers:.1f}", OLIVE)}
        {_kpi("Peak operators", str(w.peak_workers), OLIVE)}
        {_kpi("Recommended", f"{w.recommended_operators:.1f}", ORANGE)}
      </div>
      <p class="muted">{html.escape(w.movement_notes)}</p>
      <div class="two-col">
        <div>
          <h3>Activity mix</h3>
          <table><tbody>{acts}</tbody></table>
        </div>
        <div>
          <h3>Coverage by {html.escape('bucket')}</h3>
          <table><thead><tr><th>Bucket</th><th>Avg</th><th>Stations</th><th>Coverage</th></tr></thead>
          <tbody>{buckets}</tbody></table>
        </div>
      </div>
    </section>"""


def _robotics_section(r: AgentReport) -> str:
    rb = r.robotics
    if not rb:
        return ""
    patterns = "".join(
        f"<tr><td>{html.escape(p.robot_id)}</td><td>{html.escape(p.error_type)}</td>"
        f"<td style='text-align:right'>{p.occurrences}</td><td>{html.escape(p.suggested_feedback)}</td></tr>"
        for p in rb.error_patterns[:12]
    ) or "<tr><td colspan='4'>No recurring errors detected.</td></tr>"

    opps = "".join(f"<li>{html.escape(o)}</li>" for o in rb.optimization_opportunities)

    return f"""
    <section class="card">
      <h2>Robotics learning feedback</h2>
      <div class="kpi-grid">
        {_kpi("Robots", str(len(rb.robots_observed)), OLIVE)}
        {_kpi("Actions", str(rb.total_actions), OLIVE)}
        {_kpi("Errors", str(rb.total_errors), ORANGE)}
        {_kpi("Error rate", _pct(rb.error_rate), ORANGE)}
      </div>
      <h3>Recurring error patterns &amp; feedback</h3>
      <table><thead><tr><th>Robot</th><th>Error</th><th>Count</th><th>Suggested feedback</th></tr></thead>
      <tbody>{patterns}</tbody></table>
      <h3>Optimisation opportunities</h3>
      <ul>{opps}</ul>
    </section>"""


def _recommendations_section(r: AgentReport) -> str:
    if not r.recommendations and not r.executive_summary:
        return ""
    pr_color = {"high": ORANGE, "medium": OLIVE, "low": BLUE}
    recs = "".join(
        f"""
        <div class="rec">
          <div class="rec-head">
            <span class="tag" style="background:{pr_color.get(rec.priority, OLIVE)}">{html.escape(rec.priority)}</span>
            <span class="rec-area">{html.escape(rec.area)}</span>
          </div>
          <p class="rec-find"><strong>Finding:</strong> {html.escape(rec.finding)}</p>
          <p><strong>Root cause:</strong> {html.escape(rec.root_cause)}</p>
          <p><strong>Action:</strong> {html.escape(rec.recommendation)}</p>
          <p class="muted"><strong>Expected impact:</strong> {html.escape(rec.expected_impact)}</p>
        </div>"""
        for rec in r.recommendations
    )
    return f"""
    <section class="card highlight">
      <h2>Executive summary &amp; recommendations</h2>
      <p class="summary">{html.escape(r.executive_summary)}</p>
      {recs}
    </section>"""


def render_html(report: AgentReport) -> str:
    sections = "".join(
        [
            _recommendations_section(report),
            _oee_section(report),
            _workforce_section(report),
            _robotics_section(report),
        ]
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Production Line Efficiency Analysis — {html.escape(report.source_label)}</title>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px;
    background: {OFFWHITE}; color: {BLACK};
    font-family: 'Manrope', system-ui, sans-serif; line-height: 1.5;
  }}
  header h1 {{ font-weight: 800; font-size: 26px; margin: 0 0 4px; color: {OLIVE}; }}
  header .meta {{ color: #555; font-size: 13px; margin-bottom: 24px; }}
  .card {{
    background: {CARD_BG}; border-radius: 18px; padding: 24px 28px;
    margin-bottom: 22px; box-shadow: 0 2px 10px rgba(0,0,0,0.05);
  }}
  .card.highlight {{ border: 2px solid {OLIVE}; }}
  h2 {{ font-weight: 800; font-size: 19px; margin: 0 0 12px; color: {BLACK}; }}
  h3 {{ font-weight: 600; font-size: 14px; margin: 18px 0 8px; color: {OLIVE}; text-transform: uppercase; letter-spacing: .04em; }}
  .muted {{ color: #666; font-size: 13px; }}
  .kpi-grid {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 8px 0 16px; }}
  .kpi {{ background: {OFFWHITE}; border-radius: 14px; padding: 14px 18px; min-width: 120px; flex: 1; }}
  .kpi-value {{ font-weight: 800; font-size: 26px; }}
  .kpi-label {{ font-size: 12px; color: #555; margin-top: 2px; }}
  .bars {{ margin: 8px 0 4px; }}
  .bar-row {{ display: flex; align-items: center; gap: 12px; margin: 6px 0; }}
  .bar-label {{ width: 110px; font-size: 13px; }}
  .bar-track {{ flex: 1; background: {OFFWHITE}; border-radius: 10px; height: 14px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 10px; }}
  .bar-val {{ width: 56px; text-align: right; font-size: 13px; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid {OFFWHITE}; vertical-align: top; }}
  th {{ color: #555; font-weight: 600; }}
  .two-col {{ display: flex; gap: 28px; flex-wrap: wrap; }}
  .two-col > div {{ flex: 1; min-width: 260px; }}
  .summary {{ font-size: 15px; }}
  .rec {{ background: {OFFWHITE}; border-radius: 14px; padding: 14px 16px; margin: 10px 0; }}
  .rec-head {{ display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }}
  .tag {{ color: {BLACK}; font-size: 11px; font-weight: 800; padding: 2px 10px; border-radius: 999px; text-transform: uppercase; }}
  .rec-area {{ font-weight: 600; color: {OLIVE}; }}
  .rec p {{ margin: 3px 0; font-size: 13px; }}
  ul {{ margin: 6px 0; padding-left: 20px; font-size: 13px; }}
</style>
</head>
<body>
  <header>
    <h1>Production Line Efficiency Analysis</h1>
    <div class="meta">
      Source: {html.escape(report.source_label)} · Type: {html.escape(report.media_type)} ·
      {report.frames_analysed} frames · {report.observed_duration_s:.0f}s observed ·
      Generated by Production Efficiency Agent (Qwen3-VL)
    </div>
  </header>
  {sections}
  <p class="muted">Estimates derived from sampled video frames. Validate against MES/PLC data before making investment decisions.</p>
</body>
</html>"""
