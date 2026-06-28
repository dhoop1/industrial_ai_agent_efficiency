# Production Efficiency Agent

An AI agent that uses computer vision (the **Qwen3-VL-30B-A3B-Instruct-FP8** model)
to detect, catalogue, and calculate production line/process efficiency from
**videos (mp4)** or **images** supplied as **base64 data URLs**, and then
recommends root-cause analyses and potential solutions.

## What the agent delivers

1. **OEE (Overall Equipment Effectiveness)**
   - Identifies the **bottleneck machine** of the line and calculates **uptime/downtime** based on it.
   - Classifies the **cause of each stop**: breakdown on the machine itself, starvation
     (lack of input due to an upstream stop), blockage (downstream stop), maintenance,
     operator stop, input shortage, changeover.
   - Estimates **scrap and rework losses** per step.
   - Estimates **actual vs. ideal speed** (the Performance term) when an ideal cycle
     time is configured.
2. **Workforce coverage** by hour, shift, day, and week
   - Detects operators, counts average/peak headcount, recommends an optimal crew based
     on active stations, and analyses movement/activity styles.
3. **Robotics learning feedback**
   - Monitors robots/cobots, clusters **repeated errors**, generates **actionable
     feedback** for the programming/RL loop, and flags **optimization opportunities**.

Outputs: a structured object (JSON) and an **HTML report in the Falconi visual identity**.

<img src="docs/example_report.png" alt="Example efficiency report" width="800">


## Architecture

```
production_efficiency_agent/
├── config.py            # endpoint, model, parameters (0.5s interval, OEE thresholds)
├── schemas.py           # Pydantic models (data contract)
├── media_processing.py  # base64 data URLs -> frames (0.5s extraction via OpenCV)
├── vision_client.py     # Qwen3-VL client (OpenAI-compatible) with retry and JSON parsing
├── prompts.py           # scene-reading and synthesis prompts
├── analyzers/
│   ├── base.py          # scene reading (one vision pass over all frames)
│   ├── oee.py           # bottleneck, availability/performance/quality, root cause
│   ├── workforce.py     # coverage by hour/shift/day/week, activities
│   └── robotics.py      # error patterns, feedback, optimization
├── agent.py             # orchestrator (frames -> analyses -> synthesis)
├── report.py            # HTML report (Falconi palette, Manrope, rounded corners)
└── cli.py               # command line
```

Flow: the video is decoded and sampled into frames every **0.5s** (the spec's strategy
to keep compute/token cost down). The vision model is called **once** over all frames
(in temporal batches), producing structured per-frame observations. The three analyzers
consume that same list. Finally, the model synthesizes an executive summary and
prioritized recommendations.

## Setup

```bash
pip install -r requirements.txt
export VLLM_KEY="your_token_here"     # Bearer used by the endpoint
# optional: export VLLM_BASE_URL="http://89.169.112.191:8080/v1"
```

## Usage — CLI

```bash
python cli.py --input line.mp4 \
  --analyses oee workforce robotics \
  --start "2026-06-27 08:00" --granularity hour \
  --html report.html --json report.json
```

## Usage — library / web (data URL straight from the client)

```python
from agent import ProductionEfficiencyAgent

agent = ProductionEfficiencyAgent()
report = agent.analyze(
    data_url,                       # 'data:video/mp4;base64,...' or an image
    analyses=["oee", "workforce", "robotics"],
    source_label="Line 3 - Shift A",
)
print(report.oee.oee, report.recommendations)
```

## OEE methodology (what is measured vs. estimated)

`OEE = Availability × Performance × Quality`

- **Availability**: derived directly from the bottleneck machine's running vs. stopped
  time across the sampled frames. **Most reliable.**
- **Quality**: derived from the **defect ratio** across frames (ratios are robust to the
  double counting inherent to video sampling).
- **Performance**: estimated from throughput vs. ideal cycle time **when one is supplied**
  in `config.oee.ideal_cycle_time_s`. Without it, the term is flagged as not measurable
  from video and the agent recommends integrating **MES/PLC** data — it does not invent
  the number.

Stop-cause attribution: for each bottleneck stop, the agent inspects the state of the
neighbouring machines within a time window and classifies it as starvation, blockage,
self-breakdown, maintenance, operator stop, or input shortage.

## Recommended calibration

- Provide `ideal_cycle_time_s` per machine to enable the Performance term.
- Provide `planned_production_time_s` if planned time differs from the observed window.
- Tune `min_stop_duration_s` (micro-stops) and `frame_interval_s` for the line.
- Provide `--start` (wall-clock time) to bucket coverage by shift/day/week.

## Limitations (transparency)

- Estimates come from **frame sampling** of a single camera; absolute unit counts are
  approximate. For investment decisions, **validate against MES/PLC/SCADA**.
- The bottleneck choice is heuristic (configured ideal cycle or utilization) and should
  be checked against the line's real layout/takt.
- Detection quality depends on camera angle, lighting, and occlusion.

## Notes

- The key is never embedded in the code — it is read from `VLLM_KEY` in the environment.
- The report colors are hardcoded per the brand book; off-white background, no gridlines,
  Manrope font, rounded corners.
