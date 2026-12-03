"""Generate the theme-aware GEP compact-state and selective-memory flow."""

# Long SVG literal attributes retain readable coordinate/style groupings.
# pylint: disable=line-too-long

import argparse
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/assets/diagrams/gep-policy.svg"


def _block(x, y, width, height, heading, lines):
    """Draw a bounded text block with separately styled heading and body."""
    # A diagram block has one geometry tuple and its related caption rows.
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    rows = [
        f'<g><rect class="card" x="{x}" y="{y}" width="{width}" height="{height}" rx="12"/>',
        f'<text class="heading" x="{x + 14}" y="{y + 29}">{escape(heading)}</text>',
    ]
    rows.extend(
        f'<text class="body" x="{x + 14}" y="{y + 56 + i * 21}">{escape(line)}</text>'
        for i, line in enumerate(lines)
    )
    return "".join(rows) + "</g>"


def render():
    """Describe ownership and inference; no experiment measurements are depicted."""
    rows = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 745" role="img" aria-labelledby="title description">
<title id="title">GEP — General Experience Policy</title>
<desc id="description">Detailed sensed inputs are compressed to a geography-aware state. Personal and species memories provide separate nearest matches per action. Expected returns choose an eligible action. Training updates bounded selective memories; evaluation remains read-only.</desc>
<style>
:root { color-scheme: light dark; --bg:#0b131c; --card:#12212f; --ink:#e8eef5; --muted:#afc1d2; --edge:#496075; --accent:#7de2bd; --flow:#8ac8ff; }
@media (prefers-color-scheme: light) { :root { --bg:#f2f6fa; --card:#fff; --ink:#172c3c; --muted:#41586c; --edge:#9ab0c3; --accent:#19714f; --flow:#1f639c; } }
text { font-family:system-ui,sans-serif; fill:var(--ink); } .heading { font-size:16px; font-weight:650; } .body { font-size:13px; fill:var(--muted); } .card { fill:var(--card); stroke:var(--edge); } .flow { fill:none; stroke:var(--flow); stroke-width:2; marker-end:url(#arrow); } .memory { fill:none; stroke:var(--accent); stroke-width:2; stroke-dasharray:6 4; }
</style>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" fill="var(--flow)"/></marker></defs>
<rect width="1100" height="745" rx="16" fill="var(--bg)"/>
<text x="24" y="37" font-size="25" font-weight="700">GEP · General Experience Policy</text>
<text class="body" x="24" y="66">Non-neural inference · fixed-width fuzzy scene · similarity-weighted returns · bounded, selective retention</text>
<text class="body" x="24" y="89">Movement passability remains exact; role pressure, species abundance and terrain costs are separate soft signals.</text>
"""
    ]
    for args in (
        (
            20,
            110,
            180,
            170,
            "Sensed inputs · n",
            [
                "Visible targets",
                "Body and readiness",
                "Local geography",
                "Optional scent",
            ],
        ),
        (
            230,
            110,
            195,
            170,
            "Fuzzy scene · m",
            [
                "Species / range density",
                "Role pressure + bearing",
                "Terrain + movement cues",
                "Body + scent summaries",
                "Dimensions set by config",
            ],
        ),
        (
            455,
            110,
            175,
            170,
            "Match each action",
            [
                "Nearest K cases",
                "Configurable metric",
                "Similarity + evidence",
                "No neural layers",
            ],
        ),
        (
            660,
            110,
            180,
            170,
            "Expected returns",
            [
                "Personal experience",
                "+ species experience",
                "Normalized weights",
                "Include bad outcomes",
            ],
        ),
        (
            870,
            110,
            210,
            170,
            "Eligible action",
            [
                "Choose best estimate",
                "Occasional exploration",
                "Physical masks still apply",
                "No forced fear or feeding",
            ],
        ),
        (
            20,
            365,
            180,
            240,
            "Selective retention",
            [
                "Merge near duplicates",
                "Keep rare hazards",
                "Keep useful successes",
                "Preserve novelty",
                "Discount stale evidence",
                "Evict low-value cases",
                "No fixed expiry window",
            ],
        ),
        (
            250,
            410,
            265,
            155,
            "Personal case memory",
            [
                "Compact state + action",
                "Return mean / variance",
                "Evidence and significance",
                "Independent per animal",
            ],
        ),
        (
            545,
            410,
            275,
            155,
            "Species case bank",
            [
                "Same-species experience",
                "Owner excluded at lookup",
                "One bounded shared bank",
                "No policy weights to share",
            ],
        ),
    ):
        rows.append(_block(*args))
    rows.append(
        """<rect class="memory" x="230" y="345" width="610" height="260" rx="15"/>
<text class="heading" x="249" y="376">Retained experience · explicit capacity limits</text>
<text class="body" x="249" y="397">Old significant cases can survive; recency changes influence, not a hard lifetime.</text>
<path class="flow" d="M200 195H225"/><path class="flow" d="M425 195H450"/><path class="flow" d="M630 195H655"/><path class="flow" d="M840 195H865"/>
<path class="flow" d="M530 345V285"/>
<text class="body" x="548" y="317">Read matching evidence</text>
<path class="flow" d="M975 280V650H530V610"/>
<text class="body" x="550" y="676">Training: completed observed-return windows update retained cases.</text>
<text class="body" x="550" y="699">Inference: reads memory without learning or changing the bank.</text>
<path class="flow" d="M225 480H205"/>
<text class="body" x="24" y="730">Viewer: compact state → matched-case evidence → action returns. Replay stores sampled summaries, not entire memory banks.</text>
</svg>"""
    )
    return "".join(rows) + "\n"


def main(argv=None):
    """Build or verify the maintained explanatory SVG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    expected = render()
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text() != expected:
            raise SystemExit("Regenerate GEP diagram: python -m work.build_gep_docs")
        print("Verified GEP compact-state and selective-memory diagram")
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected)
    print("Built GEP compact-state and selective-memory diagram")


if __name__ == "__main__":
    main()
