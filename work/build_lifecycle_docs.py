"""Generate a theme-aware age-envelope and mutual-consent flow diagram."""

from pathlib import Path
from work.build_aging_docs import SVG as AGING_SVG

STYLE = AGING_SVG.split("<style>", 1)[1].split("</style>", 1)[0]
BODY = """
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="var(--line)"/></marker></defs>
<text class="title" x="25" y="35">Youth drive, chosen intent and mutual reproduction</text>
<text class="small" x="25" y="65">Common per-species mechanism · explicit policy choice · physical eligibility and mutual consent</text>
<path d="M70 220H1060M70 220V90" class="ray"/>
<path d="M75 220H210L310 110H650L1030 220" fill="none" stroke="var(--healthy)" stroke-width="4"/>
<text x="75" y="105" class="small">Age envelope</text>
<text x="105" y="250" class="small">Immature</text>
<text x="210" y="280" class="small">Central maturity</text>
<text x="250" y="195" class="small">Rise</text>
<text x="455" y="140" class="small">Young adult peak</text>
<text x="780" y="180" class="small">Gradual decline</text>
<text x="680" y="280" class="small">Drive = envelope × current health fraction</text>
<rect x="25" y="325" width="245" height="95" class="box healthy"/>
<text x="40" y="356">Policy chooses reproduce</text><text x="40" y="385" class="small">Explicit choice; no action bias</text>
<path d="M270 371H295" class="arrow"/>
<rect x="302" y="325" width="245" height="95" class="box"/>
<text x="317" y="356">Check personal eligibility</text><text x="317" y="385" class="small">Age · cooldown · health · energy</text>
<path d="M547 371H572" class="arrow"/>
<rect x="579" y="325" width="245" height="95" class="box healthy"/>
<text x="594" y="356">Grant one intent deadline</text><text x="594" y="385" class="small">Age-scaled base → youth duration</text>
<path d="M824 371H849" class="arrow"/>
<rect x="856" y="325" width="239" height="95" class="box"/>
<text x="871" y="356">Preserve safe intent</text><text x="871" y="385" class="small">Rest · turn · successful dry walk</text>
<path d="M975 420V456H820" class="arrow"/>
<rect x="306" y="465" width="515" height="95" class="box healthy"/>
<text x="323" y="495">Nearby, eligible, same-species pair both consent → birth</text>
<text x="323" y="525" class="small">Each parent: base reward × [1 + (multiplier − 1) × own drive]</text>
<text x="28" y="490" class="small">Unsafe / blocked movement</text><text x="28" y="515" class="small">and other actions clear intent.</text>
<text x="860" y="495" class="small">Safe actions do not renew</text><text x="860" y="520" class="small">or create consent.</text>
"""


def main():
    """Write a deterministic SVG using the maintained lifecycle palette."""
    root = Path(__file__).resolve().parents[1]
    style = STYLE.replace("font:17px", "font:16px")
    # The physics palette's ray/arrow classes are defined explicitly for this flow.
    style += (
        ".box{fill:var(--bg);stroke:var(--line);stroke-width:2;rx:12}"
        ".arrow{fill:none;stroke:var(--line);stroke-width:2;marker-end:url(#arrow)}"
        ".ray{fill:none;stroke:var(--line);stroke-width:1.5}.small{font-size:14px}"
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="590" '
        'viewBox="0 0 1120 590" role="img" aria-label="Youth drive and mutual consent">'
        "<title>Youth drive and mutual consent</title><style>"
        + style
        + "</style>"
        + BODY
        + "</svg>\n"
    )
    (root / "docs/assets/physics/youth-drive.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
