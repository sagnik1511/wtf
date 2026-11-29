"""Build the theme-aware lifecycle diagram from the maintained aging contract."""

from pathlib import Path


SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="360"
viewBox="0 0 1120 360" role="img" aria-labelledby="title desc">
<title id="title">Core per-species health decline</title>
<desc id="desc">Adult health stays unchanged by age until a private randomized onset, then damage increases each step until health reaches zero. There is no maximum-age cutoff. Reproduction produces a new full-health animal with age zero.</desc>
<style>
svg{--bg:#fff;--fg:#1e293b;--line:#64748b;--healthy:#25654d;--aging:#9a5700;background:var(--bg);color:var(--fg);font:17px system-ui,sans-serif}
text{fill:var(--fg)}.box{fill:var(--bg);stroke:var(--line);stroke-width:2;rx:12}.healthy{stroke:var(--healthy)}.aging{stroke:var(--aging)}.arrow{stroke:var(--line);stroke-width:2;fill:none;marker-end:url(#arrow)}.title{font-size:25px;font-weight:600}.small{font-size:15px}
@media(prefers-color-scheme:dark){svg{--bg:#171b22;--fg:#e4e8ee;--line:#9eabba;--healthy:#72c6a6;--aging:#e8b85d}}
</style>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--line)"/></marker></defs>
<text class="title" x="24" y="38">Senescence is progressive health loss, not a maximum-age cutoff</text>
<rect class="box healthy" x="24" y="76" width="235" height="115"/>
<text x="40" y="105">Before individual onset</text><text class="small" x="40" y="134">No age-related health loss</text><text class="small" x="40" y="160">Food/combat rules still apply</text>
<path class="arrow" d="M259 133H292"/>
<rect class="box" x="300" y="76" width="235" height="115"/>
<text x="316" y="105">Randomized onset S</text><text class="small" x="316" y="134">M ± configured percentage</text><text class="small" x="316" y="160">Private seed + animal ID draw</text>
<path class="arrow" d="M535 133H568"/>
<rect class="box aging" x="576" y="76" width="250" height="115"/>
<text x="592" y="105">Damage grows each step</text><text class="small" x="592" y="134">n = age − S + 1</text><text class="small" x="592" y="160">Loss = min(health, increment × n)</text>
<path class="arrow" d="M826 133H859"/>
<rect class="box aging" x="867" y="76" width="229" height="115"/>
<text x="883" y="105">Health reaches zero</text><text class="small" x="883" y="134">Death cause: aging</text><text class="small" x="883" y="160">Natural-death viewer marker</text>
<rect class="box healthy" x="300" y="239" width="526" height="86"/>
<text x="316" y="267">Eligible, mutually consenting parents → independent child</text>
<text class="small" x="316" y="294">Age 0 · existing full-health birth · own onset · no juvenile growth stage</text>
<path class="arrow" d="M300 281H141V199"/>
<text class="small" x="867" y="265">Earlier injuries can cause</text><text class="small" x="867" y="289">earlier death.</text>
</svg>"""


def main():
    """Write the small deterministic documentation asset."""
    target = Path(__file__).resolve().parents[1] / "docs/assets/physics/aging.svg"
    target.write_text(SVG + "\n", encoding="utf-8")
    print("Generated docs/assets/physics/aging.svg")


if __name__ == "__main__":
    main()
