import { Link } from "react-router-dom";
import type { Meta } from "../api";
import { NationalMoveChart } from "../components/charts";
import { Card, Kpi, StrengthBadge } from "../components/ui";
import { fy, logPct, pct, signedPct } from "../format";

export default function Overview({ meta }: { meta: Meta }) {
  const pages = meta.schemes.filter((s) => s.page).sort((a, b) => (b.difference ?? 0) - (a.difference ?? 0));
  const yrs = meta.advised_years;
  const pooled = pages.find((s) => s.strength === "clear") ?? pages[0] ?? null;
  const moves = Object.values(meta.move_share_by_year);
  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">Annual Survey of Industries · real factory data</div>
          <h1>How factory workforce structures evolve, and what the advice said</h1>
          <p className="lede">
            Every year from {fy(yrs[0])} to {fy(yrs[yrs.length - 1])}, an advisor trained only on earlier years told each factory to
            stay in its workforce shape or move toward another one. Factories cannot be tracked individually, so this site follows
            groups of similar factories and shows what happened next.
          </p>
        </div>
      </div>

      <div className="grid three">
        <Kpi label="Years replayed" value={`${yrs.length}`} sub={`${fy(yrs[0])} to ${fy(yrs[yrs.length - 1])}, each with a fresh model`} />
        <Kpi label="Factories advised to move" value={`${pct(Math.min(...moves))}–${pct(Math.max(...moves))}`} sub="share per year, mostly toward diamond" />
        <Kpi label="Strongest view" value={pooled ? signedPct(logPct(pooled.difference)) : "–"} tone="pos"
          sub={pooled ? `extra yearly growth when advice was followed, by ${pooled.title.toLowerCase()} (90% range ${signedPct(logPct(pooled.difference_lo))} to ${signedPct(logPct(pooled.difference_hi))})` : undefined}
          tip="Average next-year growth in real value added per person when a group moved toward the advised shape, minus the growth when it was advised to move but did not." />
      </div>

      <div className="section">
        <Card title="Share of factories advised to move" explain="Across all factories, by year. Each year uses a model trained only on earlier years.">
          <NationalMoveChart byYear={meta.move_share_by_year} />
          <p className="muted small" style={{ marginTop: 10 }}>
            Model type chosen each year on the most recent training year:{" "}
            {Object.entries(meta.learner_by_year).map(([y, l], i) => (
              <span key={y}>{i ? ", " : ""}{fy(Number(y))} {l === "s_learner" ? "single model" : "one model per shape"}</span>
            ))}. The one-model-per-shape version advises fewer moves, which explains the dip in 2022-23.
            {meta.test_year_shown && " 2023-24 was the project's one-time test year and 2024-25 was added after it; both are shown for reporting only and were not used to choose anything."}
          </p>
        </Card>
      </div>

      <section className="section">
        <h2>Explore by grouping</h2>
        <div className="scheme-cards" style={{ marginTop: 12 }}>
          {pages.map((s) => (
            <Link key={s.scheme} to={`/by/${s.scheme}`} className="card scheme-card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span className="eyebrow" style={{ margin: 0 }}>{s.groups} groups</span>
                <StrengthBadge strength={s.strength} />
              </div>
              <h2>{s.title}</h2>
              <div className="what">Grouped by {s.what}.</div>
              <div><span className="big num pos">{signedPct(logPct(s.difference))}</span> <span className="muted small">extra yearly growth when advice was followed</span></div>
              <div className="muted small">{s.followed} group-years followed, {s.not_followed} did not</div>
              <span className="go">Open replay →</span>
            </Link>
          ))}
        </div>
      </section>
    </>
  );
}
