import React, { useEffect, useMemo, useState } from "react";
import { useParams, useSearchParams } from "react-router-dom";
import { api, type Group, type Meta, type SchemeData } from "../api";
import { RankingChart, ValueAdviceChart } from "../components/charts";
import { ReplayPlayer, Story } from "../components/Replay";
import { AdviceBadge, Card, InfoTip, Kpi, StrengthBadge } from "../components/ui";
import { fy, logPct, pct, SHAPE_COLOR, SHAPE_NAME, SHAPES, signedPct } from "../format";

type Sort = "size" | "growth" | "followed" | "name";

export default function GroupingPage({ meta }: { meta: Meta }) {
  const { scheme = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const [data, setData] = useState<SchemeData | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const [sort, setSort] = useState<Sort>("size");
  const [year, setYear] = useState<number>(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1400);
  const [rankBy, setRankBy] = useState<"growth" | "followed">("growth");

  useEffect(() => {
    setData(null);
    setErr(null);
    api.scheme(scheme).then(setData).catch((e) => setErr(String(e)));
  }, [scheme]);

  const groups = data?.groups ?? [];
  const selectedKey = params.get("g") ?? groups[0]?.key ?? "";
  const group: Group | undefined = groups.find((g) => g.key === selectedKey) ?? groups[0];
  const years = data?.years ?? [];

  // start each group at the beginning of its history and play it once
  useEffect(() => {
    if (!group || !years.length) return;
    setYear(years[0]);
    setPlaying(true);
  }, [group?.key, years.length]); // eslint-disable-line react-hooks/exhaustive-deps

  const list = useMemo(() => {
    const f = groups.filter((g) => g.label.toLowerCase().includes(q.toLowerCase()));
    const v = (g: Group) => logPct(g.summary.growth_when_followed) ?? -1e9;
    return [...f].sort((a, b) =>
      sort === "size" ? b.summary.factories_per_year - a.summary.factories_per_year
        : sort === "growth" ? b.summary.va_growth_pct - a.summary.va_growth_pct
        : sort === "followed" ? v(b) - v(a)
        : a.label.localeCompare(b.label),
    );
  }, [groups, q, sort]);

  if (err) return <div className="notice error">Could not load this grouping: {err}</div>;
  if (!data || !group) return <div className="loading">Loading groups…</div>;

  const s = { ...data.summary, ...(meta.schemes.find((x) => x.scheme === scheme) ?? {}) };
  const gs = group.summary;
  const select = (k: string) => setParams({ g: k }, { replace: false });
  const marks = Object.fromEntries(group.series.map((r) => [r.year, r.advice])) as Record<number, string | undefined>;
  const latestRow = [...group.series].reverse().find((r) => r.move_share != null);

  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">Grouped by {s.title.toLowerCase()}</div>
          <h1>{group.label}</h1>
          <p className="lede">
            About {gs.factories_per_year.toLocaleString("en-IN")} sample factories a year, grouped by {s.what}.
            Press play to replay the advice year by year: each year is advised by a model trained only on the years before it.
          </p>
        </div>
        <AdviceBadge advice={gs.latest_advice} share={gs.latest_move_share} />
      </div>

      <div className="gp">
        <aside className="card side" aria-label="Groups">
          <div className="side-head">
            <input placeholder={`Search ${s.groups} groups…`} value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search groups" />
            <select value={sort} onChange={(e) => setSort(e.target.value as Sort)} aria-label="Sort groups">
              <option value="size">Sort: most factories</option>
              <option value="growth">Sort: value-added growth</option>
              <option value="followed">Sort: growth when advice followed</option>
              <option value="name">Sort: name</option>
            </select>
          </div>
          <div className="side-list">
            {list.map((g) => {
              const p = g.summary.va_growth_pct;
              return (
                <button key={g.key} className={`gitem ${g.key === group.key ? "active" : ""}`} onClick={() => select(g.key)}>
                  <span className="name" title={g.label}>{g.label}</span>
                  <span className={`growth num ${p >= 0 ? "pos" : "neg"}`}>{signedPct(p, 0)}</span>
                  <span className="meta">
                    {g.summary.factories_per_year.toLocaleString("en-IN")}/yr ·
                    <AdviceMini advice={g.summary.latest_advice} />
                  </span>
                </button>
              );
            })}
            {!list.length && <p className="muted small" style={{ padding: 10 }}>No group matches “{q}”.</p>}
          </div>
        </aside>

        <div className="grid" style={{ minWidth: 0 }}>
          <div className="grid two">
            <Kpi label="Real value added per person" tip="Gross value added (output minus inputs bought) per person engaged, median of the group, at 2016-17 prices (WPI-deflated)."
              value={signedPct(gs.va_growth_pct, 0)} tone={gs.va_growth_pct >= 0 ? "pos" : "neg"}
              sub={`₹${gs.va_first.toFixed(2)} → ₹${gs.va_last.toFixed(2)} lakh, ${fy(gs.first_year)} to ${fy(gs.last_year)}`} />
            <Kpi label="Diamond share" tip="Share of the group's factories whose workforce is a diamond: a thicker supervisory, technical and support middle."
              value={`${pct(gs.diamond_first)} → ${pct(gs.diamond_last)}`} sub={`${signedPct((gs.diamond_last - gs.diamond_first) * 100, 1).replace("%", " pts")} over the period`} />
          </div>

          <Card title="Replay" tip="Each year's advice uses only data from earlier years, exactly as the advisor would have worked at the time. A coloured dot on a year means the group was advised to move toward that shape.">
            <ReplayPlayer years={years} year={year || years[0]} setYear={setYear} playing={playing} setPlaying={setPlaying}
              speed={speed} setSpeed={setSpeed} marks={marks} />
            <Story group={group} year={year || years[0]} firstYear={years[0]} />
          </Card>

          <Card title="Value added and advice" explain="Line: median real value added per person (₹ lakh, left). Bars: share of factories advised to move (right)."
              tip={`A factory is advised to move only if the predicted gain is at least ${pct(meta.rule.min_gain)}, the lower end of its ${pct(meta.rule.gain_level)} gain range is above zero, and at least ${meta.rule.min_n} comparable factories already have that shape.`}>
              <ValueAdviceChart series={group.series} years={years} year={year || years[0]} />
              <div className="legend">
                <span><i className="swatch line" style={{ background: "var(--text)" }} />Value added per person</span>
                <span><i className="swatch" style={{ background: "var(--accent)", opacity: 0.35 }} />Advised to move</span>
              </div>
            </Card>

          <div className="grid two">
            <Card title="Where this group stands" right={
              <select className="speed" value={rankBy} onChange={(e) => setRankBy(e.target.value as "growth" | "followed")}
                style={{ padding: "5px 8px", borderRadius: 7, border: "1px solid var(--border)", background: "var(--surface-2)", color: "var(--text)", fontSize: 12.5 }}>
                <option value="growth">Real growth over the period</option>
                <option value="followed">Growth when advice followed</option>
              </select>}
              explain="Compared with the other groups in this view. Click a bar to open that group.">
              <RankingChart groups={groups} selected={group.key} onSelect={select} metric={rankBy} />
            </Card>
            <Card title="Latest advice in detail" explain={latestRow ? `${fy(latestRow.year)}: where the factories advised to move were pointed.` : undefined}>
              {latestRow?.target_mix ? (
                <TargetBreakdown row={latestRow} />
              ) : <p className="muted">No advice in the replay window.</p>}
            </Card>
          </div>

          <Card title={`All groups by ${s.title.toLowerCase()}: following the advice`}
            tip="Pooled over every group and year in this view: average next-year growth in real value added per person when a group moved toward the advised shape, against years it was advised to move but did not. Range: 90% bootstrap over group-years.">
            <div className="grid three">
              <Mini label="Growth when the group moved toward the advice" value={signedPct(logPct(s.growth_followed))} sub={`${s.followed} group-years`} />
              <Mini label="Growth when it did not" value={signedPct(logPct(s.growth_not_followed))} sub={`${s.not_followed} group-years`} />
              <Mini label="Difference" value={signedPct(logPct(s.difference))} tone="pos" badge={<StrengthBadge strength={s.strength} />}
                sub={`90% range ${signedPct(logPct(s.difference_lo))} to ${signedPct(logPct(s.difference_hi))}`} />
            </div>
          </Card>
        </div>
      </div>
    </>
  );
}

function AdviceMini({ advice }: { advice: string | null }) {
  if (!advice) return <span>no advice</span>;
  if (advice === "STAY") return <span>stay</span>;
  const t = advice.split(":")[1] as keyof typeof SHAPE_NAME;
  return <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}><i className="dot" style={{ background: SHAPE_COLOR[t] }} />move → {SHAPE_NAME[t].toLowerCase()}</span>;
}

function Mini({ label, value, sub, tone, badge }: { label: string; value: string; sub?: string; tone?: "pos"; badge?: React.ReactNode }) {
  return (
    <div style={{ background: "var(--surface-2)", borderRadius: 10, padding: "12px 14px" }}>
      <div className="muted small" style={{ fontWeight: 600, display: "flex", justifyContent: "space-between", gap: 8 }}>{label}{badge}</div>
      <div className={`num ${tone ?? ""}`} style={{ fontSize: 22, fontWeight: 750, marginTop: 2 }}>{value}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  );
}

function TargetBreakdown({ row }: { row: NonNullable<Group["series"][number]> }) {
  const tm = row.target_mix!;
  const move = row.move_share ?? 0;
  const parts = [
    { k: "Stay", v: 1 - move, c: "#9AA5B1" },
    ...SHAPES.map((sh) => ({ k: `Move → ${SHAPE_NAME[sh]}`, v: move * (tm[sh] ?? 0), c: SHAPE_COLOR[sh] })),
  ].filter((p) => p.v > 0.0005);
  return (
    <div>
      <div style={{ display: "flex", height: 28, borderRadius: 8, overflow: "hidden", margin: "6px 0 14px" }}>
        {parts.map((p) => <div key={p.k} title={`${p.k}: ${pct(p.v, 1)}`} style={{ width: `${p.v * 100}%`, background: p.c, transition: "width .4s" }} />)}
      </div>
      <table className="data">
        <tbody>
          {parts.map((p) => (
            <tr key={p.k}>
              <td><span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}><i className="dot" style={{ background: p.c }} />{p.k}</span></td>
              <td className="r num">{pct(p.v, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {row.mean_gain_movers != null && (
        <p className="muted small" style={{ marginTop: 10, display: "flex", gap: 6, alignItems: "center" }}>
          Average predicted gain for factories advised to move: <b className="num" style={{ color: "var(--text)" }}>{signedPct(logPct(row.mean_gain_movers))}</b>
          <InfoTip text="Predicted difference in value added per person between the advised shape and the current one, other characteristics held fixed. It is an association learned from similar factories, not a guaranteed gain." />
        </p>
      )}
    </div>
  );
}
