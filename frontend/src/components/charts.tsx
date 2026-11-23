import {
  Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import type { Group, YearRow } from "../api";
import { fy, logPct, signedPct } from "../format";

const AXIS = { fontSize: 12, fill: "var(--muted)" };
const GRID = { stroke: "var(--grid)", strokeDasharray: "0" };

function Tip({ title, rows }: { title: string; rows: { k: string; v: string; c?: string }[] }) {
  return (
    <div className="ttip">
      <div className="t">{title}</div>
      {rows.map((r) => (
        <div className="r" key={r.k}>
          <span>{r.c && <span className="dot" style={{ background: r.c }} />}{r.k}</span>
          <b className="num">{r.v}</b>
        </div>
      ))}
    </div>
  );
}

/** values for years after `upTo` are hidden, so the chart "plays" forward with the replay */
function reveal<T extends { year: number }>(rows: T[], upTo: number, keys: string[]) {
  return rows.map((r) => {
    if (r.year <= upTo) return r;
    const o: Record<string, unknown> = { year: r.year };
    keys.forEach((k) => (o[k] = null));
    return o as T;
  });
}

const yearTicks = (years: number[]) => ({
  type: "number" as const,
  domain: [years[0], years[years.length - 1]] as [number, number],
  ticks: years,
  tickFormatter: (y: number) => fy(y),
  tick: AXIS,
  tickLine: false,
  axisLine: { stroke: "var(--border)" },
});

export function ValueAdviceChart({ series, years, year }: { series: YearRow[]; years: number[]; year: number }) {
  const rows = series.map((r) => ({
    year: r.year,
    va: r.va_lakh ?? null,
    move: r.move_share != null ? r.move_share * 100 : null,
    advice: r.advice ?? null,
  }));
  const data = reveal(rows, year, ["va", "move"]);
  const vals = rows.map((r) => r.va).filter((v): v is number => v != null);
  const lo = Math.max(0, Math.floor(Math.min(...vals) * 0.85 * 2) / 2);
  const hi = Math.ceil(Math.max(...vals) * 1.08 * 2) / 2;
  return (
    <div className="chart">
      <ResponsiveContainer>
        <ComposedChart data={data} margin={{ top: 8, right: 4, bottom: 0, left: -8 }}>
          <CartesianGrid {...GRID} vertical={false} />
          <XAxis dataKey="year" {...yearTicks(years)} padding={{ left: 18, right: 18 }} />
          <YAxis yAxisId="va" domain={[lo, hi]} tickFormatter={(v) => `₹${v}`} tick={AXIS} tickLine={false} axisLine={false} width={58} />
          <YAxis yAxisId="mv" orientation="right" domain={[0, 100]} ticks={[0, 50, 100]} tickFormatter={(v) => `${v}%`} tick={AXIS} tickLine={false} axisLine={false} width={44} />
          <Tooltip
            content={({ active, payload, label }) => {
              if (!active || !payload?.length) return null;
              const r = rows.find((x) => x.year === Number(label));
              if (!r || Number(label) > year) return null;
              return (
                <Tip title={fy(Number(label))} rows={[
                  { k: "Value added per person", v: r.va == null ? "–" : `₹${r.va.toFixed(2)} lakh`, c: "var(--text)" },
                  { k: "Advised to move", v: r.move == null ? "no model yet" : `${r.move.toFixed(0)}%`, c: "var(--accent)" },
                ]} />
              );
            }}
          />
          <Bar yAxisId="mv" dataKey="move" barSize={22} radius={[4, 4, 0, 0]} isAnimationActive animationDuration={450}>
            {data.map((d) => (
              <Cell key={d.year} fill="var(--accent)" fillOpacity={d.year === year ? 0.45 : 0.2} />
            ))}
          </Bar>
          <Line yAxisId="va" type="monotone" dataKey="va" stroke="var(--text)" strokeWidth={2.5}
            dot={{ r: 3.5, strokeWidth: 0, fill: "var(--text)" }} activeDot={{ r: 5 }} connectNulls={false}
            isAnimationActive animationDuration={500} />
          <ReferenceLine yAxisId="va" x={year} stroke="var(--text)" strokeDasharray="4 3" strokeOpacity={0.5} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function RankingChart({ groups, selected, onSelect, metric }: {
  groups: Group[]; selected: string; onSelect: (k: string) => void; metric: "growth" | "followed";
}) {
  const val = (g: Group) =>
    metric === "growth" ? g.summary.va_growth_pct : logPct(g.summary.growth_when_followed);
  const all = groups.map((g) => ({ key: g.key, label: g.label, v: val(g) })).filter((r) => r.v != null) as { key: string; label: string; v: number }[];
  all.sort((a, b) => b.v - a.v);
  // show the neighbours of the selected group (top of the list when it has no value)
  const at = Math.max(0, all.findIndex((r) => r.key === selected));
  const W = 13;
  const start = Math.min(Math.max(0, at - Math.floor(W / 2)), Math.max(0, all.length - W));
  const rows = all.slice(start, start + W).map((r, i) => ({ ...r, rank: start + i + 1 }));
  const h = Math.max(180, rows.length * 26 + 30);
  const inList = all.some((r) => r.key === selected);
  return (
    <div style={{ width: "100%" }}>
    <p className="muted small" style={{ marginBottom: 6 }}>
      {inList ? <>Rank <b className="num" style={{ color: "var(--text)" }}>{at + 1}</b> of {all.length}; showing the groups ranked around it.</>
        : <>This group has no value for this measure; showing the top of {all.length} groups.</>}
    </p>
    <div style={{ width: "100%", height: h }}>
      <ResponsiveContainer>
        <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 40, bottom: 0, left: 0 }}>
          <CartesianGrid {...GRID} horizontal={false} />
          <XAxis type="number" tickFormatter={(v) => `${v}%`} tick={AXIS} tickLine={false} axisLine={false} />
          <YAxis type="category" dataKey="label" width={196} interval={0} tickLine={false} axisLine={false}
            tick={({ x, y, payload }: { x: number; y: number; payload: { value: string } }) => {
              const t = payload.value.length > 30 ? payload.value.slice(0, 29) + "…" : payload.value;
              return <text x={x - 6} y={y} dy={4} textAnchor="end" fontSize={11} fill="var(--muted)"><title>{payload.value}</title>{t}</text>;
            }} />
          <ReferenceLine x={0} stroke="var(--faint)" />
          <Tooltip cursor={{ fill: "var(--surface-2)" }}
            content={({ active, payload }) => active && payload?.length ? (
              <Tip title={String(payload[0].payload.label)} rows={[{ k: metric === "growth" ? "Real growth over the period" : "Avg yearly growth when it followed advice", v: signedPct(Number(payload[0].value)) }]} />
            ) : null} />
          <Bar dataKey="v" radius={[0, 4, 4, 0]} barSize={16} isAnimationActive={false} onClick={(d) => onSelect((d as unknown as { key: string }).key)} style={{ cursor: "pointer" }}>
            {rows.map((r) => <Cell key={r.key} fill={r.key === selected ? "var(--accent)" : "var(--faint)"} fillOpacity={r.key === selected ? 1 : 0.45} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
    </div>
  );
}

export function NationalMoveChart({ byYear }: { byYear: Record<string, number> }) {
  const data = Object.entries(byYear).map(([y, v]) => ({ year: Number(y), v: v * 100 }));
  return (
    <div className="chart short">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: -8 }}>
          <CartesianGrid {...GRID} vertical={false} />
          <XAxis dataKey="year" tickFormatter={fy} tick={AXIS} tickLine={false} axisLine={{ stroke: "var(--border)" }} padding={{ left: 12, right: 12 }} />
          <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} tickFormatter={(v) => `${v}%`} tick={AXIS} tickLine={false} axisLine={false} />
          <Tooltip content={({ active, payload, label }) => active && payload?.length ? (
            <Tip title={fy(Number(label))} rows={[{ k: "Factories advised to move", v: `${Number(payload[0].value).toFixed(1)}%` }]} />
          ) : null} />
          <Line type="monotone" dataKey="v" stroke="var(--accent)" strokeWidth={2.5} dot={{ r: 4, fill: "var(--accent)", strokeWidth: 0 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
