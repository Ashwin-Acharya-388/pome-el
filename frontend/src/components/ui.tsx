import type { ReactNode } from "react";
import { adviceText, SHAPE_COLOR } from "../format";

export function StrengthBadge({ strength }: { strength: "clear" | "suggestive" | "none" }) {
  const t = strength === "clear"
    ? { c: "move", l: "Clear signal", tip: "The 90% range of the extra growth is above zero." }
    : strength === "suggestive"
    ? { c: "warn", l: "Suggestive signal", tip: "Following the advice went with faster growth, but the 90% range still includes zero." }
    : { c: "none", l: "No clear signal", tip: "No faster growth when the advice was followed." };
  return <span className={`badge ${t.c}`} title={t.tip}>{t.l}</span>;
}

export function InfoTip({ text }: { text: string }) {
  return (
    <span className="tip">
      <button type="button" aria-label={text}>i</button>
      <span className="bubble" role="tooltip">{text}</span>
    </span>
  );
}

export function AdviceBadge({ advice, share }: { advice: string | null | undefined; share?: number | null }) {
  const a = adviceText(advice);
  return (
    <span className={`badge ${a.tone}`}>
      {a.target && <span className="dot" style={{ background: SHAPE_COLOR[a.target] }} />}
      {a.label}
      {share != null && a.tone !== "none" && (
        <span style={{ fontWeight: 500, opacity: 0.8 }}>· {Math.round(share * 100)}% advised to move</span>
      )}
    </span>
  );
}

export function Kpi(props: { label: string; value: ReactNode; sub?: ReactNode; tone?: "pos" | "neg"; tip?: string }) {
  return (
    <div className="card kpi">
      <div className="label">
        {props.label}
        {props.tip && <InfoTip text={props.tip} />}
      </div>
      <div className={`value num ${props.tone ?? ""}`}>{props.value}</div>
      {props.sub && <div className="sub">{props.sub}</div>}
    </div>
  );
}

export function Card(props: { title: string; explain?: ReactNode; tip?: string; right?: ReactNode; children: ReactNode }) {
  return (
    <section className="card">
      <div className="card-head">
        <h2 style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {props.title}
          {props.tip && <InfoTip text={props.tip} />}
        </h2>
        {props.right}
      </div>
      {props.explain && <p className="explain">{props.explain}</p>}
      {props.children}
    </section>
  );
}
