import { useEffect, useRef } from "react";
import type { Group, Shape } from "../api";
import { adviceText, fy, logPct, pct, SHAPE_COLOR, SHAPE_NAME, signedPct } from "../format";

export function ReplayPlayer(props: {
  years: number[]; year: number; setYear: (y: number) => void; playing: boolean; setPlaying: (p: boolean) => void;
  speed: number; setSpeed: (s: number) => void; marks: Record<number, string | undefined>;
}) {
  const { years, year, setYear, playing, setPlaying, speed } = props;
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    if (!playing) return;
    timer.current = window.setTimeout(() => {
      const i = years.indexOf(year);
      if (i >= years.length - 1) setPlaying(false);
      else setYear(years[i + 1]);
    }, speed);
    return () => window.clearTimeout(timer.current);
  }, [playing, year, years, speed, setYear, setPlaying]);

  const toggle = () => {
    if (!playing && year === years[years.length - 1]) setYear(years[0]);
    setPlaying(!playing);
  };

  return (
    <div className="player">
      <button className="play" onClick={toggle} aria-label={playing ? "Pause replay" : "Play replay"}>
        {playing ? (
          <svg width="16" height="16" viewBox="0 0 16 16"><rect x="3" y="2" width="3.5" height="12" rx="1" fill="currentColor" /><rect x="9.5" y="2" width="3.5" height="12" rx="1" fill="currentColor" /></svg>
        ) : (
          <svg width="16" height="16" viewBox="0 0 16 16"><path d="M4 2.5v11l9.5-5.5z" fill="currentColor" /></svg>
        )}
      </button>
      <div className="years" role="group" aria-label="Year">
        {years.map((y) => {
          const m = props.marks[y];
          const a = adviceText(m);
          return (
            <button key={y} className={`yearbtn ${y === year ? "on" : y < year ? "past" : ""}`}
              onClick={() => { setPlaying(false); setYear(y); }} title={m ? a.label : "No model yet (first year)"}>
              {fy(y)}
              {a.tone === "move" && a.target && <i className="mark" style={{ background: SHAPE_COLOR[a.target] }} />}
            </button>
          );
        })}
      </div>
      <label className="speed">
        Speed
        <select value={speed} onChange={(e) => props.setSpeed(Number(e.target.value))}>
          <option value={2200}>Slow</option>
          <option value={1400}>Normal</option>
          <option value={700}>Fast</option>
        </select>
      </label>
    </div>
  );
}

/** One-paragraph account of the selected year: what was advised, and what happened by the next year. */
export function Story({ group, year, firstYear }: { group: Group; year: number; firstYear: number }) {
  const row = group.series.find((r) => r.year === year);
  const tr = group.transitions.find((t) => t.from === year);
  if (!row || !row.shape_mix) {
    return <div className="story"><span className="yr">{fy(year)}</span><p>Too few factories of this group in the sample this year to report.</p></div>;
  }
  const mix = row.shape_mix;
  const top = (Object.keys(mix) as Shape[]).sort((a, b) => mix[b] - mix[a])[0];
  let now: string;
  if (row.move_share == null) {
    now = `Starting point. ${pct(mix[top])} of these factories are ${SHAPE_NAME[top].toLowerCase()}s and value added per person is ₹${row.va_lakh?.toFixed(2)} lakh. No advice yet: the first model needs at least one year of history.`;
  } else {
    const a = adviceText(row.advice);
    const tgt = a.target;
    const trained = year - 1 === firstYear ? fy(firstYear) : `${fy(firstYear)} to ${fy(year - 1)}`;
    now = `A model trained only on ${trained} advised ${pct(row.move_share)} of these factories to move` +
      (tgt ? `, mostly toward ${SHAPE_NAME[tgt]} (gain about ${signedPct(logPct(row.mean_gain_movers))} in value added per person for those advised).` : `. The majority are advised to stay.`) +
      ` Group advice: ${a.label.toLowerCase()}.`;
  }
  let then = "";
  if (tr) {
    const g = signedPct(logPct(tr.va_growth));
    if (tr.target) {
      const d = tr.d_share_target != null ? `${tr.d_share_target > 0 ? "rose" : "fell"} by ${Math.abs(tr.d_share_target * 100).toFixed(1)} points` : "changed";
      then = `By ${fy(tr.to)} the ${SHAPE_NAME[tr.target].toLowerCase()} share ${d} and real value added per person changed ${g}.`;
    } else {
      then = `By ${fy(tr.to)} real value added per person changed ${g}.`;
    }
  } else if (row.move_share != null) {
    then = "Latest year in the replay: the outcome is not yet observed.";
  }
  return (
    <div className="story" aria-live="polite">
      <span className="yr">{fy(year)}</span>
      <p>{now}</p>
      {then && <p className="then">{then}</p>}
    </div>
  );
}
