import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { api, type Meta } from "./api";
import { fy } from "./format";
import Overview from "./pages/Overview";
import GroupingPage from "./pages/GroupingPage";

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.meta().then(setMeta).catch((e) => setError(String(e)));
  }, []);

  const pages = meta?.schemes.filter((s) => s.page) ?? [];

  return (
    <div className="shell">
      <header className="topbar">
        <NavLink to="/" className="brand" end>
          <svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">
            <rect width="32" height="32" rx="8" className="brand-bg" />
            <path d="M16 6 26 16 16 26 6 16Z" fill="none" stroke="#fff" strokeWidth="2.2" />
            <path d="M16 11.5 20.5 16 16 20.5 11.5 16Z" fill="#7ee2b8" />
          </svg>
          <span>
            <strong>Factory Structure Replay</strong>
            <small>{meta ? `ASI ${fy(meta.data_years[0])} to ${fy(meta.data_years[meta.data_years.length - 1])} · real data` : "ASI · real data"}</small>
          </span>
        </NavLink>
        <nav className="nav" aria-label="Groupings">
          <NavLink to="/" end>Overview</NavLink>
          {pages.map((s) => (
            <NavLink key={s.scheme} to={`/by/${s.scheme}`}>{s.title}</NavLink>
          ))}
        </nav>
      </header>

      <main className="content">
        {error && <div className="notice error">Could not load data from the server: {error}</div>}
        {!meta && !error && <div className="loading">Loading replay…</div>}
        {meta && (
          <Routes>
            <Route path="/" element={<Overview meta={meta} />} />
            <Route path="/by/:scheme" element={<GroupingPage meta={meta} />} />
            <Route path="*" element={<Overview meta={meta} />} />
          </Routes>
        )}
      </main>

      <footer className="footer">
        Annual Survey of Industries unit-level data, MoSPI. Each year's advice comes from a model trained only on
        earlier years. Groups of similar factories are followed because factory identifiers are masked. Results are
        associations, not causal effects.
      </footer>
    </div>
  );
}
