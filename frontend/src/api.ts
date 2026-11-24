export type Shape = "pyramid" | "column" | "diamond" | "contract_hollow";

export interface SchemeSummary {
  scheme: string;
  title: string;
  what: string;
  groups: number;
  group_years_advised_move: number;
  followed: number;
  not_followed: number;
  growth_followed: number | null;
  growth_not_followed: number | null;
  difference: number | null;
  difference_lo: number | null;
  difference_hi: number | null;
  share_groups_advised_move_latest: number | null;
  page: boolean;
  strength: "clear" | "suggestive" | "none";
}

export interface Meta {
  schemes: SchemeSummary[];
  advised_years: number[];
  data_years: number[];
  test_year_shown: boolean;
  locked_years: number[];
  rule: { min_gain: number; min_n: number; gain_level: number; measure: string };
  min_n_group: number;
  majority: number;
  shapes: Shape[];
  move_share_by_year: Record<string, number>;
  learner_by_year: Record<string, string>;
}

export interface YearRow {
  year: number;
  n: number;
  shape_mix?: Record<Shape, number>;
  va_lakh?: number | null;
  log_va?: number | null;
  va_vs_industry?: number | null;
  move_share?: number;
  target_mix?: Record<Shape, number>;
  mean_gain_movers?: number | null;
  advice?: string;
}

export interface Transition {
  from: number;
  to: number;
  advice: string;
  target: Shape | null;
  d_share_target: number | null;
  moved_toward: boolean;
  va_growth: number;
  n: number;
}

export interface GroupSummary {
  factories_per_year: number;
  first_year: number;
  last_year: number;
  va_first: number;
  va_last: number;
  va_growth_pct: number;
  diamond_first: number;
  diamond_last: number;
  latest_advice: string | null;
  latest_move_share: number | null;
  advised_years: number;
  followed_years: number;
  growth_when_followed: number | null;
  growth_when_not_followed: number | null;
}

export interface Group {
  key: string;
  label: string;
  series: YearRow[];
  transitions: Transition[];
  summary: GroupSummary;
}

export interface SchemeData {
  summary: SchemeSummary;
  years: number[];
  groups: Group[];
}

const cache = new Map<string, Promise<unknown>>();

function get<T>(url: string): Promise<T> {
  if (!cache.has(url)) {
    cache.set(
      url,
      fetch(url).then((r) => {
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
        return r.json();
      }),
    );
  }
  return cache.get(url) as Promise<T>;
}

export const api = {
  meta: () => get<Meta>("/api/replay/meta"),
  scheme: (name: string) => get<SchemeData>(`/api/replay/scheme/${encodeURIComponent(name)}`),
};
