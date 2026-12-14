import { useCallback, useEffect, useState } from "react";
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { SeriesChart } from "../components/SeriesChart";
import { SortableSlate } from "../components/SortableSlate";
import { ApiError, api, type CatalogItem, type CatalogPoint, type Progress, type Slate, type TopPicks, type UserSummary } from "../lib/api";
import { moveItem } from "../lib/reorder";

const USER_KEY = "cc.user_id";
const COLOR_TAU = "#257de0";
const COLOR_ACC = "#f47230";
const COLOR_AVG = "#00b894";
const TOP_PICK_COUNT = 5;
const MOVING_WINDOW = 3;

function movingAverage(values: number[], window: number): number[] {
  return values.map((_, index) => {
    const slice = values.slice(Math.max(0, index - window + 1), index + 1);
    return slice.reduce((sum, value) => sum + value, 0) / slice.length;
  });
}

export function PlayPage() {
  const [userId, setUserId] = useState<string | null>(() => localStorage.getItem(USER_KEY));
  const [slate, setSlate] = useState<Slate | null>(null);
  const [order, setOrder] = useState<string[]>([]);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [catalog, setCatalog] = useState<CatalogPoint[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [picks, setPicks] = useState<TopPicks | null>(null);
  const [summary, setSummary] = useState<UserSummary | null>(null);

  // Secondary panels: a failure hides them but never blocks the slate.
  const loadPicks = useCallback(async (id: string) => {
    try {
      setPicks(await api.topPicks(id));
    } catch {
      setPicks(null);
    }
  }, []);

  const loadSummary = useCallback(async (id: string) => {
    if (!import.meta.env.DEV) return;
    try {
      setSummary(await api.user(id));
    } catch {
      setSummary(null);
    }
  }, []);

  const loadSlate = useCallback(async (id: string) => {
    const next = await api.createSlate(id);
    setSlate(next);
    setOrder(next.items.map((item) => item.product_id));
  }, []);

  const loadProgress = useCallback(async (id: string) => {
    setProgress(await api.progress(id));
  }, []);

  const start = useCallback(
    async (id: string) => {
      setBusy(true);
      setError(null);
      try {
        await loadSlate(id);
        await loadProgress(id);
        await loadPicks(id);
        await loadSummary(id);
      } catch (cause) {
        if (cause instanceof ApiError && cause.status === 404) {
          // Stored user no longer exists on the server (e.g. storage was reset): start over.
          localStorage.removeItem(USER_KEY);
          setUserId(null);
          return;
        }
        setError(cause instanceof Error ? cause.message : "could not load a slate");
      } finally {
        setBusy(false);
      }
    },
    [loadSlate, loadProgress, loadPicks, loadSummary],
  );

  useEffect(() => {
    api.catalogMap().then((response) => setCatalog(response.items)).catch(() => setCatalog([]));
  }, []);

  useEffect(() => {
    if (userId) {
      void start(userId);
    } else {
      setBusy(true);
      api
        .createUser()
        .then(({ user_id }) => {
          localStorage.setItem(USER_KEY, user_id);
          setUserId(user_id);
        })
        .catch((cause: unknown) => setError(cause instanceof Error ? cause.message : "error"))
        .finally(() => setBusy(false));
    }
    // Start only when the stored user changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [userId]);

  async function confirm() {
    if (!slate || !userId) return;
    setBusy(true);
    setError(null);
    try {
      const response = await api.submitRanking(slate.recommendation_id, {
        user_id: userId,
        ranked_product_ids: order,
        next_slate: true,
      });
      if (response.next_slate) {
        setSlate(response.next_slate);
        setOrder(response.next_slate.items.map((item) => item.product_id));
      }
      await loadProgress(userId);
      await loadPicks(userId);
      await loadSummary(userId);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 409) {
        setError("This slate was already submitted. Loading the next one.");
        await loadSlate(userId);
      } else {
        setError(cause instanceof Error ? cause.message : "submit failed");
      }
    } finally {
      setBusy(false);
    }
  }

  function reset() {
    localStorage.removeItem(USER_KEY);
    setSlate(null);
    setProgress(null);
    setUserId(null);
  }

  const shownIds = new Set(order);
  const topIds = new Set(picks?.current.map((item) => item.product_id) ?? []);
  const rounds = progress?.rounds ?? [];
  const tauAverage = movingAverage(rounds.map((entry) => entry.kendall_tau), MOVING_WINDOW);
  const chartData = rounds.map((entry, index) => ({
    round: entry.round,
    "Kendall tau": entry.kendall_tau,
    "Pairwise accuracy": entry.pairwise_accuracy,
    "Tau, 3-round average": tauAverage[index],
  }));

  return (
    <section className="page">
      <header className="page-header">
        <h1>Play</h1>
        <p className="round-counter" aria-live="polite">
          {slate ? `Round ${slate.round}` : busy ? "Loading…" : "—"}
        </p>
        <button type="button" onClick={reset} className="secondary">
          New user
        </button>
      </header>

      <p className="lead">
        Order the five items from most to least preferred, then confirm. Early rounds are noisy: five items
        per round give little evidence. Rising lines below mean the model is learning your taste.
      </p>

      {error ? (
        <p role="alert" className="error">
          {error}
        </p>
      ) : null}

      {slate ? (
        <>
          <SortableSlate
            items={order.map((id) => slate.items.find((item) => item.product_id === id)!)}
            disabled={busy}
            onMove={(from, to) => setOrder((current) => moveItem(current, from, to))}
          />
          <div className="actions">
            <button type="button" onClick={confirm} disabled={busy}>
              Confirm ranking
            </button>
          </div>
        </>
      ) : null}

      <h2>Learning curve</h2>
      {rounds.length === 0 ? (
        <p>Confirm a ranking to see the first point. The dashed line is a random ranker.</p>
      ) : (
        <SeriesChart
          data={chartData}
          xKey="round"
          series={[
            { key: "Kendall tau", label: "Kendall tau", color: COLOR_TAU },
            { key: "Pairwise accuracy", label: "Pairwise accuracy", color: COLOR_ACC },
            { key: "Tau, 3-round average", label: "Tau, 3-round average", color: COLOR_AVG },
          ]}
          yDomain={[-1, 1]}
          referenceY={{ value: 0, label: "random (tau 0)" }}
          ariaLabel="Learning curve: Kendall tau and pairwise accuracy per round, with random baseline"
        />
      )}
      <p className="note">
        Prequential: each round is scored before the model learns from that round's ranking, so it is held out.
        Random baseline: tau 0, pairwise accuracy 50%.
      </p>

      {picks ? (
        <section aria-labelledby="top-picks-heading" className="top-picks">
          <h2 id="top-picks-heading">Your top picks now</h2>
          <TopPicksRow items={picks.current} />
          {picks.earlier ? (
            <>
              <p className="note">Your top picks after one ranking, for comparison:</p>
              <TopPicksRow items={picks.earlier} />
            </>
          ) : (
            <p className="note">Rank one slate to see how your picks change.</p>
          )}
        </section>
      ) : null}

      <h2>Taste map</h2>
      <p className="note">Catalog projected to 2-D (PCA). Blue points are the items in your current slate.</p>
      <div className="chart-box">
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid stroke="var(--grid)" strokeDasharray="2 4" />
            <XAxis type="number" dataKey="x" hide />
            <YAxis type="number" dataKey="y" hide />
            <ZAxis range={[24, 24]} />
            <Tooltip cursor={false} />
            <Scatter
              name="catalog"
              data={catalog.filter((point) => !shownIds.has(point.product_id))}
              fill="var(--text-secondary)"
              fillOpacity={0.35}
            />
            <Scatter name="current slate" data={catalog.filter((point) => shownIds.has(point.product_id))} fill={COLOR_TAU} />
            <Scatter name="top picks now" data={catalog.filter((point) => topIds.has(point.product_id))} fill={COLOR_AVG} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      {import.meta.env.DEV && summary ? (
        <details className="dev-panel">
          <summary>Diagnostics (dev only)</summary>
          <dl>
            <dt>user</dt>
            <dd>{summary.user_id}</dd>
            <dt>rounds</dt>
            <dd>{summary.round_count}</dd>
            <dt>preference norm</dt>
            <dd>{summary.diagnostics.preference_norm.toFixed(4)}</dd>
            <dt>updated</dt>
            <dd>{summary.diagnostics.updated_at ?? "never"}</dd>
          </dl>
        </details>
      ) : null}
    </section>
  );
}

function TopPicksRow({ items }: { items: CatalogItem[] }) {
  return (
    <ol className="top-picks-row">
      {items.map((item) => (
        <li key={item.product_id}>
          {item.image_url ? <img src={item.image_url} alt={item.title ?? "product image"} /> : null}
          <span>{item.title ?? item.product_id}</span>
        </li>
      ))}
    </ol>
  );
}
