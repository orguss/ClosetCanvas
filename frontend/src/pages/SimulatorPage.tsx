import { useEffect, useMemo, useRef, useState } from "react";
import { CurveChart, type CurveSeries } from "../components/CurveChart";

const PERSONAS = ["stable", "evolving", "narrow", "diverse", "noisy"] as const;
const POLICIES = ["random", "greedy", "linucb", "btucb"] as const;
// Categorical slots 1-4 (dataviz palette). Validated: light #257de0,#f47230,#00b894,#8e5bd6;
// dark #338ced,#e76624,#00a888,#a377e6. Contrast is below 3:1 in light mode, so the
// Simulator also shows tables (regret comparisons, watch-one-user) as the non-colour relief.
const POLICY_COLORS: Record<string, string> = {
  random: "#257de0",
  greedy: "#f47230",
  linucb: "#00b894",
  btucb: "#8e5bd6",
};
const METRICS = [
  { key: "cumulative_regret", label: "Cumulative regret (lower is better)", yLabel: "regret" },
  { key: "mean_utility", label: "Mean slate utility", yLabel: "mean utility" },
  { key: "kendall_tau", label: "Kendall tau of shown slate", yLabel: "tau" },
  { key: "recovery_cosine", label: "Recovery cosine to latent taste", yLabel: "cosine" },
] as const;
type Metric = (typeof METRICS)[number]["key"];

interface RunStatus {
  run_id: string;
  status: string;
  completed_units: number;
  total_units: number;
  error: string | null;
}

interface CurveBlock {
  mean: number[];
  ci_low: number[];
  ci_high: number[];
}

type Curves = Record<string, Record<string, Record<Metric, CurveBlock>>>;

interface Comparison {
  persona: string;
  comparison: string;
  mean_difference: number;
  ci_low: number;
  ci_high: number;
  p_raw: number;
  p_holm: number;
}

interface Results {
  curves: Curves;
  comparisons: Comparison[];
}

interface RoundEvent {
  policy: string;
  persona: string;
  user: string;
  round: number;
  mean_utility: number;
  regret: number;
  tau: number;
  recovery_cosine: number;
}

const fmt = (value: number) => value.toFixed(3);

export function SimulatorPage() {
  const [personas, setPersonas] = useState<string[]>(["stable"]);
  const [policies, setPolicies] = useState<string[]>(["random", "greedy", "linucb", "btucb"]);
  const [users, setUsers] = useState(5);
  const [rounds, setRounds] = useState(10);
  const [seed, setSeed] = useState(0);
  const [metric, setMetric] = useState<Metric>("cumulative_regret");
  const [watch, setWatch] = useState<{ policy: string; persona: string } | null>(null);
  const [run, setRun] = useState<RunStatus | null>(null);
  const [results, setResults] = useState<Results | null>(null);
  const [events, setEvents] = useState<RoundEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const source = useRef<EventSource | null>(null);

  useEffect(() => () => source.current?.close(), []);

  function toggle(list: string[], value: string, set: (next: string[]) => void) {
    set(list.includes(value) ? list.filter((item) => item !== value) : [...list, value]);
  }

  async function start() {
    setError(null);
    setResults(null);
    setEvents([]);
    setWatch(null);
    source.current?.close();
    let created: { run_id: string; total_units: number };
    try {
      const response = await fetch("/api/v1/sim/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ personas, policies, users, rounds, seed }),
      });
      if (!response.ok) {
        const body = (await response.json().catch(() => ({}))) as { detail?: string };
        setError(body.detail ?? `request failed (${response.status})`);
        return;
      }
      created = (await response.json()) as { run_id: string; total_units: number };
    } catch {
      setError("could not reach the server");
      return;
    }
    setRun({ run_id: created.run_id, status: "queued", completed_units: 0, total_units: created.total_units, error: null });

    const stream = new EventSource(`/api/v1/sim/runs/${created.run_id}/events`);
    source.current = stream;
    stream.addEventListener("progress", (event) => {
      const data = JSON.parse((event as MessageEvent).data) as { completed: number; total: number };
      setRun((current) => (current ? { ...current, status: "running", completed_units: data.completed } : current));
    });
    stream.addEventListener("round", (event) => {
      // The server streams rounds for each persona's first simulated user only.
      const data = JSON.parse((event as MessageEvent).data) as RoundEvent;
      setEvents((current) => [...current, data]);
    });
    stream.addEventListener("done", async () => {
      stream.close();
      setRun((current) => (current ? { ...current, status: "done" } : current));
      const response = await fetch(`/api/v1/sim/runs/${created.run_id}/results`);
      if (!response.ok) {
        setError(`could not load results (${response.status})`);
        return;
      }
      setResults((await response.json()) as Results);
    });
    stream.addEventListener("error", (event) => {
      stream.close();
      const raw = (event as MessageEvent).data as string | undefined;
      // A named "error" event carries the server's message: the run failed. A bare connection
      // error has no data; the run's state is then unknown, so it is not reported as failed.
      if (raw) {
        const message = (JSON.parse(raw) as { message: string }).message;
        setRun((current) => (current ? { ...current, status: "failed", error: message } : current));
        setError(message);
        return;
      }
      setRun((current) => (current ? { ...current, status: "disconnected" } : current));
      setError("connection to the simulator was lost; the run may still be going on the server");
    });
  }

  const activePolicies = policies.filter((name) => results?.curves[name]);
  const metricSpec = METRICS.find((spec) => spec.key === metric) ?? METRICS[0];

  const seriesFor = (persona: string): CurveSeries[] => {
    if (!results) return [];
    return activePolicies.map((name) => ({
      name,
      color: POLICY_COLORS[name],
      ...results.curves[name][persona][metric],
    }));
  };

  const watchPolicy = watch?.policy ?? activePolicies[0] ?? "";
  const watchPersona = watch?.persona ?? personas[0] ?? "";
  const watchEvents = useMemo(
    () => events.filter((event) => event.policy === watchPolicy && event.persona === watchPersona),
    [events, watchPolicy, watchPersona],
  );

  const canRun = personas.length > 0 && policies.length > 0 && (policies.length === 1 || policies.includes("random"));
  const running = run?.status === "running" || run?.status === "queued";

  return (
    <section className="page">
      <h1>Simulator</h1>
      <p className="lead">
        Synthetic users with known taste. Curves show what the learning loop does; they are not evidence about real
        shoppers. Human validation is a later pilot.
      </p>

      <form
        className="controls"
        onSubmit={(event) => {
          event.preventDefault();
          void start();
        }}
      >
        <fieldset>
          <legend>Personas</legend>
          {PERSONAS.map((name) => (
            <label key={name}>
              <input type="checkbox" checked={personas.includes(name)} onChange={() => toggle(personas, name, setPersonas)} />
              {name}
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Policies (Random is the baseline)</legend>
          {POLICIES.map((name) => (
            <label key={name}>
              <input type="checkbox" checked={policies.includes(name)} onChange={() => toggle(policies, name, setPolicies)} />
              {name}
            </label>
          ))}
        </fieldset>
        <label>
          Users per persona (at least 2)
          <input type="number" min={2} max={200} value={users} onChange={(event) => setUsers(Number(event.target.value))} />
        </label>
        <label>
          Rounds
          <input type="number" min={1} max={200} value={rounds} onChange={(event) => setRounds(Number(event.target.value))} />
        </label>
        <label>
          Seed
          <input type="number" min={0} value={seed} onChange={(event) => setSeed(Number(event.target.value))} />
        </label>
        <button type="submit" disabled={!canRun || running}>
          Run
        </button>
      </form>

      {!canRun ? <p role="alert" className="error">Choose at least one persona. With more than one policy, include Random.</p> : null}
      {error ? (
        <p role="alert" className="error">
          {error}
        </p>
      ) : null}

      {run ? (
        <p aria-live="polite">
          Run {run.run_id.slice(0, 8)}: {run.status} · {run.completed_units}/{run.total_units} units
          {run.error ? ` · ${run.error}` : ""}
        </p>
      ) : null}

      {results ? (
        <>
          <label>
            Metric
            <select value={metric} onChange={(event) => setMetric(event.target.value as Metric)}>
              {METRICS.map((spec) => (
                <option key={spec.key} value={spec.key}>
                  {spec.label}
                </option>
              ))}
            </select>
          </label>

          <h2>{metricSpec.label}, per persona</h2>
          <p className="note">Bands are 95% intervals across simulated users (normal approximation).</p>
          <div className="small-multiples">
            {personas.map((name) => (
              <figure key={name}>
                <figcaption>{name}</figcaption>
                <CurveChart
                  series={seriesFor(name)}
                  ariaLabel={`${metricSpec.label} for ${name} personas, by policy, with 95% CI bands`}
                  yLabel={metricSpec.yLabel}
                />
              </figure>
            ))}
            <figure>
              <figcaption>all selected personas</figcaption>
              <CurveChart
                series={seriesFor("all")}
                ariaLabel={`${metricSpec.label} across all personas, by policy, with 95% CI bands`}
                yLabel={metricSpec.yLabel}
              />
            </figure>
          </div>

          <h2>Paired comparisons (cumulative regret over all rounds)</h2>
          <p className="note">
            Paired by simulated user: the same user, seed and item bias under each policy. Holm correction runs across all
            rows below. The benchmark report uses the full protocol.
          </p>
          <table>
            <thead>
              <tr>
                <th scope="col">persona</th>
                <th scope="col">comparison</th>
                <th scope="col">difference [95% CI]</th>
                <th scope="col">p (Holm)</th>
              </tr>
            </thead>
            <tbody>
              {results.comparisons.map((row) => (
                <tr key={`${row.persona}-${row.comparison}`}>
                  <td>{row.persona}</td>
                  <td>{row.comparison}</td>
                  <td>
                    {fmt(row.mean_difference)} [{fmt(row.ci_low)}, {fmt(row.ci_high)}]
                  </td>
                  <td>{row.p_holm.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h2>Watch one user</h2>
          <p className="note">
            Live rounds for the first simulated user of a chosen persona and policy. A table, not an animation.
          </p>
          <div className="controls">
            <label>
              Policy
              <select value={watchPolicy} onChange={(event) => setWatch({ policy: event.target.value, persona: watchPersona })}>
                {activePolicies.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Persona
              <select value={watchPersona} onChange={(event) => setWatch({ policy: watchPolicy, persona: event.target.value })}>
                {personas.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {watchEvents.length > 0 ? (
            <table>
              <thead>
                <tr>
                  <th scope="col">round</th>
                  <th scope="col">mean utility</th>
                  <th scope="col">regret</th>
                  <th scope="col">tau</th>
                  <th scope="col">recovery cosine</th>
                </tr>
              </thead>
              <tbody>
                {watchEvents.map((row) => (
                  <tr key={row.round}>
                    <td>{row.round}</td>
                    <td>{fmt(row.mean_utility)}</td>
                    <td>{fmt(row.regret)}</td>
                    <td>{fmt(row.tau)}</td>
                    <td>{fmt(row.recovery_cosine)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="note">No rounds recorded for this persona and policy.</p>
          )}
        </>
      ) : null}
    </section>
  );
}
