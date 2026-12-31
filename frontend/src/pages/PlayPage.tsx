import { useCallback, useEffect, useRef, useState } from "react";
import { DepartmentQuestion } from "../components/DepartmentQuestion";
import { OnboardingGrid } from "../components/OnboardingGrid";
import { SortableSlate } from "../components/SortableSlate";
import { SurveyForm } from "../components/SurveyForm";
import { ApiError, api, type Department, type Slate, type SlateItem } from "../lib/api";
import { moveItem } from "../lib/reorder";

const SESSION_KEY = "cc.session_id";
const DEFAULT_ROUND_CAP = 30;

type Phase = "loading" | "department" | "onboarding" | "playing" | "survey" | "ended";

/** Rank five items, then confirm. The session ends on Stop or when the server stops. */
export function PlayPage() {
  const [phase, setPhase] = useState<Phase>("loading");
  const [sessionId, setSessionId] = useState<string | null>(() => sessionStorage.getItem(SESSION_KEY));
  const [slate, setSlate] = useState<Slate | null>(null);
  const [order, setOrder] = useState<string[]>([]);
  const [roundCap, setRoundCap] = useState(DEFAULT_ROUND_CAP);
  const [settled, setSettled] = useState(false);
  const [bannerOpen, setBannerOpen] = useState(false);
  const [picks, setPicks] = useState<SlateItem[]>([]);
  const [onboardingItems, setOnboardingItems] = useState<SlateItem[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [deleted, setDeleted] = useState(false);
  const started = useRef(false);

  const acceptSlate = useCallback((next: Slate) => {
    setSlate(next);
    setOrder(next.items.map((item) => item.product_id));
  }, []);

  /** Create a session for the chosen section, then show the nine-product onboarding. */
  const startNewSession = useCallback(async (department: Department | null) => {
    setBusy(true);
    setError(null);
    setSettled(false);
    setBannerOpen(false);
    try {
      const created = await api.createSession({ department, onboard: true });
      sessionStorage.setItem(SESSION_KEY, created.session_id);
      setSessionId(created.session_id);
      setOnboardingItems((await api.onboardingTemplate(created.session_id)).items);
      setNotice(null);
      setPhase("onboarding");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "could not start a session");
    } finally {
      setBusy(false);
    }
  }, []);

  /** The session was deleted: ask again and say so. */
  const lost = useCallback(async () => {
    sessionStorage.removeItem(SESSION_KEY);
    setSessionId(null);
    setSlate(null);
    setError(null);
    setNotice("Your previous session no longer exists. Starting a new one.");
    setPhase("department");
  }, []);

  // Resume the stored session on load; start one if none exists or it was deleted.
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    api
      .config()
      .then((config) => setRoundCap(config.round_cap))
      .catch(() => setRoundCap(DEFAULT_ROUND_CAP));

    const stored = sessionStorage.getItem(SESSION_KEY);
    if (!stored) {
      setPhase("department");
      return;
    }
    setBusy(true);
    api
      .session(stored)
      .then(async (status) => {
        if (status.ended) {
          sessionStorage.removeItem(SESSION_KEY);
          setPhase("department");
          return;
        }
        if (status.state === "stopped") {
          setPicks((await api.picks(stored)).items);
          setPhase("survey");
          return;
        }
        if (status.onboarding_required) {
          setSessionId(stored);
          setOnboardingItems((await api.onboardingTemplate(stored)).items);
          setPhase("onboarding");
          return;
        }
        setSettled(status.state === "settled");
        acceptSlate(status.pending_slate ?? (await api.createSlate(stored)));
        setPhase("playing");
      })
      .catch(async (cause: unknown) => {
        if (cause instanceof ApiError && cause.status === 404) {
          await lost();
          return;
        }
        if (cause instanceof ApiError && cause.code === "no_products_left") {
          setPicks((await api.picks(stored)).items);
          setPhase("survey");
          return;
        }
        setError(cause instanceof Error ? cause.message : "could not resume the session");
      })
      .finally(() => setBusy(false));
  }, [acceptSlate, lost]);

  async function submitOnboarding(productIds: string[]) {
    if (!sessionId) return;
    setBusy(true);
    setError(null);
    try {
      await api.submitOnboarding(sessionId, productIds);
      acceptSlate(await api.createSlate(sessionId));
      setPhase("playing");
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 404) {
        await lost();
      } else {
        setError(cause instanceof Error ? cause.message : "could not save your picks");
      }
    } finally {
      setBusy(false);
    }
  }

  async function showPicksAndSurvey(id: string) {
    setPicks((await api.picks(id)).items);
    setPhase("survey");
  }

  async function submitOrder(current: Slate, id: string) {
    try {
      const result = await api.submitRanking(id, current.recommendation_id, order);
      if (result.state === "stopped") {
        await showPicksAndSurvey(id);
        return;
      }
      setSettled(result.state === "settled");
      if (result.state === "settled") {
        setPicks((await api.picks(id)).items);
        setBannerOpen(true);
      }
      acceptSlate(await api.createSlate(id));
    } catch (cause) {
      const code = cause instanceof ApiError ? cause.code : undefined;
      if (code === "slate_replaced" || code === "already_ranked") {
        acceptSlate(await api.createSlate(id));
        setNotice("That slate had changed. This is the current one.");
      } else if (code === "session_stopped" || code === "no_products_left") {
        if (code === "no_products_left") setNotice("You have ranked everything in this section.");
        await showPicksAndSurvey(id);
      } else {
        throw cause;
      }
    }
  }

  async function confirm() {
    if (!slate || !sessionId) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await submitOrder(slate, sessionId);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 404) {
        await lost();
      } else {
        setError(cause instanceof Error ? cause.message : "submit failed");
      }
    } finally {
      setBusy(false);
    }
  }

  async function stop() {
    if (!sessionId) return;
    setBusy(true);
    setError(null);
    try {
      await showPicksAndSurvey(sessionId);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 404) {
        await lost();
      } else {
        setError(cause instanceof Error ? cause.message : "could not load picks");
      }
    } finally {
      setBusy(false);
    }
  }

  async function finish(score: number | null) {
    if (!sessionId) return;
    setBusy(true);
    setError(null);
    try {
      await api.stop(sessionId, score);
      sessionStorage.removeItem(SESSION_KEY);
      setSlate(null);
      setDeleted(false);
      setNotice(null);
      setPhase("ended");
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 404) {
        await lost();
      } else {
        setError(cause instanceof Error ? cause.message : "could not end the session");
      }
    } finally {
      setBusy(false);
    }
  }

  async function deleteRankings() {
    if (!sessionId) return;
    setBusy(true);
    setError(null);
    try {
      await api.deleteSession(sessionId);
      setDeleted(true);
    } catch (cause) {
      // An earlier attempt got through and only its answer was lost.
      if (cause instanceof ApiError && cause.status === 404) {
        setDeleted(true);
      } else {
        setError(cause instanceof Error ? cause.message : "could not delete your rankings");
      }
    } finally {
      setBusy(false);
    }
  }

  if (phase === "loading") {
    return (
      <section className="page">
        <h1>Play</h1>
        {error ? (
          <p role="alert" className="error">
            {error}
          </p>
        ) : (
          <p role="status">Loading…</p>
        )}
      </section>
    );
  }

  if (phase === "ended") {
    return (
      <section className="page">
        <h1>Session ended</h1>
        <p role="status">{deleted ? "Your rankings were deleted." : "Your rankings are saved."}</p>
        {error ? (
          <p role="alert" className="error">
            {error}
          </p>
        ) : null}
        <div className="actions">
          <button
            type="button"
            onClick={() => {
              setError(null);
              setPhase("department");
            }}
            disabled={busy}
          >
            Start a new session
          </button>
          {deleted ? null : (
            <button type="button" className="secondary" onClick={() => void deleteRankings()} disabled={busy}>
              Delete my rankings
            </button>
          )}
        </div>
      </section>
    );
  }

  if (phase === "department") {
    return (
      <section className="page">
        <h1>Play</h1>
        {notice ? <p className="notice">{notice}</p> : null}
        <DepartmentQuestion busy={busy} onChoose={(department) => void startNewSession(department)} />
        {error ? (
          <p role="alert" className="error">
            {error}
          </p>
        ) : null}
      </section>
    );
  }

  if (phase === "onboarding") {
    return (
      <section className="page">
        <OnboardingGrid items={onboardingItems} busy={busy} onSubmit={(ids) => void submitOnboarding(ids)} />
        {error ? (
          <p role="alert" className="error">
            {error}
          </p>
        ) : null}
      </section>
    );
  }

  if (phase === "survey") {
    return (
      <section className="page">
        <h1>Your picks</h1>
        {notice ? <p className="notice">{notice}</p> : null}
        <ol className="picks" aria-label="your picks, most to least preferred">
          {picks.map((item) => (
            <li key={item.product_id}>{item.title ?? item.product_id}</li>
          ))}
        </ol>
        {picks.length === 0 ? <p>You have not ranked a slate yet.</p> : null}
        <SurveyForm busy={busy} onSubmit={(score) => void finish(score)} />
        {error ? (
          <p role="alert" className="error">
            {error}
          </p>
        ) : null}
      </section>
    );
  }

  return (
    <section className="page">
      <header className="page-header">
        <h1>Play</h1>
        <p className="round-counter" aria-live="polite">
          {slate ? `Round ${slate.round} of ${roundCap}` : "—"}
        </p>
        <button type="button" className="secondary" onClick={() => void stop()} disabled={busy}>
          Stop
        </button>
      </header>

      <p className="notice">
        Your rankings are saved. You can delete them after you press Stop.
      </p>

      {notice ? <p className="notice">{notice}</p> : null}

      {settled && bannerOpen ? (
        <div className="banner" role="status">
          <p>
            Two slates in a row kept the same order, so the model has your preferences. Your current picks:
          </p>
          <ol>
            {picks.map((item) => (
              <li key={item.product_id}>{item.title ?? item.product_id}</li>
            ))}
          </ol>
          <div className="actions">
            <button type="button" className="secondary" onClick={() => setBannerOpen(false)}>
              Keep ranking
            </button>
            <button type="button" onClick={() => void stop()} disabled={busy}>
              Stop
            </button>
          </div>
        </div>
      ) : null}

      <p className="lead">Order the five items from most to least preferred, then confirm.</p>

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
            <button type="button" onClick={() => void confirm()} disabled={busy}>
              Confirm ranking
            </button>
          </div>
        </>
      ) : null}
    </section>
  );
}
