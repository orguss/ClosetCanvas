import { lazy, Suspense, useEffect, useState } from "react";
import { AboutPage } from "./pages/AboutPage";
import { PlayPage } from "./pages/PlayPage";
import { api } from "./lib/api";

// Loaded on demand: the simulator's charts stay out of the Play page's bundle.
const SimulatorPage = lazy(() => import("./pages/SimulatorPage").then((module) => ({ default: module.SimulatorPage })));

type Route = "#/play" | "#/simulator" | "#/about";

function currentRoute(): Route {
  const hash = window.location.hash;
  return hash === "#/simulator" || hash === "#/about" ? hash : "#/play";
}

export function App() {
  const [route, setRoute] = useState<Route>(currentRoute);
  const [simEnabled, setSimEnabled] = useState(false);

  useEffect(() => {
    const onChange = () => setRoute(currentRoute());
    window.addEventListener("hashchange", onChange);
    api
      .config()
      .then((config) => setSimEnabled(config.sim_enabled))
      .catch(() => setSimEnabled(false));
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const showSimulator = simEnabled && route === "#/simulator";

  return (
    <div className="app">
      <nav aria-label="primary">
        <span className="brand">Closet Canvas</span>
        <a href="#/play" aria-current={route === "#/play" ? "page" : undefined}>
          Play
        </a>
        {simEnabled ? (
          <a href="#/simulator" aria-current={route === "#/simulator" ? "page" : undefined}>
            Simulator
          </a>
        ) : null}
        <a href="#/about" aria-current={route === "#/about" ? "page" : undefined}>
          About
        </a>
      </nav>
      <main>
        {route === "#/about" ? <AboutPage /> : null}
        {route === "#/play" || (route === "#/simulator" && !simEnabled) ? <PlayPage /> : null}
        {showSimulator ? (
          <Suspense fallback={<p role="status">Loading simulator…</p>}>
            <SimulatorPage />
          </Suspense>
        ) : null}
      </main>
    </div>
  );
}
