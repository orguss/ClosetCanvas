import { lazy, Suspense, useEffect, useState } from "react";
import { AboutPage } from "./pages/AboutPage";
import { PlayPage } from "./pages/PlayPage";

// Only `make lab` sets this. A build without it leaves the simulator out of the bundle.
const SimulatorPage =
  import.meta.env.VITE_SIMULATOR === "true"
    ? lazy(() => import("./pages/SimulatorPage").then((module) => ({ default: module.SimulatorPage })))
    : null;

type Route = "#/play" | "#/simulator" | "#/about";

function currentRoute(): Route {
  const hash = window.location.hash;
  return hash === "#/simulator" || hash === "#/about" ? hash : "#/play";
}

export function App() {
  const [route, setRoute] = useState<Route>(currentRoute);

  useEffect(() => {
    const onChange = () => setRoute(currentRoute());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  return (
    <div className="app">
      <nav aria-label="primary">
        <span className="brand">Closet Canvas</span>
        <a href="#/play" aria-current={route === "#/play" ? "page" : undefined}>
          Play
        </a>
        {SimulatorPage ? (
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
        {route === "#/play" || (route === "#/simulator" && !SimulatorPage) ? <PlayPage /> : null}
        {SimulatorPage && route === "#/simulator" ? (
          <Suspense fallback={<p role="status">Loading simulator…</p>}>
            <SimulatorPage />
          </Suspense>
        ) : null}
      </main>
    </div>
  );
}
