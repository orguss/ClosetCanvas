import { useEffect, useState } from "react";
import { AboutPage } from "./pages/AboutPage";
import { PlayPage } from "./pages/PlayPage";
import { SimulatorPage } from "./pages/SimulatorPage";

const ROUTES = {
  "#/play": PlayPage,
  "#/simulator": SimulatorPage,
  "#/about": AboutPage,
} as const;

type Route = keyof typeof ROUTES;

function currentRoute(): Route {
  const hash = window.location.hash as Route;
  return hash in ROUTES ? hash : "#/play";
}

export function App() {
  const [route, setRoute] = useState<Route>(currentRoute);

  useEffect(() => {
    const onChange = () => setRoute(currentRoute());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const Page = ROUTES[route];

  return (
    <div className="app">
      <nav aria-label="primary">
        <span className="brand">Closet Canvas</span>
        <a href="#/play" aria-current={route === "#/play" ? "page" : undefined}>
          Play
        </a>
        <a href="#/simulator" aria-current={route === "#/simulator" ? "page" : undefined}>
          Simulator
        </a>
        <a href="#/about" aria-current={route === "#/about" ? "page" : undefined}>
          About
        </a>
      </nav>
      <main>
        <Page />
      </main>
    </div>
  );
}
