import { Link, NavLink, Outlet } from "react-router-dom";
import { useMeta } from "../api/client";

/** A page with one highlighter swipe: the gold evidence this tool is about. */
function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 16 20" aria-hidden="true">
      <rect x="0.5" y="0.5" width="15" height="19" rx="1.5" fill="var(--sheet)" stroke="currentColor" />
      <rect x="3" y="4" width="10" height="1.4" fill="var(--rule-strong)" />
      <rect x="2.5" y="8" width="11" height="3.2" fill="var(--hi)" />
      <rect x="3" y="13.5" width="7" height="1.4" fill="var(--rule-strong)" />
    </svg>
  );
}

export function Layout() {
  const meta = useMeta();
  return (
    <>
      <header className="app-header">
        <Link to="/dashboard" className="brand">
          <BrandMark />
          mmrag
        </Link>
        <nav>
          <NavLink to="/dashboard">Dashboard</NavLink>
          <NavLink to="/runs">Runs</NavLink>
          <NavLink to="/compare">Compare</NavLink>
          <NavLink to="/playground">Playground</NavLink>
          <NavLink to="/annotate">Annotate</NavLink>
        </nav>
        <span className={`meta ${meta.isError ? "down" : ""}`}>
          {meta.data ? (
            <>
              {meta.data.hardware}
              <br />
              <span>
                {meta.data.device} · v{meta.data.version}
              </span>
            </>
          ) : meta.isError ? (
            "The API isn't responding. Is `mmrag serve` running?"
          ) : null}
        </span>
      </header>
      <main>
        <Outlet />
      </main>
    </>
  );
}

export function Status({ loading, error, empty }: { loading?: boolean; error?: unknown; empty?: boolean | string }) {
  if (loading) return <div className="loading">Loading…</div>;
  if (error) return <div className="error">{error instanceof Error ? error.message : "The request failed."}</div>;
  if (empty) return <div className="empty">{typeof empty === "string" ? empty : "Nothing here yet."}</div>;
  return null;
}
