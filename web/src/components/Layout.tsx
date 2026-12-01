import { NavLink, Outlet } from "react-router-dom";
import { useMeta } from "../api/client";

export function Layout() {
  const meta = useMeta();
  return (
    <>
      <header className="app-header">
        <span className="brand">mmrag</span>
        <nav>
          <NavLink to="/dashboard">Dashboard</NavLink>
          <NavLink to="/runs">Runs</NavLink>
          <NavLink to="/playground">Playground</NavLink>
          <NavLink to="/annotate">Annotate</NavLink>
        </nav>
        <span className="meta">
          {meta.data ? `v${meta.data.version} · ${meta.data.device} · ${meta.data.hardware}` : meta.isError ? "API unreachable" : ""}
        </span>
      </header>
      <main>
        <Outlet />
      </main>
    </>
  );
}

export function Status({ loading, error, empty }: { loading?: boolean; error?: unknown; empty?: boolean }) {
  if (loading) return <div className="loading">Loading…</div>;
  if (error) return <div className="error">{error instanceof Error ? error.message : "Something went wrong"}</div>;
  if (empty) return <div className="empty">Nothing here yet.</div>;
  return null;
}
