import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import ReactDOM from "react-dom/client";
import { Navigate, RouterProvider, createBrowserRouter } from "react-router-dom";
import { Layout } from "./components/Layout";
import "@fontsource/ibm-plex-sans/latin-400.css";
import "@fontsource/ibm-plex-sans/latin-500.css";
import "@fontsource/ibm-plex-sans/latin-600.css";
import "@fontsource/ibm-plex-sans-condensed/latin-500.css";
import "@fontsource/ibm-plex-sans-condensed/latin-600.css";
import "@fontsource/ibm-plex-sans-condensed/latin-700.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "./styles.css";
import { DashboardView } from "./views/DashboardView";
import { RunView } from "./views/RunView";
import { RunsView } from "./views/RunsView";
import { AnnotateSetView } from "./views/AnnotateSetView";
import { AnnotateView } from "./views/AnnotateView";
import { PlaygroundView } from "./views/PlaygroundView";
import { CompareView } from "./views/CompareView";

const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 60_000, refetchOnWindowFocus: false, retry: 1 } },
});

const router = createBrowserRouter([
  {
    element: <Layout />,
    children: [
      { path: "/", element: <Navigate to="/dashboard" replace /> },
      { path: "/dashboard", element: <DashboardView /> },
      { path: "/runs", element: <RunsView /> },
      { path: "/runs/:runId", element: <RunView /> },
      { path: "/runs/:runId/queries/:queryId", element: <RunView /> },
      { path: "/compare", element: <CompareView /> },
      { path: "/playground", element: <PlaygroundView /> },
      { path: "/annotate", element: <AnnotateView /> },
      { path: "/annotate/:setId", element: <AnnotateSetView /> },
      { path: "/annotate/:setId/q/:queryId", element: <AnnotateSetView /> },
      { path: "*", element: <div className="empty">No page here. Go back to the <a href="/dashboard">dashboard</a>.</div> },
    ],
  },
]);

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </React.StrictMode>,
);
