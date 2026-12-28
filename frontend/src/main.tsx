import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Component, lazy, StrictMode, Suspense, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { GuideProvider } from "@/components/Guide";
import Shell from "@/components/Shell";
import { Button, LinkButton, Loading, TipProvider } from "@/components/ui";
import { ApiError } from "@/lib/api";
import Landing from "@/pages/Landing";
import "./index.css";

const Overview = lazy(() => import("@/pages/Overview"));
const Explorer = lazy(() => import("@/pages/Explorer"));
const Visualize = lazy(() => import("@/pages/Visualize"));
const Studio = lazy(() => import("@/pages/Studio"));
const Analyst = lazy(() => import("@/pages/Analyst"));
const Experiments = lazy(() => import("@/pages/Experiments"));
const ExperimentPage = lazy(() => import("@/pages/Experiment"));
const SettingsPage = lazy(() => import("@/pages/Settings"));

const client = new QueryClient({
  defaultOptions: { queries: { staleTime: 15_000, refetchOnWindowFocus: false, retry: (n, e) => n < 2 && (!(e instanceof ApiError) || e.status === 0 || e.status >= 500) } },
});

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    return this.state.failed ? <div className="mx-auto max-w-lg p-10"><h1 className="text-xl font-semibold">This page stopped working</h1><p className="mt-2 mb-4 text-dim">Your data and experiments are safe. Reloading usually fixes it.</p><Button variant="primary" onClick={() => window.location.reload()}>Reload</Button></div> : this.props.children;
  }
}
const NotFound = () => <div className="mx-auto max-w-lg p-10"><h1 className="text-xl font-semibold">There's nothing at this address</h1><p className="mt-2 mb-4 text-dim">The page may have been deleted, or the link is wrong.</p><LinkButton to="/app">Go to the overview</LinkButton></div>;

createRoot(document.getElementById("root")!).render(
  <StrictMode><QueryClientProvider client={client}><TipProvider delayDuration={250}><BrowserRouter><GuideProvider><Boundary><Suspense fallback={<div className="p-10"><Loading /></div>}>
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="/app" element={<Shell />}>
        <Route index element={<Overview />} />
        <Route path="d/:id" element={<Navigate to="explore" replace />} />
        <Route path="d/:id/explore" element={<Explorer />} /><Route path="d/:id/visualize" element={<Visualize />} />
        <Route path="d/:id/studio" element={<Studio />} /><Route path="d/:id/analyst" element={<Analyst />} />
        <Route path="experiments" element={<Experiments />} /><Route path="experiments/:id" element={<ExperimentPage />} />
        <Route path="settings" element={<SettingsPage />} /><Route path="*" element={<NotFound />} />
      </Route>
      <Route path="*" element={<NotFound />} />
    </Routes>
  </Suspense></Boundary></GuideProvider></BrowserRouter></TipProvider></QueryClientProvider></StrictMode>,
);
