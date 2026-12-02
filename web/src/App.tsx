import { useCallback, useEffect, useState } from 'react';
import {
  clearMemoryAuth,
  fetchCapabilities,
  fetchCatalog,
  fetchHardware,
  fetchJobs,
  fetchRuns,
  hasCsrfToken,
  logoutSession,
  restoreAuthSession,
  setUnauthorizedHandler,
} from './api/client';
import { AuthGate } from './components/AuthGate';
import { Layout, type NavRoute } from './components/Layout';
import type {
  CapabilitiesResponse,
  CatalogResponse,
  GcsStatus,
  HardwareResponse,
  JobSpec,
  JobSummary,
  RunIndexEntry,
} from './types/gbench';
import { createDefaultJobSpec } from './utils/cliPreview';
import { CompareView } from './views/CompareView';
import { QueueView } from './views/QueueView';
import { RunDetailView } from './views/RunDetailView';
import { RunsView } from './views/RunsView';
import { SubmitView } from './views/SubmitView';

interface ParsedRoute {
  route: NavRoute;
  runId: string | null;
  compareIds: string[];
}

function parseLocation(): ParsedRoute {
  const path = window.location.pathname;
  const params = new URLSearchParams(window.location.search);
  if (path.startsWith('/queue')) {
    return { route: 'queue', runId: null, compareIds: [] };
  }
  if (path.startsWith('/runs/')) {
    const raw = decodeURIComponent(path.slice('/runs/'.length));
    return { route: 'run-detail', runId: raw || null, compareIds: [] };
  }
  if (path.startsWith('/runs')) {
    return { route: 'runs', runId: null, compareIds: [] };
  }
  if (path.startsWith('/compare')) {
    const runsParam = params.get('runs') ?? '';
    return {
      route: 'compare',
      runId: null,
      compareIds: runsParam
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean),
    };
  }
  return { route: 'submit', runId: null, compareIds: [] };
}

export function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [authenticated, setAuthenticated] = useState<boolean>(() => hasCsrfToken());
  const [authChecking, setAuthChecking] = useState<boolean>(() => !hasCsrfToken());
  const [nav, setNav] = useState<ParsedRoute>(() => parseLocation());

  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null);
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [hardwareData, setHardwareData] = useState<HardwareResponse | null>(null);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [runs, setRuns] = useState<RunIndexEntry[]>([]);
  const [gcsStatus, setGcsStatus] = useState<GcsStatus | null>(null);
  const [resultsDir, setResultsDir] = useState<string | null>(null);
  const [runsLoading, setRunsLoading] = useState(false);

  const [composerSpec, setComposerSpec] = useState<JobSpec>(() =>
    createDefaultJobSpec('performance', 1),
  );

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      setAuthenticated(false);
    });
    return () => setUnauthorizedHandler(null);
  }, []);

  useEffect(() => {
    if (hasCsrfToken()) {
      setAuthChecking(false);
      return;
    }
    let cancelled = false;
    void (async () => {
      try {
        const ok = await restoreAuthSession();
        if (cancelled) return;
        if (ok) {
          setAuthenticated(true);
          return;
        }
        try {
          const caps = await fetchCapabilities({ skipUnauthorizedCallback: true });
          if (!cancelled && caps.auth_mode !== 'local_token') {
            setCapabilities(caps);
            setAuthenticated(true);
            return;
          }
        } catch {
          // External auth not active; fall back to local AuthGate.
        }
        if (!cancelled) {
          setAuthenticated(false);
        }
      } finally {
        if (!cancelled) {
          setAuthChecking(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const onPopState = () => setNav(parseLocation());
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const navigate = useCallback((next: ParsedRoute) => {
    let url = '/submit';
    if (next.route === 'queue') url = '/queue';
    else if (next.route === 'runs') url = '/runs';
    else if (next.route === 'run-detail' && next.runId) {
      url = `/runs/${encodeURIComponent(next.runId)}`;
    } else if (next.route === 'compare') {
      const qs =
        next.compareIds.length > 0
          ? `?runs=${encodeURIComponent(next.compareIds.join(','))}`
          : '';
      url = `/compare${qs}`;
    }
    window.history.pushState(null, '', url);
    setNav(next);
  }, []);

  const refreshCapabilities = useCallback(async () => {
    if (!authenticated) return;
    try {
      const caps = await fetchCapabilities();
      setCapabilities(caps);
    } catch {
      // Handled via 401 callback or transient state
    }
  }, [authenticated]);

  const refreshQueueAndHardware = useCallback(async () => {
    if (!authenticated) return;
    try {
      const [hwRes, jobsRes] = await Promise.all([fetchHardware(), fetchJobs()]);
      setHardwareData(hwRes);
      setJobs(jobsRes.jobs);
    } catch {
      // Handled via 401 callback or transient state
    }
  }, [authenticated]);

  const refreshRuns = useCallback(async () => {
    if (!authenticated) return;
    setRunsLoading(true);
    try {
      const res = await fetchRuns();
      setRuns(res.runs);
      setGcsStatus(res.gcs);
      setResultsDir(res.results_dir ?? null);
    } catch {
      // Handled by apiFetch
    } finally {
      setRunsLoading(false);
    }
  }, [authenticated]);

  useEffect(() => {
    if (!authenticated) return;
    void refreshCapabilities();
    void fetchCatalog().then(setCatalog).catch(() => undefined);
    void refreshQueueAndHardware();
    void refreshRuns();
  }, [authenticated, refreshCapabilities, refreshQueueAndHardware, refreshRuns]);

  useEffect(() => {
    if (!authenticated) return;
    const intervalMs = nav.route === 'queue' ? 3000 : 10000;
    const timer = window.setInterval(() => {
      void refreshQueueAndHardware();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [authenticated, nav.route, refreshQueueAndHardware]);

  async function handleLogout() {
    await logoutSession();
    clearMemoryAuth();
    setAuthenticated(false);
    setAuthChecking(false);
    setCapabilities(null);
    setCatalog(null);
    setHardwareData(null);
    setJobs([]);
    setRuns([]);
  }

  if (authChecking) {
    return (
      <div className="min-h-screen flex items-center justify-center px-4">
        <div className="panel-surface rounded-md px-5 py-3 text-xs font-mono text-[var(--ink-secondary)]">
          Verifying workstation session…
        </div>
      </div>
    );
  }

  if (!authenticated) {
    return (
      <AuthGate
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onAuthenticated={() => setAuthenticated(true)}
      />
    );
  }

  return (
    <Layout
      route={nav.route}
      onNavigate={(r) => navigate({ route: r, runId: null, compareIds: nav.compareIds })}
      theme={theme}
      onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
      onLogout={handleLogout}
      capabilities={capabilities}
      hardwareData={hardwareData}
      jobs={jobs}
    >
      {nav.route === 'submit' && (
        <SubmitView
          spec={composerSpec}
          onChange={setComposerSpec}
          catalog={catalog}
          capabilities={capabilities}
          hardwareData={hardwareData}
          onEnqueued={() => {
            void refreshCapabilities();
            void refreshQueueAndHardware();
            navigate({ route: 'queue', runId: null, compareIds: [] });
          }}
          onOpenRun={(runId) =>
            navigate({ route: 'run-detail', runId, compareIds: nav.compareIds })
          }
          onOpenQueue={() =>
            navigate({ route: 'queue', runId: null, compareIds: nav.compareIds })
          }
        />
      )}

      {nav.route === 'queue' && (
        <QueueView
          jobs={jobs}
          hardwareData={hardwareData}
          onRefresh={() => void refreshQueueAndHardware()}
          onCloneToComposer={(spec) => {
            setComposerSpec(spec);
            navigate({ route: 'submit', runId: null, compareIds: [] });
          }}
          onOpenRun={(runId) =>
            navigate({ route: 'run-detail', runId, compareIds: nav.compareIds })
          }
        />
      )}

      {nav.route === 'runs' && (
        <RunsView
          runs={runs}
          gcs={gcsStatus ?? hardwareData?.gcs ?? null}
          resultsDir={resultsDir}
          jobs={jobs}
          loading={runsLoading}
          onRefresh={() => void refreshRuns()}
          onOpenRun={(runId) =>
            navigate({ route: 'run-detail', runId, compareIds: nav.compareIds })
          }
          onCompareRuns={(ids) =>
            navigate({ route: 'compare', runId: null, compareIds: ids })
          }
          onOpenQueue={() =>
            navigate({ route: 'queue', runId: null, compareIds: nav.compareIds })
          }
        />
      )}

      {nav.route === 'run-detail' && nav.runId && (
        <RunDetailView
          runId={nav.runId}
          gcs={gcsStatus ?? hardwareData?.gcs ?? null}
          catalog={catalog}
          onBack={() => navigate({ route: 'runs', runId: null, compareIds: nav.compareIds })}
          onCompare={(rid) => {
            const nextIds = nav.compareIds.includes(rid)
              ? nav.compareIds
              : [...nav.compareIds, rid];
            navigate({ route: 'compare', runId: null, compareIds: nextIds });
          }}
        />
      )}

      {nav.route === 'compare' && (
        <CompareView
          availableRuns={runs}
          selectedRunIds={nav.compareIds}
          onChangeRunIds={(ids) =>
            navigate({ route: 'compare', runId: null, compareIds: ids })
          }
          onOpenRun={(runId) =>
            navigate({ route: 'run-detail', runId, compareIds: nav.compareIds })
          }
        />
      )}
    </Layout>
  );
}

export default App;
