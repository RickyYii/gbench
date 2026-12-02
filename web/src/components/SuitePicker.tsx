import { useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Container,
  Network,
  Search,
  Wrench,
  AlertTriangle,
} from 'lucide-react';
import type { CatalogResponse, SuiteCatalogItem } from '../types/gbench';
import { FieldHelp } from './FieldHelp';

interface SuitePickerProps {
  catalog: CatalogResponse;
  selectedEvals: string[];
  onChange: (next: string[]) => void;
}

type SuiteFilter = 'all' | 'tools' | 'sandboxed' | 'network' | 'named_only';

export function SuitePicker({ catalog, selectedEvals, onChange }: SuitePickerProps) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<SuiteFilter>('all');
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});

  const suiteByName = useMemo(() => {
    const map = new Map<string, SuiteCatalogItem>();
    for (const s of catalog.suites) {
      map.set(s.name, s);
    }
    return map;
  }, [catalog.suites]);

  const isAllSelected = selectedEvals.includes('all');
  const selectedSet = useMemo(() => new Set(selectedEvals), [selectedEvals]);

  const effectiveSelectedNames = useMemo(() => {
    if (isAllSelected) {
      return new Set(
        catalog.suites.filter((s) => !s.named_only).map((s) => s.name),
      );
    }
    return selectedSet;
  }, [isAllSelected, catalog.suites, selectedSet]);

  const matchingSuites = useMemo(() => {
    const q = query.trim().toLowerCase();
    return new Set(
      catalog.suites
        .filter((s) => {
          if (filter === 'tools' && !s.tool_calling) return false;
          if (filter === 'sandboxed' && !s.sandboxed) return false;
          if (filter === 'network' && !s.per_task_network) return false;
          if (filter === 'named_only' && !s.named_only) return false;
          if (!q) return true;
          return (
            s.name.toLowerCase().includes(q) ||
            s.pillar.toLowerCase().includes(q)
          );
        })
        .map((s) => s.name),
    );
  }, [catalog.suites, filter, query]);

  function toggleSuite(name: string) {
    if (isAllSelected) {
      // Materialize built-in suite list minus/plus clicked suite
      const next = catalog.suites
        .filter((s) => !s.named_only && s.name !== name)
        .map((s) => s.name);
      if (suiteByName.get(name)?.named_only) {
        next.push(name);
      }
      onChange(next);
      return;
    }
    if (selectedSet.has(name)) {
      onChange(selectedEvals.filter((s) => s !== name));
    } else {
      onChange([...selectedEvals, name]);
    }
  }

  function togglePillar(suitesInPillar: string[], select: boolean) {
    const selectable = suitesInPillar.filter(
      (n) => !suiteByName.get(n)?.named_only || selectedSet.has(n),
    );
    if (isAllSelected) {
      const base = new Set(
        catalog.suites.filter((s) => !s.named_only).map((s) => s.name),
      );
      if (select) {
        selectable.forEach((n) => base.add(n));
      } else {
        suitesInPillar.forEach((n) => base.delete(n));
      }
      onChange(Array.from(base));
      return;
    }
    const next = new Set(selectedEvals);
    if (select) {
      for (const n of suitesInPillar) {
        if (!suiteByName.get(n)?.named_only) next.add(n);
      }
    } else {
      for (const n of suitesInPillar) next.delete(n);
    }
    onChange(Array.from(next));
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="w-3.5 h-3.5 text-[var(--ink-muted)] absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={`Search ${catalog.total_suites_count} suites across ${catalog.pillars.length} pillars…`}
            className="input-instrument w-full pl-8 pr-3 py-1.5 rounded text-xs"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => onChange(['all'])}
            className={`px-2.5 py-1 rounded text-[11px] font-mono border cursor-pointer ${
              isAllSelected
                ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                : 'panel-elevated hover:border-[var(--border-strong)]'
            }`}
          >
            Select All Built-In ({catalog.builtin_all_count})
          </button>
          <button
            type="button"
            onClick={() => onChange([])}
            title={`0 selected → CLI runs all ${catalog.builtin_all_count} built-in suites by default`}
            className="px-2.5 py-1 rounded text-[11px] font-mono panel-elevated hover:border-[var(--border-strong)] cursor-pointer"
          >
            Deselect All
          </button>
          <FieldHelp
            title="--evals Suite Selection"
            text={`Select individual suites, whole pillars, or all ${catalog.builtin_all_count} built-in suites. Leaving 0 explicitly selected also defaults to running all ${catalog.builtin_all_count} built-in suites (--evals-only). Named-only suites (swe_lancer, ui_control_osworld) run only when explicitly checked.`}
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        {(
          [
            ['all', 'All'],
            ['tools', 'Tool-Calling'],
            ['sandboxed', 'Sandboxed / Docker'],
            ['network', 'Per-Task Network'],
            ['named_only', 'Named-Only'],
          ] as Array<[SuiteFilter, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setFilter(key)}
            className={`px-2 py-0.5 rounded text-[11px] font-mono border cursor-pointer ${
              filter === key
                ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                : 'panel-inset text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            {label}
          </button>
        ))}
        <span className="ml-auto text-[11px] font-mono text-[var(--ink-secondary)]">
          {isAllSelected ? (
            <>
              Selected:{' '}
              <strong className="text-[var(--ink-primary)]">
                all ({catalog.builtin_all_count})
              </strong>
            </>
          ) : effectiveSelectedNames.size === 0 ? (
            <span className="text-[var(--amber)]">
              0 selected → CLI runs all {catalog.builtin_all_count} built-in suites by default
            </span>
          ) : (
            <>
              Selected:{' '}
              <strong className="text-[var(--ink-primary)]">
                {effectiveSelectedNames.size}
              </strong>
            </>
          )}
        </span>
      </div>

      <div className="space-y-2">
        {catalog.pillars.map((pillar) => {
          const visibleSuites = pillar.suites.filter((s) => matchingSuites.has(s));
          if (visibleSuites.length === 0) return null;
          const isCollapsed = Boolean(collapsed[pillar.id]);
          const selectedInPillar = pillar.suites.filter((s) =>
            effectiveSelectedNames.has(s),
          ).length;

          return (
            <div key={pillar.id} className="panel-inset rounded overflow-hidden">
              <div className="px-3 py-2 flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-elevated)]/60">
                <button
                  type="button"
                  onClick={() =>
                    setCollapsed((prev) => ({ ...prev, [pillar.id]: !isCollapsed }))
                  }
                  className="flex items-center gap-2 text-left text-xs font-semibold tracking-tight cursor-pointer"
                >
                  {isCollapsed ? (
                    <ChevronRight className="w-3.5 h-3.5 text-[var(--ink-secondary)]" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5 text-[var(--ink-secondary)]" />
                  )}
                  <span>{pillar.title}</span>
                  <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
                    ({selectedInPillar}/{pillar.suites.length})
                  </span>
                </button>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => togglePillar(pillar.suites, true)}
                    className="px-2 py-0.5 rounded text-[10px] font-mono panel-surface hover:border-[var(--border-strong)] cursor-pointer"
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    onClick={() => togglePillar(pillar.suites, false)}
                    className="px-2 py-0.5 rounded text-[10px] font-mono panel-surface hover:border-[var(--border-strong)] cursor-pointer"
                  >
                    Deselect All
                  </button>
                </div>
              </div>

              {!isCollapsed && (
                <div className="p-2.5 grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-1.5">
                  {visibleSuites.map((name) => {
                    const meta = suiteByName.get(name);
                    const checked = effectiveSelectedNames.has(name);
                    const sync = meta?.canonical_sync as
                      | { status?: string; synced?: string }
                      | undefined;
                    return (
                      <label
                        key={name}
                        className={`flex items-center justify-between gap-2 px-2.5 py-1.5 rounded border text-xs cursor-pointer transition-colors ${
                          checked
                            ? 'bg-[var(--accent-soft)] border-[var(--accent)]/50 text-[var(--ink-primary)]'
                            : 'panel-surface border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                        }`}
                        title={
                          sync?.status === 'reconciled'
                            ? `Canonical sync: ${sync.synced ?? 'reconciled'}`
                            : 'Click to toggle suite'
                        }
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleSuite(name)}
                            className="accent-[var(--accent)] rounded shrink-0"
                          />
                          <span className="font-mono text-[11px] truncate">{name}</span>
                        </div>

                        <div className="flex items-center gap-1 shrink-0">
                          {meta?.tool_calling && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1 py-0.2 rounded text-[9px] font-mono bg-[var(--accent-soft)] text-[var(--accent)]"
                              title="Requires --tool-call-parser on local server"
                            >
                              <Wrench className="w-2.5 h-2.5" />
                              tools
                            </span>
                          )}
                          {meta?.sandboxed && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1 py-0.2 rounded text-[9px] font-mono bg-[var(--bg-elevated)] text-[var(--ink-secondary)] border border-[var(--border-hairline)]"
                              title="Containerized / sandboxed execution"
                            >
                              <Container className="w-2.5 h-2.5" />
                              Docker
                            </span>
                          )}
                          {meta?.per_task_network && (
                            <span
                              className="inline-flex items-center px-1 py-0.2 rounded text-[9px] font-mono bg-[var(--amber-soft)] text-[var(--amber)]"
                              title="Creates 1 Docker network per concurrent sandbox"
                            >
                              <Network className="w-2.5 h-2.5" />
                            </span>
                          )}
                          {meta?.named_only && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1 py-0.2 rounded text-[9px] font-mono bg-[var(--rose-soft)] text-[var(--rose)]"
                              title="Excluded from --evals all; runs only when explicitly selected"
                            >
                              <AlertTriangle className="w-2.5 h-2.5" />
                              named
                            </span>
                          )}
                        </div>
                      </label>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
