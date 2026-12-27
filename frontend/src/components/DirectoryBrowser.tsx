import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { api } from '../api/client';

interface DirectoryBrowserProps {
  title: string;
  mode: 'directory' | 'gguf';
  onPick: (path: string) => void;
  onClose: () => void;
}

export function DirectoryBrowser({ title, mode, onPick, onClose }: DirectoryBrowserProps) {
  const panelRef = useRef<HTMLDivElement>(null);
  const [path, setPath] = useState<string>('');
  const [parent, setParent] = useState<string | null>(null);
  const [entries, setEntries] = useState<Array<{ name: string; path: string; is_dir: boolean }>>([]);
  const [error, setError] = useState<string | null>(null);

  const load = async (next?: string) => {
    setError(null);
    try {
      const data = await api.browse(next);
      setPath(data.path);
      setParent(data.parent);
      setEntries(data.entries || []);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Browse failed');
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const focusables = (root: HTMLElement) => Array.from(root.querySelectorAll<HTMLElement>(
    'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
  )).filter(element => !element.hasAttribute('disabled') && element.getAttribute('aria-hidden') !== 'true');

  useEffect(() => {
    const previouslyFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const root = panelRef.current;
    if (!root) return;
    const first = focusables(root)[0];
    (first ?? root).focus();
    return () => {
      if (previouslyFocused?.isConnected && !previouslyFocused.hasAttribute('disabled')) {
        previouslyFocused.focus();
      }
    };
  }, []);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      onClose();
      return;
    }
    if (event.key !== 'Tab') return;
    const root = panelRef.current;
    if (!root) return;
    const items = focusables(root);
    if (items.length === 0) {
      event.preventDefault();
      root.focus();
      return;
    }
    const first = items[0];
    const last = items[items.length - 1];
    const active = document.activeElement;
    if (event.shiftKey) {
      if (active === first || active === root || !root.contains(active)) {
        event.preventDefault();
        last.focus();
      }
    } else if (active === last || active === root || !root.contains(active)) {
      event.preventDefault();
      first.focus();
    }
  };

  return (
    <div
      className="directory-browser"
      ref={panelRef}
      role="dialog"
      aria-modal="true"
      aria-labelledby="directory-browser-title"
      tabIndex={-1}
      onKeyDown={onKeyDown}
    >
      <div className="settings-header">
        <h3 id="directory-browser-title">{title}</h3>
        <button type="button" onClick={onClose} aria-label="Close browser">✕</button>
      </div>
      <p className="browse-path">{path || 'Loading…'}</p>
      <div className="browse-actions">
        {parent && <button onClick={() => void load(parent)}>Up</button>}
        {mode === 'directory' && path && (
          <button className="primary" onClick={() => onPick(path)}>Use this folder</button>
        )}
      </div>
      <ul className="browse-list">
        {entries.map(entry => {
          const isGguf = entry.name.toLowerCase().endsWith('.gguf');
          if (mode === 'gguf' && !entry.is_dir && !isGguf) {
            return null;
          }
          return (
            <li key={entry.path}>
              <button
                onClick={() => {
                  if (entry.is_dir) {
                    void load(entry.path);
                  } else if (mode === 'gguf') {
                    onPick(entry.path);
                  }
                }}
              >
                {entry.is_dir ? '📁' : '📄'} {entry.name}
              </button>
            </li>
          );
        })}
      </ul>
      {error && <div className="error">Error: {error}</div>}
    </div>
  );
}
