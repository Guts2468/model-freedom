import { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { HFModel } from '../types';

interface HubSearchProps {
  placeholder: string;
  disabled: boolean;
  onSearchStart?: () => void;
  onSelect?: (repoId: string) => void;
}

export function HubSearch({ placeholder, disabled, onSearchStart, onSelect }: HubSearchProps) {
  const [query, setQuery] = useState('');
  const [matches, setMatches] = useState<HFModel[] | null>(null);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const active = useRef<AbortController | null>(null);

  useEffect(() => () => active.current?.abort(), []);

  function edit(value: string) {
    active.current?.abort();
    active.current = null;
    setPending(false);
    setMatches(null);
    setError('');
    setQuery(value);
  }

  async function search() {
    const term = query.trim();
    if (disabled || active.current || !term) return;
    onSearchStart?.();
    const request = new AbortController();
    active.current = request;
    setPending(true);
    setMatches(null);
    setError('');
    try {
      const data = await api.hf.search(term, request.signal);
      if (!request.signal.aborted) setMatches(data.models);
    } catch (e) {
      if (!request.signal.aborted) {
        setError(e instanceof Error ? e.message : 'Hugging Face search failed');
      }
    } finally {
      if (!request.signal.aborted) {
        active.current = null;
        setPending(false);
      }
    }
  }

  return (
    <>
      <form className={onSelect ? 'picker-search' : 'hf-search'}
            onSubmit={event => { event.preventDefault(); void search(); }}>
        <input aria-label="Search Hugging Face models" placeholder={placeholder}
               value={query} onChange={event => edit(event.target.value)} />
        <button type="submit" disabled={disabled || pending || !query.trim()}>Search</button>
      </form>
      {pending && <p role="status">Searching Hugging Face…</p>}
      {error && <p role="alert" className="error">{error}</p>}
      {matches?.length === 0 && <p role="status">No matching models found.</p>}
      {matches?.map(({ id }) => onSelect ? (
        <button type="button" key={id} className="picker-row" disabled={disabled}
                onClick={() => onSelect(id)}>{id}</button>
      ) : <div key={id}>{id}</div>)}
    </>
  );
}
