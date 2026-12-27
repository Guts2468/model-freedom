import { useState, useEffect, useRef } from 'react';
import { api } from '../api/client';
import type { FileEntry } from '../types';

interface FileBrowserProps {
  onSettingsChanged?: () => void;
  initialPath?: string | null;
}

export function FileBrowser({ onSettingsChanged, initialPath }: FileBrowserProps = {}) {
  const [settings, setSettings] = useState<any>(null);
  const [currentPath, setCurrentPath] = useState<string>('');
  const [entries, setEntries] = useState<FileEntry[]>([]);
  const [selectedFile, setSelectedFile] = useState<string | null>(null);
  const [fileContent, setFileContent] = useState<string>('');
  const [editing, setEditing] = useState(false);
  const [writeEnabled, setWriteEnabled] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const sequence = useRef(0);
  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const data = await api.settings();
        if (!active) return;
        setSettings(data);
        const start = initialPath || (await api.scanRoots()).roots[0];
        if (!active || !start) return;
        setCurrentPath(start);
        if (data.file_tools_enabled) await loadDirectory(start);
      } catch (e) {
        if (active) setError(e instanceof Error ? e.message : 'Failed to fetch settings');
      }
    })();
    return () => { active = false; sequence.current++; };
  }, [initialPath]);

  const loadDirectory = async (path: string) => {
    const id = ++sequence.current;
    setLoading(true);
    setError(null);
    try {
      const data = await api.files.list(path);
      if (id !== sequence.current) return;
      setEntries(data.entries || []);
      setCurrentPath(path);
    } catch (e) {
      if (id === sequence.current) setError(e instanceof Error ? e.message : 'List failed');
    } finally {
      if (id === sequence.current) setLoading(false);
    }
  };

  const handleFileClick = async (entry: FileEntry) => {
    if (entry.is_dir) {
      loadDirectory(entry.path);
    } else {
      setSelectedFile(entry.path);
      setLoading(true);
      setError(null);
      try {
        const data = await api.files.read(entry.path);
        setFileContent(data.content || '');
        setEditing(false);
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Read failed');
      } finally {
        setLoading(false);
      }
    }
  };

  const handleSave = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      await api.files.write(selectedFile, fileContent);
      setEditing(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Write failed');
    } finally {
      setLoading(false);
    }
  };

  const handleToggleWrite = async () => {
    const newEnabled = !writeEnabled;
    setWriteEnabled(newEnabled);
    try {
      const updated = await api.updateSettings({ file_tools_enabled: newEnabled });
      setSettings(updated);
      onSettingsChanged?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Toggle failed');
    }
  };

  const handleEnableTools = async () => {
    try {
      const updated = await api.updateSettings({ file_tools_enabled: true });
      setSettings(updated);
      onSettingsChanged?.();
      const data = await api.settings();
      setSettings(data);
      const roots = await api.scanRoots();
      const start = roots.roots[0] || currentPath;
      if (start) {
        setCurrentPath(start);
        loadDirectory(start);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Enable failed');
    }
  };

  const fileToolsEnabled = settings?.file_tools_enabled === true;

  if (!fileToolsEnabled) {
    return (
      <div className="file-browser disabled">
        <h3>File Library</h3>
        <p>File tools are disabled. Enable in Settings to access local files.</p>
        <button onClick={handleEnableTools}>Enable File Tools</button>
      </div>
    );
  }

  return (
    <div className="file-browser">
      <div className="file-browser-header">
        <h3>File Library</h3>
        <div className="file-browser-controls">
          <label>
            <input
              type="checkbox"
              checked={writeEnabled}
              onChange={handleToggleWrite}
            />
            Write Enabled
          </label>
          <input
            type="text"
            value={currentPath}
            onChange={e => setCurrentPath(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && loadDirectory((e.target as HTMLInputElement).value)}
            placeholder="Path"
          />
          <button onClick={() => loadDirectory(currentPath)}>Load</button>
        </div>
      </div>
      <div className="file-browser-content">
        <div className="file-tree">
          {loading && <div>Loading...</div>}
          {entries.map(entry => (
            <div
              key={entry.path}
              onClick={() => handleFileClick(entry)}
              className={`file-node ${entry.path === selectedFile ? 'selected' : ''}`}
            >
              {entry.is_dir ? '📁' : '📄'} {entry.name}
            </div>
          ))}
        </div>
        {selectedFile && (
          <div className="file-editor">
            <div className="file-editor-header">
              <span>{selectedFile}</span>
              <div>
                {editing ? (
                  <button onClick={handleSave}>Save</button>
                ) : (
                  <button onClick={() => setEditing(true)} disabled={!writeEnabled}>
                    Edit
                  </button>
                )}
              </div>
            </div>
            <textarea
              value={fileContent}
              onChange={e => setFileContent(e.target.value)}
              disabled={!editing}
              className="file-content"
            />
          </div>
        )}
      </div>
      {error && <div className="file-browser-error">Error: {error}</div>}
    </div>
  );
}
