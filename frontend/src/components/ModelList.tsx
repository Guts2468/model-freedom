import { api } from '../api/client';
import type { ModelRecord } from '../types';

interface ModelListProps {
  models: ModelRecord[];
  onSelect: (model: ModelRecord) => void;
  onChanged: () => void;
  selectedPath?: string;
}

export function ModelList({ models, onSelect, onChanged, selectedPath }: ModelListProps) {
  const handleScan = async () => {
    try {
      const rootsResponse = await api.scanRoots();
      if (rootsResponse.roots.length === 0) {
        return;
      }
      await api.scan();
      onChanged();
    } catch (e) {
      console.error('Scan failed', e);
    }
  };

  const handleDelete = async (path: string) => {
    try {
      await api.deleteModel(path);
      onChanged();
    } catch (e) {
      console.error('Delete failed', e);
    }
  };

  const formatSize = (bytes: number) => {
    const units = ['B', 'KB', 'MB', 'GB'];
    let size = bytes;
    let unitIndex = 0;
    while (size >= 1024 && unitIndex < units.length - 1) {
      size /= 1024;
      unitIndex++;
    }
    return `${size.toFixed(1)} ${units[unitIndex]}`;
  };

  const formatDate = (timestamp: number) => {
    return new Date(timestamp * 1000).toLocaleDateString();
  };

  return (
    <div className="model-list">
      <div className="model-list-header">
        <h3>Discovered Models ({models.length})</h3>
        <div className="scan-controls">
          <button onClick={handleScan}>Scan</button>
        </div>
      </div>
      <div className="model-grid">
        {models.length === 0 ? (
          <div className="no-models">No models found. Add a scan root or browse to a GGUF file, then click Scan. Heretic/abliterated bases can be picked with Browse even if they do not appear in dropdowns.</div>
        ) : (
          models.map(model => (
            <div
              key={model.path}
              className={`model-card ${model.path === selectedPath ? 'selected' : ''}`}
              onClick={() => onSelect(model)}
            >
              <div className="model-info">
                <div className="model-name">{model.name}</div>
                <div className="model-meta">
                  <span className="model-format">{model.format.toUpperCase()}</span>
                  <span className="model-size">{formatSize(model.size_bytes)}</span>
                  <span className="model-date">{formatDate(model.modified_at)}</span>
                </div>
                {model.metadata && (
                  <div className="model-details">
                    {model.metadata.quantization && <span>Quant: {model.metadata.quantization}</span>}
                    {model.metadata.architecture && <span>Arch: {model.metadata.architecture}</span>}
                    {model.metadata.context_length && <span>Ctx: {model.metadata.context_length}</span>}
                  </div>
                )}
                <button
                  className="danger"
                  onClick={event => {
                    event.stopPropagation();
                    void handleDelete(model.path);
                  }}
                >
                  Remove from index
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
