import type { HealthStatus } from '../types';

interface StatusBannerProps {
  health: HealthStatus | null;
  modelCount: number;
}

export function StatusBanner({ health, modelCount }: StatusBannerProps) {
  if (!health) {
    return null;
  }
  const llamaMissing = !health.llama_server?.available;
  const noModels = modelCount === 0;
  return (
    <div className="status-banner">
      {llamaMissing && <span className="status-chip warn">llama-server not found</span>}
      {noModels && <span className="status-chip warn">No models yet</span>}
      {health.database_path && (
        <span className="status-chip">DB: {health.database_path}</span>
      )}
      {health.ram?.total_bytes ? (
        <span className="status-chip">
          RAM {formatBytes(health.ram.available_bytes)} free / {formatBytes(health.ram.total_bytes)}
        </span>
      ) : null}
      {health.vram?.available && health.vram.total_bytes ? (
        <span className="status-chip">
          VRAM {formatBytes(health.vram.free_bytes)} free / {formatBytes(health.vram.total_bytes)}
        </span>
      ) : null}
    </div>
  );
}

function formatBytes(bytes: number | null | undefined): string {
  if (!bytes) {
    return 'unknown';
  }
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) {
    return `${gb.toFixed(1)} GB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
}
