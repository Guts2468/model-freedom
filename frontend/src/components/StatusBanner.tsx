import type { HealthStatus } from '../types';
import { useDeviceMonitor } from '../hooks/useDeviceMonitor';
import type { MeterView } from '../lib/deviceMonitor';

interface StatusBannerProps {
  health: HealthStatus | null;
  modelCount: number;
}

function MemoryMeter({ meter }: { meter: MeterView }) {
  const level = meter.warning ? meter.warning.severity : 'normal';
  return (
    <div className={`device-meter device-meter-${level}`} data-status={meter.status}>
      <div className="device-meter-head">
        <span className="device-meter-label">{meter.label}</span>
        <span className="device-meter-value">{meter.valueText}</span>
      </div>
      {meter.usedPct !== null && meter.barLabel && (
        <div
          className="device-meter-bar"
          role="progressbar"
          aria-label={meter.barLabel}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(meter.usedPct)}
          aria-valuetext={`${Math.round(meter.usedPct)}% used`}
        >
          <span style={{ width: `${Math.max(0, Math.min(100, meter.usedPct))}%` }} />
        </div>
      )}
      {meter.warning && (
        <span className={`device-warning ${meter.warning.severity}`} role="status">
          {meter.warning.text}
        </span>
      )}
    </div>
  );
}

export function StatusBanner({ health, modelCount }: StatusBannerProps) {
  const monitor = useDeviceMonitor(health);
  const llamaMissing = health ? !health.llama_server?.available : false;
  const noModels = health ? modelCount === 0 : false;

  return (
    <div className="status-banner">
      <div className="status-banner-chips">
        {llamaMissing && <span className="status-chip warn">llama-server not found</span>}
        {noModels && <span className="status-chip warn">No models yet</span>}
        {health?.database_path && (
          <span className="status-chip">DB: {health.database_path}</span>
        )}
      </div>
      <div
        className={`device-monitor${monitor.stale ? ' is-stale' : ''}`}
        role="group"
        aria-label="Live memory monitor"
      >
        <div className="device-monitor-meters">
          {monitor.ram && <MemoryMeter meter={monitor.ram} />}
          {monitor.vram && <MemoryMeter meter={monitor.vram} />}
          {!monitor.ram && !monitor.vram && (
            <span className="device-monitor-empty">{monitor.stateLabel}</span>
          )}
        </div>
        <div className="device-monitor-meta">
          {monitor.ram && (
            <span className={`device-monitor-state ${monitor.phase}`}>
              <span className="device-state-dot" aria-hidden="true" />
              {monitor.stateLabel}
            </span>
          )}
          <button
            type="button"
            className="device-refresh"
            onClick={monitor.refresh}
            disabled={monitor.refreshing}
            aria-label="Refresh memory readings"
            title="Refresh memory readings"
          >
            <span aria-hidden="true">↻</span> Refresh
          </button>
        </div>
      </div>
    </div>
  );
}
