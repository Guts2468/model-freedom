import { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { HealthStatus } from '../types';
import {
  DeviceMonitorController,
  monitorView,
  sampleFromHealth,
  type DeviceMonitorState,
  type DeviceMonitorView,
} from '../lib/deviceMonitor';

export interface DeviceMonitorHookResult extends DeviceMonitorView {
  refresh: () => void;
}

/** Live memory monitor: immediate sample, 5s polling, visibility pause/resume. */
export function useDeviceMonitor(health?: HealthStatus | null): DeviceMonitorHookResult {
  const controllerRef = useRef<DeviceMonitorController | null>(null);
  if (!controllerRef.current) {
    controllerRef.current = new DeviceMonitorController({
      fetchDevice: signal => api.device(signal),
      fallback: sampleFromHealth(health),
    });
  }
  const controller = controllerRef.current;
  const [state, setState] = useState<DeviceMonitorState>(() => controller.getState());

  useEffect(() => {
    let active = true;
    const unsubscribe = controller.subscribe(next => {
      if (active) setState(next);
    });
    setState(controller.getState());
    controller.setFallback(sampleFromHealth(health));
    return () => {
      active = false;
      unsubscribe();
    };
  }, [controller, health]);

  useEffect(() => {
    const doc = typeof document !== 'undefined' ? document : null;
    const syncVisibility = () => {
      controller.setVisible(!doc || doc.visibilityState !== 'hidden');
    };
    if (doc) doc.addEventListener('visibilitychange', syncVisibility);
    syncVisibility();
    controller.start();
    return () => {
      if (doc) doc.removeEventListener('visibilitychange', syncVisibility);
      controller.stop();
    };
  }, [controller]);

  return {
    ...monitorView(state),
    refresh: () => controller.refresh(),
  };
}
