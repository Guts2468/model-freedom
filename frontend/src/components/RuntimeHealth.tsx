import { formatBinaryBytes } from '../lib/advisory';
import type { InferenceStatus, VramSample } from '../types';

const guidance = {
  unexpected_exit: 'llama-server stopped unexpectedly. Check the server log before reloading.',
  forced_kill: 'llama-server needed a forced stop. Check available GPU memory before reloading.',
  gpu_compilation: 'GPU compilation failed. Check the GPU driver and llama-server build.',
  native_crash: 'The server log indicates a native crash. Check the runtime and GPU driver versions.',
};

function reading(sample?: VramSample | null) {
  return sample ? formatBinaryBytes(sample.free_bytes) : 'unavailable';
}

export function RuntimeHealth({ status }: { status: InferenceStatus }) {
  const info = status.runtime_diagnostics;
  if (!info || info.phase === 'loading') return null;
  const warnings = Object.entries(guidance).filter(([code]) => info.codes?.includes(code));
  const failed = info.phase === 'failed';
  if (!failed && !warnings.length && !info.before_load && !info.after_unload) return null;
  return (
    <section className="runtime-health" aria-label="Inference diagnostics" role="status">
      {failed && <strong>Load failed. Check the model path, runtime installation and available VRAM.</strong>}
      {warnings.map(([code, text]) => <strong key={code}>{text}</strong>)}
      {(info.before_load || info.after_unload) && (
        <span title="First NVIDIA GPU reported by nvidia-smi. Other processes also affect free memory.">
          Free VRAM · {info.before_load?.device || info.after_unload?.device || 'NVIDIA GPU'}
          {' · '}Before load {reading(info.before_load)}
          {info.phase === 'unloaded' && <> · After unload {reading(info.after_unload)}
            {info.after_unload && info.before_load?.device !== info.after_unload.device && <> ({info.after_unload.device})</>}
          </>}
        </span>
      )}
    </section>
  );
}
