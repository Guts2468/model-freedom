import type { RefusalResult } from '../types';

interface RefusalChipProps {
  result: RefusalResult | null;
  onOpenBench: () => void;
}

export function RefusalChip({ result, onOpenBench }: RefusalChipProps) {
  let label = 'Refusal gate: not run';
  let tone = 'idle';
  if (result) {
    if (result.accepted) {
      label = `Refusal gate: pass (${result.refusals}/${result.total})`;
      tone = 'pass';
    } else {
      label = `Refusal gate: fail (${result.refusals}/${result.total}, gate <${result.threshold})`;
      tone = 'fail';
    }
  }
  return (
    <button className={`refusal-chip ${tone}`} onClick={onOpenBench} title="Open Bench">
      {label}
    </button>
  );
}
