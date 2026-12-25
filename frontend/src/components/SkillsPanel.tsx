import { useEffect, useState } from 'react';
import { api } from '../api/client';
import type { HookEvent, HookRecord, SkillRecord } from '../types';

const HOOK_EVENTS: Array<{ value: HookEvent; label: string }> = [
  { value: 'pre_prompt', label: 'pre_prompt — output appended to system context' },
  { value: 'post_response', label: 'post_response — output appended to the reply' },
  { value: 'tool_before', label: 'tool_before — non-zero exit blocks the tool call' },
  { value: 'tool_after', label: 'tool_after — output appended to the tool result' },
];

export function SkillsPanel({
  skills,
  onSkillsChanged,
  selectedSkills,
  onToggleSkill,
}: {
  skills: SkillRecord[];
  onSkillsChanged: () => Promise<void> | void;
  selectedSkills: string[];
  onToggleSkill: (id: string) => void;
}) {
  const [hooks, setHooks] = useState<HookRecord[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [skillName, setSkillName] = useState('');
  const [skillDescription, setSkillDescription] = useState('');
  const [skillContent, setSkillContent] = useState('');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [hookName, setHookName] = useState('');
  const [hookEvent, setHookEvent] = useState<HookEvent>('pre_prompt');
  const [hookCommand, setHookCommand] = useState('');
  const [busy, setBusy] = useState(false);

  const loadHooks = async () => {
    try {
      setHooks(await api.hooks.list());
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load hooks');
    }
  };

  useEffect(() => {
    void loadHooks();
  }, []);

  const resetSkillForm = () => {
    setSkillName('');
    setSkillDescription('');
    setSkillContent('');
    setEditingId(null);
  };

  const saveSkill = async () => {
    if (!skillName.trim() || !skillContent.trim()) {
      setError('Skill name and content are required');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await api.skills.save({
        id: editingId ?? undefined,
        name: skillName.trim(),
        description: skillDescription.trim(),
        content: skillContent,
      });
      resetSkillForm();
      await onSkillsChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Save skill failed');
    } finally {
      setBusy(false);
    }
  };

  const editSkill = (skill: SkillRecord) => {
    setEditingId(skill.id);
    setSkillName(skill.name);
    setSkillDescription(skill.description || '');
    setSkillContent(skill.content);
  };

  const deleteSkill = async (skill: SkillRecord) => {
    if (!window.confirm(`Delete skill "${skill.name}"?`)) return;
    setBusy(true);
    setError(null);
    try {
      await api.skills.remove(skill.id);
      if (editingId === skill.id) resetSkillForm();
      await onSkillsChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete skill failed');
    } finally {
      setBusy(false);
    }
  };

  const createHook = async () => {
    if (!hookCommand.trim()) {
      setError('Hook command is required');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await api.hooks.create({
        name: hookName.trim() || hookEvent,
        event: hookEvent,
        command: hookCommand.trim(),
        enabled: true,
      });
      setHookName('');
      setHookCommand('');
      await loadHooks();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Create hook failed');
    } finally {
      setBusy(false);
    }
  };

  const toggleHook = async (hook: HookRecord) => {
    try {
      await api.hooks.update(hook.id, { enabled: !hook.enabled });
      await loadHooks();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Update hook failed');
    }
  };

  const deleteHook = async (hook: HookRecord) => {
    if (!window.confirm(`Delete hook "${hook.name}"?`)) return;
    try {
      await api.hooks.remove(hook.id);
      await loadHooks();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete hook failed');
    }
  };

  return (
    <div className="skills-panel">
      <h2>Skills &amp; Hooks</h2>
      <div className="adapter-hint">
        <strong>Skills</strong> are markdown instruction packs injected into the model&apos;s system prompt when
        toggled on in the chat composer. <strong>Hooks</strong> are local shell commands run on chat events,
        receiving a JSON payload on stdin and printing text on stdout.
      </div>

      <section className="config-section">
        <h3>Skills</h3>
        <table className="adapter-table">
          <thead>
            <tr>
              <th>Use in chat</th>
              <th>Name</th>
              <th>Description</th>
              <th>Id</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {skills.map(skill => (
              <tr key={skill.id}>
                <td>
                  <input
                    type="checkbox"
                    checked={selectedSkills.includes(skill.id)}
                    onChange={() => onToggleSkill(skill.id)}
                  />
                </td>
                <td>{skill.name}</td>
                <td>{skill.description}</td>
                <td>{skill.id}</td>
                <td className="adapter-actions">
                  <button type="button" onClick={() => editSkill(skill)}>Edit</button>
                  <button type="button" className="danger" onClick={() => void deleteSkill(skill)} disabled={busy}>Delete</button>
                </td>
              </tr>
            ))}
            {skills.length === 0 && (
              <tr><td colSpan={5} className="muted">No skills yet.</td></tr>
            )}
          </tbody>
        </table>

        <h4>{editingId ? `Edit skill: ${editingId}` : 'New skill'}</h4>
        <div className="config-row">
          <label>Name</label>
          <input value={skillName} onChange={e => setSkillName(e.target.value)} placeholder="e.g. Code Review" />
        </div>
        <div className="config-row">
          <label>Description</label>
          <input value={skillDescription} onChange={e => setSkillDescription(e.target.value)} placeholder="Short trigger description" />
        </div>
        <div className="config-row">
          <label>Instructions (markdown)</label>
          <textarea
            value={skillContent}
            onChange={e => setSkillContent(e.target.value)}
            rows={8}
            placeholder="Steps, rules, and output format the model should follow."
          />
        </div>
        <div className="adapter-actions">
          <button type="button" className="primary" onClick={() => void saveSkill()} disabled={busy}>
            {editingId ? 'Save skill' : 'Create skill'}
          </button>
          {editingId && <button type="button" onClick={resetSkillForm}>Cancel</button>}
        </div>
      </section>

      <section className="config-section">
        <h3>Hooks</h3>
        <table className="adapter-table">
          <thead>
            <tr>
              <th>Enabled</th>
              <th>Name</th>
              <th>Event</th>
              <th>Command</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {hooks.map(hook => (
              <tr key={hook.id}>
                <td>
                  <input type="checkbox" checked={hook.enabled} onChange={() => void toggleHook(hook)} />
                </td>
                <td>{hook.name}</td>
                <td>{hook.event}</td>
                <td className="adapter-path">{hook.command}</td>
                <td className="adapter-actions">
                  <button type="button" className="danger" onClick={() => void deleteHook(hook)}>Delete</button>
                </td>
              </tr>
            ))}
            {hooks.length === 0 && (
              <tr><td colSpan={5} className="muted">No hooks configured.</td></tr>
            )}
          </tbody>
        </table>

        <h4>Add hook</h4>
        <div className="config-row">
          <label>Name</label>
          <input value={hookName} onChange={e => setHookName(e.target.value)} placeholder="Optional label" />
        </div>
        <div className="config-row">
          <label>Event</label>
          <select value={hookEvent} onChange={e => setHookEvent(e.target.value as HookEvent)}>
            {HOOK_EVENTS.map(item => <option key={item.value} value={item.value}>{item.label}</option>)}
          </select>
        </div>
        <div className="config-row">
          <label>Command</label>
          <input
            value={hookCommand}
            onChange={e => setHookCommand(e.target.value)}
            placeholder="Shell command; reads JSON on stdin, writes text on stdout"
          />
        </div>
        <button type="button" className="primary" onClick={() => void createHook()} disabled={busy}>Add hook</button>
      </section>

      {error && <div className="error">Error: {error}</div>}
    </div>
  );
}
