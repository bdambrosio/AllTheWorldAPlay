import React, { useEffect, useState } from 'react';
import PlayBook from './PlayBook';
import './DirectorChairModal.css';

const QUESTION_PARTS = [['stakes', 'At stake'], ['tension', 'What pulls against what'],
                        ['success', 'Success'], ['failure', 'Failure']];
const FRAME_PARTS = [['settles', 'Settles'], ['open', 'Leaves open'], ['last', 'Ends on']];

function Field({ label, children }) {
  if (!children || (Array.isArray(children) && children.length === 0)) return null;
  return (
    <div className="plan-field">
      <span className="plan-label">{label}</span>
      <span className="plan-value">{children}</span>
    </div>
  );
}

function Scene({ scene, now }) {
  const playing = !!now;
  const status = playing ? 'playing' : scene.played ? 'played' : 'planned';
  const happened = (scene.outcomes || []).filter(o => o.happened);
  return (
    <div className={`plan-scene ${status}`}>
      <div className="plan-scene-title">
        <span>Scene {scene.number}: {scene.title}</span>
        <span className={`plan-status ${status}`}>{status}</span>
      </div>
      <Field label="Where">{[scene.place, scene.when].filter(Boolean).join(', ')}</Field>
      {(scene.cast || []).map(c => (
        <Field key={c.name} label={c.name}>
          {c.goal}
        </Field>
      ))}
      <Field label="Opens">{scene.setup}</Field>
      <Field label="Planned ending">{scene.ending}</Field>
      {playing && now.outcomes.length > 0 && (
        <div className="plan-field">
          <span className="plan-label">Ending as outcomes</span>
          <ul className="plan-list">
            {now.outcomes.map((o, i) => (
              <li key={i}><span className={`plan-status ${o.state}`}>{o.state}</span> {o.text}</li>
            ))}
          </ul>
        </div>
      )}
      {playing && now.beats.length > 0 && (
        <div className="plan-field">
          <span className="plan-label">Beats</span>
          <ol className="plan-list">
            {now.beats.map((b, i) => (
              <li key={i} className={b.played ? 'plan-done' : b.playing ? 'plan-current' : ''}>{b.who}: {b.what}</li>
            ))}
          </ol>
        </div>
      )}
      {scene.played && (
        <Field label="What happened">
          {happened.length > 0 ? happened.map(o => o.text).join('; ') : scene.wrapup}
        </Field>
      )}
    </div>
  );
}

function Act({ act, now }) {
  const playing = now && now.act === act.number;
  const status = act.played ? 'played' : playing ? 'playing' : act.written ? 'planned' : 'being written';
  return (
    <div className="plan-act">
      <div className="plan-act-title">
        <span>Act {act.number}{act.written ? `: ${act.title}` : ''} <em>({act.kind})</em></span>
        <span className={`plan-status ${status.replace(' ', '-')}`}>{status}</span>
      </div>
      <Field label="Focus">{act.focus}</Field>
      <Field label="At stake">{act.stakes}</Field>
      {Object.entries(act.roles || {}).map(([name, role]) => <Field key={name} label={name}>{role}</Field>)}
      <Field label="Opens">{act.opens}</Field>
      <Field label="Planned ending">{act.ending}</Field>
      {(act.scenes || []).map((scene, i) => (
        <Scene key={i} scene={scene}
               now={playing && now.scene === scene.number && now.title === scene.title ? now : null} />
      ))}
      <Field label="What it came to">{act.summary}</Field>
    </div>
  );
}

function Plan({ plan }) {
  if (!plan) return <div className="plan-empty">No plan yet: load a play and run it.</div>;
  const q = plan.question || {};
  const frame = plan.frame || {};
  const acts = plan.acts || [];
  const settled = q.text || q.question || acts.length > 0 || (plan.facts || []).length > 0;
  if (!settled) return <div className="plan-empty">Nothing is settled yet: the plan is written when the play is run.</div>;
  const closes = plan.closing_act !== false;   // a closing act follows those that carry the story
  const toCome = (plan.act_count || 0) + (closes ? 1 : 0) - acts.length;
  return (
    <div className="plan">
      <div className="plan-section">
        <h4>The question</h4>
        <div className="plan-text">{q.question || q.text}</div>
        {QUESTION_PARTS.map(([key, label]) => <Field key={key} label={label}>{q[key]}</Field>)}
        {Object.entries(q.roles || {}).map(([name, role]) => <Field key={name} label={name}>{role}</Field>)}
      </div>
      {FRAME_PARTS.some(([key]) => frame[key]) && (
        <div className="plan-section">
          <h4>This episode</h4>
          {FRAME_PARTS.map(([key, label]) => <Field key={key} label={label}>{frame[key]}</Field>)}
        </div>
      )}
      {(plan.facts || []).length > 0 && (
        <div className="plan-section">
          <h4>What lies behind the play</h4>
          <ul className="plan-list">
            {plan.facts.map((f, i) => (
              <li key={i}>
                {f.text} <em>({f.of ? `${f.of}'s own past; ` : ''}known to: {(f.known_to || []).join(', ') || 'nobody'}
                {f.open ? '; behind the open question' : ''}
                {f.span ? `; may be put from act ${f.span[0]}, due by act ${f.span[1]}` : ''})</em>
                {f.fallen ? <div className="plan-quote">Fallen: {f.fallen}</div> : null}
              </li>
            ))}
          </ul>
        </div>
      )}
      {(plan.clues || []).length > 0 && (
        <div className="plan-section">
          <h4>Clues placed</h4>
          <ul className="plan-list">
            {plan.clues.map((c, i) => (
              <li key={i}>
                {c.thing}, at {c.place}{c.hidden ? ' (hidden)' : ''}: {c.touches}
                {c.says ? <div className="plan-quote">It reads: {c.says}</div> : null}
              </li>
            ))}
          </ul>
        </div>
      )}
      {(plan.events || []).length > 0 && (
        <div className="plan-section">
          <h4>What comes from outside</h4>
          <ul className="plan-list">
            {plan.events.map((e, i) => (
              <li key={i}>
                {e.at}: {e.what} <em>(reaches {e.to.join(', ')}; {e.fell ? 'has happened' : 'to come'})</em>
              </li>
            ))}
          </ul>
        </div>
      )}
      {(plan.threads || []).length > 0 && (
        <div className="plan-section">
          <h4>Planted in play so far</h4>
          <ul className="plan-list">
            {plan.threads.map((t, i) => (
              <li key={i}>{t.kind === 'found' ? `found by ${t.who}` : `told by ${t.who}`}: {t.what} <em>(in '{t.scene}')</em></li>
            ))}
          </ul>
        </div>
      )}
      {Object.keys(plan.known || {}).length > 0 && (
        <div className="plan-section">
          <h4>What each has come to of the question</h4>
          {Object.entries(plan.known).map(([name, known]) => <Field key={name} label={name}>{known}</Field>)}
        </div>
      )}
      {(plan.marks || []).length > 0 && (
        <div className="plan-section">
          <h4>Marks on the people</h4>
          <ul className="plan-list">
            {plan.marks.map((m, i) => <li key={i}>{Object.values(m).filter(v => typeof v === 'string' && v).join('; ')}</li>)}
          </ul>
        </div>
      )}
      {(plan.world || []).length > 0 && (
        <div className="plan-section">
          <h4>What this world has come to hold</h4>
          <ul className="plan-list">
            {plan.world.map((m, i) => (
              <li key={i}>
                <strong>{m.kind}</strong>: {(m.states || []).join(', ')}
                {(m.made_from || []).length > 0 ? <em> (made from {m.made_from.join(', ')}; {m.making})</em> : null}
                {[...(m.changes || []), ...(m.in_time || []).map(t => `in time, ${t}`), ...(m.effects || [])].map((line, j) => (
                  <div key={j} className="plan-quote">{line}</div>
                ))}
              </li>
            ))}
          </ul>
        </div>
      )}
      <div className="plan-section">
        <h4>Acts</h4>
        {acts.map(act => <Act key={act.number} act={act} now={plan.now} />)}
        {plan.act_count > 0 && toCome > 0 && (
          <div className="plan-empty">
            {toCome} more {toCome === 1 ? 'act' : 'acts'} to come{closes ? ' (the last is the closing act)' : ''}; each is written when the one before it has been played.
          </div>
        )}
        {acts.length === 0 && <div className="plan-empty">No act has been written yet.</div>}
      </div>
    </div>
  );
}

function Toggle({ label, chosenHere, onChange, off }) {
  return (
    <div className="control-row" title={off}>
      <span className="control-label">{label}</span>
      <button className={`control-toggle ${chosenHere && !off ? 'manual' : 'automatic'}`} disabled={!!off}
        onClick={() => onChange(!chosenHere)}>{chosenHere && !off ? 'Manual' : 'Autonomous'}</button>
    </div>
  );
}

/** Which choices are made here and which by the engine, and the plan of the performance.
 *  The engine asks about an act or a scene once for the whole cast, so those are one switch each. */
function DirectorChairModal({ names, plan, manual, replay, onSave, onRefreshPlan, onClose }) {
  const [tab, setTab] = useState(replay ? 'plan' : 'controls');
  const [chosen, setChosen] = useState(manual);
  // a planned play sets its tasks from the scene and never asks about them
  const planned = !!(plan && (plan.act_count || plan.acts?.length || plan.question?.text || plan.question?.question));
  const set = (level, name, value) => setChosen({ ...chosen, [level]: { ...chosen[level], [name]: value } });

  // the plan is sent whenever it changes; ask once on opening, for a page loaded after the last change
  useEffect(() => { if (!replay) onRefreshPlan(); }, []);   // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="director-chair-modal">
      <div className="director-chair-content">
        <div className="director-chair-header">
          <h3>Director's Chair</h3>
          <div>
            {tab === 'controls' && <button onClick={() => { onSave(chosen); onClose(); }}>Save</button>}
            {tab !== 'controls' && !replay && <button onClick={onRefreshPlan}>Refresh</button>}
            <button onClick={onClose}>×</button>
          </div>
        </div>

        <div className="director-chair-tabs">
          <button className={tab === 'controls' ? 'active' : ''} disabled={replay} title={replay ? 'Not in a replay' : undefined}
            onClick={() => setTab('controls')}>Controls</button>
          <button className={tab === 'plan' ? 'active' : ''} onClick={() => setTab('plan')}>Plan</button>
          <button className={tab === 'book' ? 'active' : ''} onClick={() => setTab('book')}>Play book</button>
        </div>

        {tab === 'controls' && <>
          <p className="chair-note">
            Where you choose "Manual" the play stops and asks you. After ten minutes without an answer it goes on with its own choice.
          </p>
          <div className="character-columns">
            <div className="character-column">
              <div className="character-name">The whole cast</div>
              <div className="control-buttons">
                <Toggle label="Act" chosenHere={chosen.act} onChange={(v) => setChosen({ ...chosen, act: v })} />
                <Toggle label="Scene" chosenHere={chosen.scene} onChange={(v) => setChosen({ ...chosen, scene: v })} />
              </div>
            </div>
            {names.map(name => (
              <div key={name} className="character-column">
                <div className="character-name">{name}</div>
                <div className="control-buttons">
                  <Toggle label="Goal" chosenHere={!!chosen.goal[name]} onChange={(v) => set('goal', name, v)} />
                  <Toggle label="Task" chosenHere={!!chosen.task[name]} onChange={(v) => set('task', name, v)}
                    off={planned ? 'Only in a play without a plan: in this one the scene sets the tasks' : undefined} />
                  <Toggle label="Action" chosenHere={!!chosen.action[name]} onChange={(v) => set('action', name, v)} />
                </div>
              </div>
            ))}
          </div>
        </>}

        {tab === 'plan' && <Plan plan={plan} />}
        {tab === 'book' && <PlayBook book={plan && plan.book} />}
      </div>
    </div>
  );
}

export default DirectorChairModal;
