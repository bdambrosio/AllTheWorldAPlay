import React, { useState } from 'react';
import './ExplorerModal.css';
import OFF from '../features';

const TABS = [['core', 'Core State'], ['memory', 'Memory'], ['social', 'Social'], ['cognitive', 'Cognitive'],
              ['signals', 'Signals'], ['debug', 'Debug'], ['chat', 'Chat']];

const SIGNALS = { chance: '✓ Opportunity', eased: '✓ Eased', given_up: '✗ Given up', threat: '⚠ Threat' };

function Decision({ decision }) {
  if (typeof decision !== 'object') return <div className="decision-item">{decision}</div>;
  return (
    <div className="decision-item">
      <div>{decision.decision}</div>
      {decision.choices?.map((choice, i) => (
        <div key={i} className={choice === decision.choice ? 'decision-taken' : 'decision-left'}>
          {choice === decision.choice ? '★ ' : '• '}{choice}
        </div>
      ))}
      {decision.choice && !decision.choices?.includes(decision.choice) && <div className="decision-taken">★ {decision.choice}</div>}
      {decision.drive_denied && <div className="decision-left">At the cost of: {decision.drive_denied}</div>}
      {decision.reason && <div className="decision-left">Reason: {decision.reason}</div>}
    </div>
  );
}

/** What a character is, wants and knows, as the engine last told it (Character.get_explorer_state). */
function ExplorerModal({ character, tab, replay, onTab, onRefresh, onChat, onClose }) {
  const [chatInput, setChatInput] = useState('');
  const explorerState = character.explorer_state;
  const activeTab = tab || 'core';
  const chatOff = replay ? 'Not in a replay' : OFF.chat;

  return (
    <div className="explorer-modal">
      <div className="modal-header">
        <h2>{character.name} State Explorer</h2>
        <div>
          <button onClick={onRefresh}>Refresh</button>
          <button onClick={onClose}>Close</button>
        </div>
      </div>

      <div className="tab-bar">
        {TABS.map(([key, label]) => (
          <button key={key} className={activeTab === key ? 'active' : ''} onClick={() => onTab(key)}
            disabled={key === 'chat' && !!chatOff} title={key === 'chat' && chatOff ? chatOff : undefined}>{label}</button>
        ))}
      </div>
      {!explorerState && <div>Asking the engine; while it is loading or planning this can take some minutes.</div>}

      <div className="modal-content">
        {activeTab === 'core' && explorerState && (
          <div className="core-state">
            <h4>Character Description</h4>
            <div className="character-description">
              {explorerState.character}
            </div>

            <h4>Current Task</h4>
            <div className="task-details">
              {explorerState.currentTask}
            </div>

            <h4>Focus</h4>
            <div className="task-details">
              {(() => {
                const f = explorerState.debug?.focus || {};
                const n = explorerState.debug?.narrative || {};
                return (
                  <>
                    <div>Scene: {n.scene?.number ? `${n.scene.number} ${n.scene.title || ''}${n.scene.location ? ' @ ' + n.scene.location : ''}` : 'None'}</div>
                    <div>Act: {n.act?.number ? `${n.act.number} ${n.act.title || ''}` : 'None'}</div>
                    <div>Goal: {f.goal ? `${f.goal.name} (progress ${f.goal.progress})` : 'None'}</div>
                    <div>Task: {f.task ? `${f.task.name} (progress ${f.task.progress}, ${f.task.acts_done} acts)` : 'None'}</div>
                    <div>Task stack: {f.task_stack?.length ? f.task_stack.join(' > ') : 'empty'}</div>
                    <div>Selected action: {f.action || 'None'}</div>
                  </>
                );
              })()}
            </div>

            {explorerState.pursuit?.length > 0 && <>
              <h4>What {character.name} is privately after</h4>
              <div className="action-details">
                {explorerState.pursuit.map(({ label, text }) => <div key={label} className="pursuit-line"><b>{label}:</b> {text}</div>)}
              </div>
            </>}

            <h4>Drives</h4>
            <div className="drives-list">
              {explorerState.drives?.map((drive, i) => (
                <div key={i} className="drive-item">
                  <div className="drive-text">{drive.text}</div>
                  <div className="drive-activation">
                    <div className="activation-bar" style={{width: `${drive.activation * 100}%`}}></div>
                    <span className="activation-value">{Math.round(drive.activation * 100)}%</span>
                  </div>
                </div>
              ))}
            </div>

            <h4>Character Decisions</h4>
            <div className="decisions-list">
              {explorerState.decisions?.length > 0 ? (
                explorerState.decisions.map((decision, i) => (
                  <Decision key={i} decision={decision} />
                ))
              ) : (
                <div className="no-decisions">No decisions made yet</div>
              )}
            </div>

            <h4>Emotional Stance</h4>
            <div className="action-details">{explorerState.emotional_stance || 'None'}</div>

            {explorerState.debug?.body && <>
              <h4>Body</h4>
              <div className="action-details">{explorerState.debug.body}</div>
            </>}

            <h4>Recent Perceptions</h4>
            <div className="perceptions-list">
              {explorerState.percepts?.map((percept, i) => (
                <div key={i} className="percept-item">
                  <div className="percept-header">
                    <span className="percept-mode">{percept.mode}</span>
                    <span className="percept-time">{new Date(percept.time).toLocaleString()}</span>
                  </div>
                  <div className="percept-content">{percept.text}</div>
                </div>
              ))}
            </div>

            <h4>Last Action</h4>
            <div className="action-details">
              <div>Action: {explorerState.lastAction?.mode ? `${explorerState.lastAction.mode}: ${explorerState.lastAction.action}` : 'None'}</div>
              <div>Reason: {explorerState.lastAction?.reason || 'None'}</div>
            </div>

            <h4>Recent Actions</h4>
            <div className="actions-list">
              {explorerState.actions?.map((action, i) => (
                <div key={i} className="action-item">{action}</div>
              ))}
            </div>
          </div>
        )}

        {activeTab === 'memory' && explorerState && (
          <div className="memory-state">
            <h4>Recent Memories</h4>
            <div className="memories-list">
              {explorerState.memories?.map((memory, i) => (
                <div key={i} className="memory-item">
                  <div className="memory-time">{new Date(memory.timestamp).toLocaleString()}</div>
                  <div className="memory-text">{memory.text}</div>
                </div>
              ))}
            </div>

            <h4>Narrative Summary</h4>
            <div className="narrative-summary">
              <h5>Recent Events</h5>
              <div className="narrative-section">{explorerState.narrative?.recent_events || 'No recent events'}</div>
              
              <h5>Ongoing Activities</h5>
              <div className="narrative-section">{explorerState.narrative?.ongoing_activities || 'No ongoing activities'}</div>
            </div>
          </div>
        )}

        {activeTab === 'debug' && explorerState && (
          <div className="debug-state">
            <h4>Recent LLM Calls{explorerState.debug?.llm_calls?.failed ? ` (${explorerState.debug.llm_calls.failed} failed)` : ''}</h4>
            <div className="llm-calls-list">
              {explorerState.debug?.llm_calls?.recent?.length ? (
                explorerState.debug.llm_calls.recent.map((call, i) => (
                  <div key={i} className="action-item" style={call.ok ? {} : {color: '#c0392b'}}>
                    <b>{call.at} {call.tag}</b> {call.secs}s {call.ok ? '' : 'FAILED'}
                    <div style={{whiteSpace: 'pre-wrap', fontSize: '0.85em'}}>{call.ok ? call.response : call.error}</div>
                  </div>
                ))
              ) : <div>No calls recorded</div>}
            </div>

            <h4>Lately, in the world</h4>
            <div className="action-details">
              {explorerState.debug?.recent_events?.length
                ? explorerState.debug.recent_events.map((event, i) => <div key={i}>{typeof event === 'string' ? event : JSON.stringify(event)}</div>)
                : 'nothing'}
            </div>

            <h4>Memory</h4>
            <div className="action-details">
              {(() => {
                const m = explorerState.debug?.memory_stats || {};
                return (
                  <>
                    <div>Concrete: {m.concrete ?? '?'} · Abstract: {m.abstract ?? '?'} · Information items: {m.information_items ?? '?'}</div>
                    <div>Last semantic clustering: {m.last_semantic_clustering || 'never'}</div>
                    {m.recent_abstractions?.map((a, i) => (
                      <div key={i} className="memory-item">[{a.type}, {a.instances}] {a.summary}</div>
                    ))}
                  </>
                );
              })()}
            </div>

            <h4>Autonomy · Location · Visible</h4>
            <div className="action-details">
              <div>Autonomy: {explorerState.debug?.autonomy ? Object.entries(explorerState.debug.autonomy).map(([k, v]) => `${k}=${v ? 'auto' : 'manual'}`).join(', ') : '?'}</div>
              <div>Location: {explorerState.debug?.location ? `(${explorerState.debug.location.x}, ${explorerState.debug.location.y})` : '?'}</div>
              <div>Visible characters: {explorerState.debug?.social?.visible?.join(', ') || 'none'}</div>
              <div>Central narrative: {explorerState.debug?.narrative?.central_narrative || 'None'}</div>
              <div>Goal history: {explorerState.debug?.focus?.goal_history?.join(', ') || 'none'}</div>
            </div>

            <h4>Current View</h4>
            <pre className="debug-view">{explorerState.debug?.look_percept || ''}</pre>

            <h4>Raw State</h4>
            <pre className="debug-view">
              {JSON.stringify(explorerState, null, 2)}
            </pre>
          </div>
        )}

        {activeTab === 'social' && explorerState && (
          <div className="social-state">
            <h4>Known Characters</h4>
            <div className="actors-list">
              {explorerState.social?.known_actors?.map((actor, i) => (
                <div key={i} className="actor-item">
                  <div className="actor-header">
                    <span className="actor-name">{actor.name}</span>
                    <span className="actor-relationship">{actor.relationship}</span>
                  </div>
                  {actor.dialog && (
                    <div className="dialog-section">
                      <div className="dialog-status">
                        Dialog Active: {actor.dialog.active ? 'Yes' : 'No'}
                      </div>
                      {actor.dialog.transcript && (
                        <div className="dialog-transcript">
                          {actor.dialog.transcript}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {activeTab === 'cognitive' && explorerState && (
          <div className="cognitive-state">
            <h4>Goals</h4>
            <div className="goals-list">
              {explorerState.cognitive?.goals?.map((goal, i) => (
                <div className="goal-item" key={goal.id || i}>
                  <div>{goal.focused ? '★ ' : ''}{goal.name}</div>
                  <div className="goal-description">{goal.description}</div>
                  <div className="goal-termination">Termination: {goal.termination}</div>
                  <div className="goal-conditions">Preconditions: {goal.preconditions}</div>
                  <div className="goal-progress">Progress: {goal.progress}</div>
                </div>
              ))}
            </div>

            <h4>Tasks</h4>
            <div className="tasks-list">
              {explorerState.cognitive?.tasks?.map((task, i) => (
                <div key={i} className="task-item">
                  <div className="task-name">{task.name}</div>
                  <div className="task-description">{task.description}</div>
                  <div className="task-reason">Reason: {task.reason}</div>
                  <div className="task-actors">Actors: {task.actors?.join(', ')}</div>
                  <div className="task-termination">Termination: {task.termination}</div>
                  <div className="task-progress">Progress: {task.progress} · Acts: {task.acts_done}{task.outcome ? ` · ${task.outcome}` : ''}</div>
                </div>
              ))}
            </div>

          </div>
        )}

        {activeTab === 'signals' && explorerState && (
          <div className="signals-state">
            <h4>Drive Signals</h4>
            <div className="signals-list">
              {explorerState.signals?.map((cluster, i) => (
                <div key={i} className="signal-cluster">
                  <div className="cluster-header">
                    <span className="cluster-type">
                      {SIGNALS[(cluster.type || '').toLowerCase()] || cluster.type || '?'}
                    </span>
                    <span className="cluster-metrics">
                      Strength: {cluster.score?.toFixed(2)}
                    </span>
                  </div>
                  <div className="cluster-text">{cluster.text}</div>
                  <div className="cluster-drive">
                    Drives: {Array.isArray(cluster.drives) ? cluster.drives.join(', ') : cluster.drive}
                  </div>
                  <div className="cluster-time">
                    Last seen: {new Date(cluster.last_seen).toLocaleString()}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {activeTab === 'chat' && !chatOff && (
          <div className="chat-interface">
            <textarea className="chat-output" value={(character.chat || []).join('\n')} readOnly
              placeholder="Answered outside the play: nobody in it hears, and nothing of it is kept." />
            <textarea className="chat-input" value={chatInput} onChange={(e) => setChatInput(e.target.value)}
              placeholder="Type your message…" />
            <button className="chat-send-button" disabled={!chatInput.trim()}
              onClick={() => { onChat(character.name, chatInput.trim()); setChatInput(''); }}>Send</button>
          </div>
        )}
      </div>
    </div>
  );
}

export default ExplorerModal; 