import React, { useState, useEffect, useRef } from 'react';
import './App.css';
import CharacterPanel from './components/CharacterPanel';
import WorldPanel from './components/WorldPanel';
import DirectorChoiceModal from './components/DirectorChoiceModal';
import ActChoiceModal from './components/ActChoiceModal';
import SceneChoiceModal from './components/SceneChoiceModal';
import DirectorChairModal from './components/DirectorChairModal';
import ExplorerModal from './components/ExplorerModal';
import TabPanel from './components/TabPanel';
import './components/TabPanel.css';
import config from './config';
import OFF from './features';

// Where the play stands, as far as the server has said. The engine answers a command when it has
// taken it, so what was asked for and what has been taken are told apart.
const PHASES = {
  none: 'No play loaded',
  loading: 'Loading the play…',
  ready: 'Loaded. Run or Step starts it once the first act is planned',
  found: 'A play is loaded. Run or Pause takes it up',
  runAsked: 'Run asked for; the engine is still busy',
  running: 'Running',
  stepAsked: 'Step asked for; the engine is still busy',
  stepping: 'Playing one step',
  pauseAsked: 'Pause asked for; the engine is still busy',
  paused: 'Paused (a beat already begun is played out)',
  actOver: 'The act is over. Run plays the next',
  ended: 'End of the episode',
  stopped: 'The play has stopped',
};
const HAS_NO_PLAY = ['none', 'loading'];
const CANNOT_GO_ON = ['none', 'loading', 'runAsked', 'running', 'ended', 'stopped'];

// The engine's own lines (not the play's) that say where the play stands: Context.run_integrated_narrative
const ENGINE_LINES = [
  [/-----\s*act \d+ is over: paused\s*-----/, 'actOver'],
  [/-----\s*end of episode\s*-----/, 'ended'],
  [/-----\s*narrative stopped:/, 'stopped'],
];

const CHOICES = ['act_choice', 'scene_choice', 'goal_choice', 'task_choice', 'action_choice'];
const CHOICE_WAIT = 600 * 1000;   // the engine waits this long for a choice, then goes on without it

const ALL_ENGINE = { act: false, scene: false, goal: {}, task: {}, action: {} };   // true: chosen here

const pictureUrl = (image) => image ? `data:image/jpeg;base64,${image}` : null;

function App() {
  const [connected, setConnected] = useState(false);
  const [appMode, setAppMode] = useState('simulation');   // or 'replay' (src/sim/replay.py serves this page too)
  const appModeRef = useRef('simulation');
  const [phase, setPhase] = useState('none');
  const [notice, setNotice] = useState(null);   // what went wrong, until it is dismissed
  const [characters, setCharacters] = useState({});
  const [worldState, setWorldState] = useState({});
  const [logText, setLogText] = useState('');
  const [plan, setPlan] = useState(null);   // the plan of the performance, for the Director's Chair
  const [book, setBook] = useState(null);   // the book of the performance: {html, pdf} or {error}, or {making: true}
  const [plays, setPlays] = useState([]);
  const [showPlayDialog, setShowPlayDialog] = useState(false);
  const [selectedPlay, setSelectedPlay] = useState('');
  const [currentPlay, setCurrentPlay] = useState(null);
  const pendingPlay = useRef(null);
  const [choiceRequest, setChoiceRequest] = useState(null);
  const [showDirectorChair, setShowDirectorChair] = useState(false);
  const [manual, setManual] = useState(ALL_ENGINE);   // which choices are made here
  const [activeName, setActiveName] = useState(null);
  const [explorer, setExplorer] = useState(null);   // {name, tab}
  const [speechEnabled, setSpeechEnabled] = useState(true);
  const speechEnabledRef = useRef(true);
  const websocket = useRef(null);
  const initialized = useRef(false);
  const outbox = useRef([]);
  const sending = useRef(false);
  const logRef = useRef(null);
  const logAtBottom = useRef(true);
  const refreshing = useRef(false);   // the engine has been asked for its characters and has not answered

  const replay = appMode === 'replay';

  // ------------------------------------------------------------------ to the server
  const send = async (message) => {
    outbox.current.push(JSON.stringify(message));
    if (sending.current) return;
    sending.current = true;
    try {
      while (outbox.current.length > 0) {
        if (websocket.current?.readyState !== WebSocket.OPEN) {
          outbox.current = [];
          setNotice('Not connected to the server: the command was not sent. Reload the page once the server is up.');
          return;
        }
        websocket.current.send(outbox.current.shift());
        await new Promise(resolve => setTimeout(resolve, 50));
      }
    } finally {
      sending.current = false;
    }
  };

  const sendCommand = (action, payload = {}) => send({ type: 'command', action, ...payload });

  // what is looked at is recorded with the play, so that a replay shows the same
  const sendReplayEvent = (action, arg) => send({ type: 'replay_event', action, arg, timestamp: Date.now() });

  // ------------------------------------------------------------------ from the server
  const addToLog = (text) => setLogText(prev => prev ? `${prev} \n${text}` : text);

  const updateCharacter = (name, data) => setCharacters(prev => {
    const { image, ...rest } = data;
    // an update without a picture, or without the explorer's data, keeps what was there
    return { ...prev, [name]: { ...prev[name], ...rest, ...(image ? { image: pictureUrl(image) } : {}) } };
  });

  const clearPlay = () => {
    setCharacters({});
    setActiveName(null);
    setExplorer(null);
    setWorldState({});
    setLogText('');
    setChoiceRequest(null);
    setPlan(null);
    setBook(null);
    setManual(ALL_ENGINE);
  };

  const handleAck = (command) => {
    // A recording holds the acknowledgements of the night it was made: in a replay only the answer
    // to our own load counts, and the replay server's state_update says where it stands.
    const inReplay = appModeRef.current === 'replay';
    if (inReplay && !(command === 'load_play' && pendingPlay.current)) return;
    switch (command) {
      case 'load_play':
        // It arrives when the new play's world exists and before its characters are sent: what the
        // previous play left on screen goes now
        clearPlay();
        setCurrentPlay(pendingPlay.current);
        pendingPlay.current = null;
        setPhase(inReplay ? 'paused' : 'ready');
        break;
      case 'run':
        setPhase('running');
        break;
      case 'step':
        setPhase('stepping');
        break;
      case 'pause':
        setPhase(prev => ['none', 'actOver', 'ended', 'stopped'].includes(prev) ? prev : 'paused');
        break;
      default:
    }
  };

  const handleStates = (states) => {   // the answer to Refresh
    refreshing.current = false;
    const chosen = { act: false, scene: false, goal: {}, task: {}, action: {} };
    Object.entries(states).forEach(([name, state]) => {
      updateCharacter(name, state);
      const autonomy = state.explorer_state?.debug?.autonomy || {};
      if (autonomy.act === false) chosen.act = true;
      if (autonomy.scene === false) chosen.scene = true;
      ['goal', 'task', 'action'].forEach(level => { if (autonomy[level] === false) chosen[level][name] = true; });
    });
    setManual(chosen);
    setPhase(prev => prev === 'none' ? 'found' : prev);
  };

  const handleReplayEvent = ({ action, arg }) => {
    if (action === 'setShowPlayDialog') setShowPlayDialog(arg.show);
    else if (action === 'setActiveTab') setActiveName(arg.characterName);
    else if (action === 'setShowExplorer') setExplorer(arg.show ? { name: arg.characterName, tab: 'core' } : null);
    else if (action === 'setExplorerTab') setExplorer({ name: arg.characterName, tab: arg.tabName });
  };

  const speak = (data) => {
    if (!speechEnabledRef.current || !data.audio) return;
    const done = () => sendCommand('speech_complete');
    const audio = new Audio(`data:audio/${data.audio_format || 'mp3'};base64,${data.audio}`);
    audio.onended = done;
    audio.onerror = done;
    audio.play().catch(done);
  };

  const handleMessage = (data) => {
    if (CHOICES.includes(data.text)) {
      if (appModeRef.current !== 'replay') {
        setChoiceRequest({ ...data, choice_type: data.text.split('_')[0], asked: Date.now() });
      }
      return;
    }
    switch (data.type) {
      case 'mode_update':
        appModeRef.current = data.mode;
        setAppMode(data.mode);
        break;
      case 'play_list':
        setPlays(data.plays);
        setShowPlayDialog(true);
        break;
      case 'command_ack':
        handleAck(data.command);
        break;
      case 'character_update':
        updateCharacter(data.name, data.data);
        break;
      case 'character_details':
        setCharacters(prev => ({ ...prev, [data.name]: { name: data.name, ...prev[data.name], explorer_state: data.details } }));
        break;
      case 'character_states':
        handleStates(data.states);
        break;
      case 'world_update':
        setWorldState(prev => ({ ...data.data, image: data.data.image || prev.image }));
        break;
      case 'show_update': {
        addToLog(data.text);
        const line = appModeRef.current !== 'replay' && ENGINE_LINES.find(([words]) => words.test(data.text || ''));
        if (line) setPhase(line[1]);
        break;
      }
      case 'plan':
        setPlan(data.plan);
        break;
      case 'book':
        setBook(data);
        break;
      case 'chat_response':
        setCharacters(prev => {
          const was = prev[data.char_name] || { name: data.char_name };
          return { ...prev, [data.char_name]: { ...was, chat: [...(was.chat || []), `${data.char_name}: ${data.text}`] } };
        });
        break;
      case 'speak':
        speak(data);
        break;
      case 'speech_toggle':
        speechEnabledRef.current = data.enabled;
        setSpeechEnabled(data.enabled);
        break;
      case 'play_error':   // the play did not load, or its narrative has ended in an error
        setNotice(data.error);
        pendingPlay.current = null;
        setPhase(prev => HAS_NO_PLAY.includes(prev) ? 'none' : 'stopped');
        break;
      case 'error':
        // with no play loaded the engine fails on the question: that is the answer
        setNotice(refreshing.current && phase === 'none' ? 'The engine has no play loaded.' : data.error || data.message);
        refreshing.current = false;
        setBook(prev => prev?.making ? null : prev);
        if (/engine exited/.test(data.error || '')) setPhase('stopped');
        break;
      case 'replay_event':
        handleReplayEvent(data);
        break;
      case 'state_update':   // from the replay server
        setPhase(prev => HAS_NO_PLAY.includes(prev) ? prev : data.can_accept_commands ? 'paused' : 'running');
        break;
      default:   // inject, heartbeat_response, speech_timeout: nothing to show
    }
  };

  // the socket is opened once and lives longer than any one render
  const handleMessageRef = useRef(handleMessage);
  handleMessageRef.current = handleMessage;

  useEffect(() => {
    if (initialized.current) return;
    initialized.current = true;

    async function connect() {
      try {
        const response = await fetch(`${config.httpUrl}/api/session/new`);
        const { session_id } = await response.json();
        const socket = new WebSocket(`${config.wsProtocol}://${config.wsHost}/ws/${session_id}`);
        websocket.current = socket;
        socket.onopen = () => setConnected(true);
        socket.onmessage = (event) => handleMessageRef.current(JSON.parse(event.data));
        socket.onclose = () => {
          setConnected(false);
          setNotice('The connection to the server is lost. Once it is up, reload the page; Refresh then brings back a play still loaded.');
        };
      } catch (error) {
        setNotice(`No server answers at ${config.httpUrl}. Start it, then reload the page.`);
      }
    }
    connect();
  }, []);

  // The log follows new lines only while it is scrolled to the bottom: scrolled back to read, it stays put
  const onLogScroll = () => {
    const el = logRef.current;
    if (el) logAtBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  };
  useEffect(() => {
    if (logRef.current && logAtBottom.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [logText]);

  // a choice not made in time is made by the engine: the question is taken down
  useEffect(() => {
    if (!choiceRequest) return undefined;
    const timer = setTimeout(() => setChoiceRequest(null), Math.max(0, choiceRequest.asked + CHOICE_WAIT - Date.now()));
    return () => clearTimeout(timer);
  }, [choiceRequest]);

  // ------------------------------------------------------------------ what the buttons do
  const handleRun = () => { setPhase('runAsked'); sendCommand('run'); };
  const handleStep = () => { setPhase('stepAsked'); sendReplayEvent('step', 'simulation'); sendCommand('step'); };
  const handlePause = () => {
    if (!['actOver', 'ended', 'stopped'].includes(phase)) setPhase('pauseAsked');
    sendCommand('pause');
  };
  const handleRefresh = () => { refreshing.current = true; sendCommand('get_character_states'); sendCommand('get_plan'); };
  const handleBook = () => { setBook({ making: true }); sendCommand('make_book'); };
  const handlePlays = () => { sendReplayEvent('initialize', 'simulation'); sendCommand('initialize'); };

  const closePlayDialog = () => {
    setShowPlayDialog(false);
    sendReplayEvent('setShowPlayDialog', { show: false });
  };
  const handleLoad = () => {
    pendingPlay.current = selectedPlay;
    setPhase('loading');
    sendCommand('load_play', { play: selectedPlay });
    closePlayDialog();
  };

  const handleTab = (name) => {
    setActiveName(name);
    sendReplayEvent('setActiveTab', { panelId: 'characterTabs', characterName: name });
  };
  const askDetails = (name) => sendCommand('get_character_details', { name });
  const openExplorer = (name) => {
    setExplorer({ name, tab: 'core' });
    sendReplayEvent('setShowExplorer', { characterName: name, show: true });
    askDetails(name);
  };
  const closeExplorer = () => {
    sendReplayEvent('setShowExplorer', { characterName: explorer.name, show: false });
    setExplorer(null);
  };
  const chooseExplorerTab = (tab) => {
    setExplorer({ ...explorer, tab });
    sendReplayEvent('setExplorerTab', { characterName: explorer.name, tabName: tab });
  };
  const handleChat = (name, text) => {
    setCharacters(prev => ({ ...prev, [name]: { ...prev[name], chat: [...(prev[name].chat || []), `You: ${text}`] } }));
    sendCommand('inject', { target: name, text });
  };

  const saveManual = (chosen) => {
    setManual(chosen);
    const autonomy = {};
    cast.forEach(({ name }) => {
      autonomy[name] = { act: !chosen.act, scene: !chosen.scene,
                         goal: !chosen.goal[name], task: !chosen.task[name], action: !chosen.action[name] };
    });
    sendCommand('set_autonomy', { autonomy });
  };

  // `changed`: the act or scene as rewritten, or a goal, task or action of the user's own. Without
  // it the answer only names what was picked, and the engine goes on with its own.
  const handleChoice = (choiceId, changed = null) => {
    const response = { character_name: choiceRequest.character_name, selected_id: choiceId };
    if (changed && choiceRequest.choice_type === 'act') response.updated_act = changed;
    else if (changed && choiceRequest.choice_type === 'scene') response.updated_scene = changed;
    else if (changed) response.custom_data = { mode: '', action: '', target: '', reason: '', duration: 1, ...changed };
    sendCommand('choice_response', response);
    setChoiceRequest(null);
  };

  // ------------------------------------------------------------------ the page
  const cast = Object.values(characters).filter(c => c && c.name);
  const active = cast.find(c => c.name === activeName) || cast[0];
  const noPlay = !connected || HAS_NO_PLAY.includes(phase);
  const cannotGoOn = !connected || CANNOT_GO_ON.includes(phase);
  const onlyLive = replay ? 'Not in a replay' : undefined;

  return (
    <div className="app-container">
      <div className="character-panels">
        <TabPanel names={cast.map(c => c.name)} active={active?.name} onSelect={handleTab}>
          {active && <CharacterPanel key={active.name} character={active} onExplore={() => openExplorer(active.name)} />}
        </TabPanel>
      </div>

      <div className="center-panel">
        <div className="world-container">
          {notice && (
            <div className="notice" role="alert">
              <span>{notice}</span>
              <button onClick={() => setNotice(null)} aria-label="Dismiss">×</button>
            </div>
          )}
          <div className="world-header">
            <div className="world-panel"><WorldPanel worldState={worldState} /></div>
            <div className="world-description">{(worldState.show || '').trim()}</div>
          </div>
          <div className="log-area" ref={logRef} onScroll={onLogScroll}>{logText}</div>
        </div>
      </div>

      <div className="control-panel">
        <div className="control-buttons">
          <button className="control-button" onClick={handlePlays} disabled={!connected}
            title={replay ? 'Choose a recording' : 'Choose a play to load'}>{replay ? 'Recordings' : 'Plays'}</button>
          <button className="control-button" onClick={handleRun} disabled={cannotGoOn}>Run</button>
          <button className="control-button" onClick={handleStep} disabled={cannotGoOn}
            title={replay ? 'Show the next line' : 'Play one beat, or the set-up of a scene and its first beat'}>Step</button>
          <button className="control-button" onClick={handlePause} disabled={noPlay}>Pause</button>
          <button className="control-button" onClick={handleRefresh} disabled={!connected || replay || phase === 'loading'}
            title={onlyLive || 'Ask the engine again for its characters and plan, as after reloading this page'}>Refresh</button>
          <button className="control-button" onClick={() => sendCommand('showMap')} disabled={noPlay || replay}
            title={onlyLive || 'Opens a window with the map on the computer the engine runs on'}>Show Map</button>
          <button className="control-button" onClick={handleBook} disabled={!connected || replay || book?.making}
            title={onlyLive || 'Make a small book of the performance so far: the text as played, with its pictures'}>
            {book?.making ? 'Making…' : 'Make Book'}
          </button>
          <button className="control-button" onClick={() => sendCommand('toggle_speech')} disabled={!connected}
            title="Spoken lines, where the server has a voice key">{speechEnabled ? 'Voice On' : 'Voice Off'}</button>
          <button className="control-button" onClick={() => sendCommand('load_known_actors')}
            disabled={noPlay || replay || !!OFF.knownActors} title={OFF.knownActors}>Load Memories</button>
          <button className="control-button" onClick={() => sendCommand('save_known_actors')}
            disabled={noPlay || replay || !!OFF.knownActors} title={OFF.knownActors}>Save Memories</button>
        </div>
        <div className="status-area">
          {currentPlay && <div>{replay ? 'Recording' : 'Play'}: {currentPlay}</div>}
          <div>{connected ? PHASES[phase] : 'Not connected'}</div>
        </div>
        {book && !book.making && (
          <div className="book-note">
            {book.error ? <div>Book: {book.error}</div> : <>
              <div>Book of {book.run} ({book.scenes} scenes, {book.pictures} pictures):</div>
              {book.pdf && <div className="book-path">{book.pdf}</div>}
              <div className="book-path">{book.html}</div>
            </>}
          </div>
        )}
        <button className="director-chair-button" onClick={() => setShowDirectorChair(true)}
          disabled={!connected || cast.length === 0}>Director's Chair</button>
      </div>

      {showPlayDialog && (
        <div className="dialog">
          <h3>{replay ? 'Choose a recording' : 'Choose a play'}</h3>
          {plays.length === 0 && <p>{replay ? 'There are no recordings in src/plays/replays.' : 'No plays were found.'}</p>}
          <select value={selectedPlay} onChange={(e) => { setSelectedPlay(e.target.value); sendReplayEvent('select_play', e.target.value); }}>
            <option value="" disabled>Select…</option>
            {plays.map(play => <option key={play} value={play}>{play}</option>)}
          </select>
          {cast.length > 0 && !replay && <p className="dialog-warning">Loading ends the play now on stage.</p>}
          <div>
            <button onClick={handleLoad} disabled={!selectedPlay}>Load</button>
            <button onClick={closePlayDialog}>Cancel</button>
          </div>
        </div>
      )}

      {explorer && characters[explorer.name] && (
        <ExplorerModal character={characters[explorer.name]} tab={explorer.tab} replay={replay}
          onTab={chooseExplorerTab} onRefresh={() => askDetails(explorer.name)} onChat={handleChat} onClose={closeExplorer} />
      )}

      {showDirectorChair && (
        <DirectorChairModal names={cast.map(c => c.name)} plan={plan} manual={manual} replay={replay}
          onSave={saveManual} onRefreshPlan={() => sendCommand('get_plan')} onClose={() => setShowDirectorChair(false)} />
      )}

      {choiceRequest?.choice_type === 'act' && (
        <ActChoiceModal key={choiceRequest.asked} request={choiceRequest} onChoice={handleChoice} />
      )}
      {choiceRequest?.choice_type === 'scene' && (
        <SceneChoiceModal key={choiceRequest.asked} request={choiceRequest} names={cast.map(c => c.name)} onChoice={handleChoice} />
      )}
      {['goal', 'task', 'action'].includes(choiceRequest?.choice_type) && (
        <DirectorChoiceModal key={choiceRequest.asked} request={choiceRequest} onChoice={handleChoice} />
      )}
    </div>
  );
}

export default App;
