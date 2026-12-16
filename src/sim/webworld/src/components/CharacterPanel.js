import React, { useState } from 'react';
import CharacterNarrative from './CharacterNarrative';
import './CharacterPanel.css';

const heading = (kind, at) => at?.number ? `${kind} ${at.number}: ${at.title}` : `${kind}: none yet`;

function CharacterPanel({ character, onExplore }) {
  const [showNarrative, setShowNarrative] = useState(false);
  const { current_act: act, current_scene: scene, tasks = [] } = character;

  return (
    <div className="character-panel">
      <div
        className="character-image-container"
        onMouseEnter={() => setShowNarrative(true)}
        onMouseLeave={() => setShowNarrative(false)}
      >
        <div className="name-column">
          <div className="character-name">{character.name}</div>
          {character.signals && <div className="character-signals">{character.signals}</div>}
        </div>
        {character.image
          ? <img src={character.image} alt={character.name} className="character-image" />
          : <div className="character-image" />}
        {showNarrative && character.narrative && <CharacterNarrative narrative={character.narrative} />}
      </div>

      <div className="middle-section">
        <div className="section-container"><div className="tasks-area">{heading('Act', act)}</div></div>
        <div className="section-container">
          <div className="tasks-area">{heading('Scene', scene)}{scene?.number && scene.location ? `, at ${scene.location}` : ''}</div>
        </div>
        {tasks.map((task, i) => <div key={i} className="section-container"><div className="tasks-area">{task}</div></div>)}
        <div className="section-container"><div className="history-area">{character.history}</div></div>
      </div>

      <div className="thoughts-area"><div className="thoughts-content">{character.thoughts}</div></div>

      <button className="explore-button" onClick={onExplore}>Explore Character State</button>
    </div>
  );
}

export default CharacterPanel;
