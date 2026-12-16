import React, { useState } from 'react';
import './DirectorChoiceModal.css';

const namesIn = (text) => text.split(',').map(name => name.trim()).filter(Boolean);

/** The next scene as written, before it is played. `names`: the cast, the only people a scene can have. */
function SceneChoiceModal({ request, names, onChoice }) {
  const [scene, setScene] = useState(request.scene_data);
  const [order, setOrder] = useState((request.scene_data.action_order || []).join(', '));
  const [formError, setFormError] = useState('');
  const people = scene.characters || {};
  const absent = names.filter(name => !people[name]);

  const set = (field, value) => { setFormError(''); setScene({ ...scene, [field]: value }); };
  const setGoal = (name, goal) => set('characters', { ...people, [name]: { ...people[name], goal } });

  const addCharacter = (name) => {
    set('characters', { ...people, [name]: { goal: '' } });
    setOrder([...namesIn(order), name].join(', '));   // who is not in the order is given nothing to do
  };
  const removeCharacter = (name) => {
    const { [name]: gone, ...rest } = people;
    set('characters', rest);
    setOrder(namesIn(order).filter(n => n !== name).join(', '));
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    const action_order = namesIn(order);
    const strangers = action_order.filter(name => !people[name]);
    const aimless = Object.keys(people).filter(name => !people[name].goal?.trim());
    if (!scene.scene_title?.trim()) setFormError('The scene needs a title');
    else if (!scene.location?.trim()) setFormError('The scene needs a place ("same" for where they are)');
    else if (Object.keys(people).length === 0) setFormError('The scene needs someone in it');
    else if (aimless.length) setFormError(`What is ${aimless.join(', ')} after in this scene?`);
    else if (strangers.length) setFormError(`Not in this scene: ${strangers.join(', ')}`);
    else onChoice('updated', { ...scene, action_order });
  };

  return (
    <div className="director-modal">
      <div className="director-modal-content wide">
        <div className="director-modal-header">
          <h3>Scene {scene.scene_number}: {scene.scene_title}</h3>
        </div>
        <form onSubmit={handleSubmit}>
          {formError && <div className="form-error">{formError}</div>}
          <div className="form-group">
            <label htmlFor="scene_title">Scene Title:</label>
            <input type="text" id="scene_title" value={scene.scene_title || ''} onChange={(e) => set('scene_title', e.target.value)} />
          </div>
          <div className="form-group">
            <label htmlFor="location">Place:</label>
            <input type="text" id="location" value={scene.location || ''} onChange={(e) => set('location', e.target.value)} />
          </div>
          <div className="form-group">
            <label htmlFor="when">Part of the day (morning, dusk, next morning…; "same" to go straight on):</label>
            <input type="text" id="when" value={scene.when || ''} onChange={(e) => set('when', e.target.value)} />
          </div>

          <div className="form-section">
            <h4>Who is in it, and what each is after</h4>
            {Object.entries(people).map(([name, entry]) => (
              <div key={name} className="character-goal">
                <div className="character-goal-header">
                  <h5>{name}</h5>
                  <button type="button" onClick={() => removeCharacter(name)} className="remove-button">Remove</button>
                </div>
                <div className="form-group">
                  <textarea rows={2} className="one-line" aria-label={`${name}'s goal`} value={entry?.goal || ''} onChange={(e) => setGoal(name, e.target.value)} />
                </div>
              </div>
            ))}
            {absent.length > 0 && (
              <div className="add-character">
                <select value="" aria-label="Add a character" onChange={(e) => addCharacter(e.target.value)}>
                  <option value="" disabled>Add a character…</option>
                  {absent.map(name => <option key={name} value={name}>{name}</option>)}
                </select>
              </div>
            )}
          </div>

          <div className="form-group">
            <label htmlFor="action_order">Order of turns (a name may come more than once):</label>
            <input type="text" id="action_order" value={order} onChange={(e) => { setFormError(''); setOrder(e.target.value); }} />
          </div>
          <div className="form-group">
            <label htmlFor="pre_narrative">How it opens:</label>
            <textarea id="pre_narrative" rows={3} value={scene.pre_narrative || ''} onChange={(e) => set('pre_narrative', e.target.value)} />
          </div>
          <div className="form-group">
            <label htmlFor="post_narrative">Where it is planned to end:</label>
            <textarea id="post_narrative" rows={3} value={scene.post_narrative || ''} onChange={(e) => set('post_narrative', e.target.value)} />
          </div>
          <div className="form-actions">
            <button type="button" onClick={() => onChoice('original')} className="cancel-button">Play as written</button>
            <button type="submit" className="add-button">Play with my changes</button>
          </div>
        </form>
      </div>
    </div>
  );
}

export default SceneChoiceModal;
