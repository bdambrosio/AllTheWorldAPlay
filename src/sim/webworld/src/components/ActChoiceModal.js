import React, { useState } from 'react';
import './DirectorChoiceModal.css';

const FIELDS = [['act_title', 'Act Title', 1], ['act_description', 'Description (shown, not played from)', 3],
                ['act_pre_state', 'How it opens', 3], ['act_post_state', 'Where it is planned to end', 3]];

/** The act as written, before it is played. Its goals and tension points are not offered: by now the
 *  scenes have been written from them and nothing reads them again. */
function ActChoiceModal({ request, onChoice }) {
  const [act, setAct] = useState(request.act_data);
  const [formError, setFormError] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!act.act_title?.trim()) setFormError('The act needs a title');
    else onChoice('updated', act);
  };

  return (
    <div className="director-modal">
      <div className="director-modal-content wide">
        <div className="director-modal-header">
          <h3>Act {act.act_number}: {act.act_title}</h3>
        </div>
        <form onSubmit={handleSubmit}>
          {formError && <div className="form-error">{formError}</div>}
          {FIELDS.map(([field, label, rows]) => (
            <div key={field} className="form-group">
              <label htmlFor={field}>{label}:</label>
              <textarea id={field} className={rows === 1 ? 'one-line' : ''} rows={rows} value={act[field] || ''}
                onChange={(e) => { setFormError(''); setAct({ ...act, [field]: e.target.value }); }} />
            </div>
          ))}
          <div className="form-section">
            <h4>Its scenes</h4>
            {(act.scenes || []).map((scene, i) => (
              <div key={i} className="scene-summary">
                <strong>{i + 1}. {scene.scene_title}</strong> <small>{[scene.location, scene.when].filter(Boolean).join(', ')}</small>
                <div>{scene.pre_narrative}</div>
              </div>
            ))}
            <small>To change a scene, set Scene to Manual in the Director's Chair: each is then put to you before it is played.</small>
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

export default ActChoiceModal;
