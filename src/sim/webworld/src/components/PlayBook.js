import React, { useState } from 'react';

const words = (key) => { const s = key.replace(/_/g, ' '); return s.charAt(0).toUpperCase() + s.slice(1); };
const empty = (v) => v === null || v === undefined || v === '' || (typeof v === 'object' && Object.keys(v).length === 0);
const simple = (v) => typeof v !== 'object';
const said = (v) => (v === true ? 'yes' : v === false ? 'no' : String(v));
const shown = (book) => Object.entries(book).filter(([key, v]) => !key.startsWith('_') && !empty(v));

/** Any part of a play book, whatever its form: a line, a list, or named parts inside one another. */
function Part({ value }) {
  if (simple(value)) return <>{said(value)}</>;
  if (Array.isArray(value)) {
    if (value.every(simple) && value.join('').length < 60) return <>{value.map(said).join(', ')}</>;
    return value.every(simple)
      ? <ul className="plan-list">{value.map((v, i) => <li key={i}>{said(v)}</li>)}</ul>
      : <>{value.map((v, i) => <div key={i} className="plan-scene"><Part value={v} /></div>)}</>;
  }
  const { id, title, ...rest } = value;   // what names a part heads it
  const head = [id, title].filter(v => !empty(v) && simple(v)).join('. ');
  return (
    <>
      {head && <div className="plan-scene-title"><span>{head}</span></div>}
      {shown(head ? rest : value).map(([key, v]) => (
        <div key={key} className={simple(v) || Array.isArray(v) ? 'plan-field' : 'plan-field book-inner'}>
          <span className="plan-label">{words(key)}</span>
          <div className="plan-value"><Part value={v} /></div>
        </div>
      ))}
    </>
  );
}

/** The play book this performance was planned from, as its planner wrote it (Opening.book); or one opened from a file. */
function PlayBook({ book }) {
  const [file, setFile] = useState(null);   // {name, content} or {name, error}
  const open = async (e) => {
    const chosen = e.target.files[0];
    e.target.value = '';
    if (!chosen) return;
    try {
      const content = JSON.parse(await chosen.text());
      if (simple(content) || content === null || Array.isArray(content)) throw new Error('it holds no named parts');
      setFile({ name: chosen.name, content });
    } catch (error) {
      setFile({ name: chosen.name, error: error.message });
    }
  };
  const content = file ? file.content : (book || {}).content;
  return (
    <div className="plan">
      <div className="book-source">
        <span>{file ? `From the file ${file.name}, not this performance` : empty(content) ? '' : `This performance's play book, by the ${book.by} planner`}</span>
        {file && <button onClick={() => setFile(null)}>Back to this performance</button>}
        <label className="book-open">Open a book file<input type="file" accept=".json,application/json" onChange={open} /></label>
      </div>
      {file && file.error && <div className="plan-empty">{file.name} could not be read as a play book: {file.error}</div>}
      {!file && empty(content) && (
        <div className="plan-empty">
          {book && book.by ? 'This performance has no play book: its acts are planned one at a time, and are under Plan.' : 'No play book yet: it is written when a play is loaded.'}
        </div>
      )}
      {!empty(content) && shown(content).map(([key, v]) => (
        <div key={key} className="plan-section">
          <h4>{words(key)}</h4>
          <div className={simple(v) ? 'plan-text' : undefined}><Part value={v} /></div>
        </div>
      ))}
    </div>
  );
}

export default PlayBook;
