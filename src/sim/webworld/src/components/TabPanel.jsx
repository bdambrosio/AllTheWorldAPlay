import React from 'react';

/** One tab for each character; `children` is the panel of the one selected. */
const TabPanel = ({ names, active, onSelect, children }) => (
  <div className="tab-panel">
    <div className="tabs">
      {names.map(name => (
        <button key={name} className={`tab ${name === active ? 'active' : ''}`} onClick={() => onSelect(name)}>{name}</button>
      ))}
    </div>
    <div className="tab-content">{children}</div>
  </div>
);

export default TabPanel;
