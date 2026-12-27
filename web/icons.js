const glyphs = {
  graph:
    '<rect x="8" y="2" width="8" height="6" rx="1.3"/><rect x="2" y="16" width="8" height="6" rx="1.3"/><rect x="14" y="16" width="8" height="6" rx="1.3"/><path d="M12 8v4M6 16v-4h12v4"/>',
  data: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
  token:
    '<rect x="2" y="5" width="6" height="14" rx="2"/><rect x="11" y="5" width="11" height="14" rx="2"/><path d="M15 10h3m-3 4h2"/>',
  train: '<path d="M3 19h18M3 19V4m3 10 4-5 4 3 6-8m-5 0h5v5"/>',
  predict: '<path d="M4 5l7 7-7 7m10 0h7"/>',
  grid: '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M9 3v18m6 0V3M3 9h18M3 15h18"/>',
  flask: '<path d="M9 3h6m-5 0v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M7 15h10"/>',
  layers: '<path d="m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5"/>',
  cube: '<path d="m3 7 9-5 9 5v10l-9 5-9-5Zm0 0 9 5 9-5m-9 5v10"/>',
  embed:
    '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  norm: '<path d="M2 19c7 0 5-14 10-14s3 14 10 14M6 19h12"/>',
  head: '<path d="M4 5h6m-6 7h16M4 19h10"/><circle cx="14" cy="5" r="1"/><circle cx="18" cy="19" r="1"/>',
  cpu: '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 5V2m6 3V2M9 22v-3m6 3v-3M5 9H2m3 6H2m20-6h-3m3 6h-3"/>',
  save: '<path d="M4 3h12l5 5v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V4a1 1 0 0 1 1-1Z"/><path d="M7 3v6h9V3M7 21v-7h10v7"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  right: '<path d="m9 6 6 6-6 6"/>',
  left: '<path d="m15 6-6 6 6 6"/>',
  arrow: '<path d="M3 12h18m-7-7 7 7-7 7"/>',
  diag: '<path d="m5 19 14-14M6 5h13v13"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
  upload: '<path d="M12 15V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  check: '<path d="m4 12 5 5L20 6"/>',
  play: '<path d="M6 4v16l14-8Z" fill="currentColor"/>',
  book: '<path d="M2 5q5-3 10 0 5-3 10 0v15q-5-3-10 0-5-3-10 0Zm10 0v15"/>',
  lock: '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>',
  unlock: '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0m-4 8v2"/>',
  copy: '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M15 5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2"/>',
  trash: '<path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7"/>',
  sliders:
    '<path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2.5"/><circle cx="15" cy="17" r="2.5"/>',
  fit: '<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/><rect x="8" y="8" width="8" height="8" rx="1"/>',
  undo: '<path d="m8 4-5 5 5 5M3 9h12a6 6 0 0 1 0 12h-4"/>',
  redo: '<path d="m16 4 5 5-5 5m5-5H9a6 6 0 0 0 0 12h4"/>',
  code: '<path d="m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16"/>',
  layout:
    '<rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="13" width="8" height="8" rx="1"/><path d="M14 3h7v7M3 14v7h7"/>',
  eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
  bolt: '<path d="M13 2 4 14h7l-1 8 10-13h-8Z"/>',
  folder: '<path d="M3 6a2 2 0 0 1 2-2h5l3 3h6a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Zm0 4h18"/>',
  pause: '<rect x="5" y="4" width="4" height="16" rx="1"/><rect x="15" y="4" width="4" height="16" rx="1"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="1"/>',
  menu: '<path d="M3 6h18M3 12h18M3 18h18"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v.5"/>',
  warn: '<path d="M10 4q2-3 4 0l8 15q1 2-2 2H4q-3 0-2-2Zm2 5v5m0 3v.4"/>',
  step: '<path d="M4 4v16l12-8Zm15 0v16"/>',
  dot: '<circle cx="12" cy="12" r="6" fill="currentColor"/>',
  reset: '<path d="M3 4v6h6M3 10a9 9 0 1 1 2 8"/>',
  branch:
    '<path d="M6 3v13m0-2c8 0 12-2 12-7"/><circle cx="6" cy="19" r="2.5"/><circle cx="18" cy="5" r="2.5"/>',
  edit: '<path d="m4 16 12-12 4 4L8 20l-5 1Zm10-10 4 4"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v6l4 2"/>',
};
export function icon(name, size = 18) {
  return (
    '<svg aria-hidden="true" width="' +
    size +
    '" height="' +
    size +
    '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">' +
    (glyphs[name] || glyphs.cube) +
    '</svg>'
  );
}
