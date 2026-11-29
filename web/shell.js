// Choose the typeset language and theme before the first paint.
let shellLanguage = navigator.language;
let shellTheme = '';
try {
  shellLanguage = localStorage.getItem('pdf-patch.lang') || shellLanguage;
  shellTheme = localStorage.getItem('pdf-patch.theme') || '';
} catch {}
document.documentElement.lang = /^ko(?:-|$)/i.test(shellLanguage) ? 'ko' : 'en';
document.documentElement.dataset.theme = shellTheme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');

navigator.serviceWorker?.addEventListener('message', event => {
  if (event.data === 'pdf-patch:update-aware') {
    event.ports[0]?.postMessage(true);
    event.ports[0]?.close();
  }
});

// A slow connection can leave the painted form interactive before its module arrives.
const shellEvents = new AbortController();
const shellListener = { capture: true, signal: shellEvents.signal };
const earlyActions = [];
function keep(action) {
  earlyActions.push(action);
  const meter = document.getElementById('load-meter');
  if (meter) meter.hidden = false;
}
document.addEventListener('click', e => {
  if (e.target.closest('#drop-zone')) {
    e.preventDefault();
    document.getElementById('file-input').click();
    return;
  }
  const button = e.target.closest('button');
  if (button) keep(() => button.onclick ? button.onclick() : button.click());
}, shellListener);
document.addEventListener('change', e => {
  if (e.target.id === 'file-input' && e.target.files[0]) {
    const file = e.target.files[0];
    keep(upload => upload(file));
  } else if (e.target.id === 'auto-ocr') {
    try { localStorage.setItem('pdf-patch.auto-ocr', e.target.checked ? 'on' : 'off'); } catch {}
  }
}, shellListener);
for (const type of ['dragover', 'drop']) document.addEventListener(type, e => {
  if (!Array.from(e.dataTransfer?.types || []).includes('Files')) return;
  e.preventDefault();
  if (type === 'drop' && e.dataTransfer.files[0]) {
    const file = e.dataTransfer.files[0];
    keep(upload => upload(file));
  }
}, shellListener);
window.activatePdfPatchShell = async upload => {
  shellEvents.abort();
  document.getElementById('load-meter').hidden = true;
  for (const action of earlyActions.splice(0)) await action(upload);
};
