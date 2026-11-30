// Choose the typeset language and theme before the first paint.
let shellLanguage = navigator.language;
let shellTheme = '';
try {
  shellLanguage = localStorage.getItem('pdf-patch.lang') || shellLanguage;
  shellTheme = localStorage.getItem('pdf-patch.theme') || '';
} catch {}
document.documentElement.lang = /^ko(?:-|$)/i.test(shellLanguage) ? 'ko' : 'en';
document.documentElement.dataset.theme = shellTheme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');

const shellURL = document.currentScript?.src;
if (shellURL) document.documentElement.dataset.release = new URL(shellURL).pathname.split('/').at(-2);
navigator.serviceWorker?.addEventListener('message', event => {
  const {type, version} = event.data || {};
  const page = document.documentElement.dataset;
  if (type === 'pdf-patch:shell-version') {
    event.ports[0]?.postMessage(page.reloading || page.release);
    event.ports[0]?.close();
    // The activating worker owns this navigation. A controllerchange can
    // arrive before or after the handshake.
    if (version !== page.release) page.activating = version;
  } else if (type === 'pdf-patch:retry-navigation' && version === page.activating && !page.reloading) {
    page.reloading = version;
    location.reload();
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
