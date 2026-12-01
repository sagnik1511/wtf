import { api } from './api.mjs';
import { installTheme } from './theme.mjs';
import {
  BrainPlayground,
  contextFromURL,
  playgroundURL,
} from './brain-playground.mjs';
let storage;
try {
  storage = window.localStorage;
} catch {
  /* Preferences are optional. */
}
installTheme({
  root: document.documentElement,
  button: document.getElementById('theme-toggle'),
  storage,
});
try {
  const { context, criterion } = contextFromURL(window.location.search);
  const playground = new BrainPlayground(api, context, criterion, (report) => {
    window.history.replaceState(null, '', playgroundURL(context, report));
  });
  document.getElementById('playground-reload').onclick = () =>
    playground.load();
  playground.load();
  api(`/api/recordings/${encodeURIComponent(context.id)}`)
    .then((metadata) => playground.setEnvironment(metadata.config))
    .catch(() => playground.setEnvironment(null));
} catch (error) {
  document.getElementById('playground-status').textContent = error.message;
  document.getElementById('playground-reload').disabled = true;
}
