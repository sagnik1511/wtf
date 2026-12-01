import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

const source = await readFile(
  new URL('../viewer/app.js', import.meta.url),
  'utf8',
);
const handler = source.slice(
  source.indexOf('function handlePlaybackKeydown(event) {'),
  source.indexOf("document.addEventListener('keydown', handlePlaybackKeydown)"),
);
function fixture({ loaded = true, disabled = false } = {}) {
  let clicks = 0;
  const context = vm.createContext({
    state: loaded ? {} : null,
    $: () => ({ disabled, click: () => clicks++ }),
  });
  vm.runInContext(handler, context);
  return {
    clicks: () => clicks,
    key(options = {}) {
      const event = {
        code: 'Space',
        key: ' ',
        target: { closest: () => null },
        prevented: false,
        preventDefault() {
          this.prevented = true;
        },
        ...options,
      };
      context.event = event;
      vm.runInContext('handlePlaybackKeydown(event)', context);
      return event;
    },
  };
}

test('Space reuses the play button for toggling and prevents page scrolling', () => {
  const f = fixture();
  assert(f.key().prevented);
  assert(f.key().prevented);
  assert.equal(f.clicks(), 2);
});
test('Holding Space prevents scroll without repeatedly toggling playback', () => {
  const f = fixture();
  f.key();
  assert(f.key({ repeat: true }).prevented);
  assert.equal(f.clicks(), 1);
});
test('Space on the fullscreen button or its icon toggles playback, not fullscreen', () => {
  const f = fixture();
  const button = {};
  assert(f.key({ target: { closest: () => button } }).prevented);
  assert.equal(f.clicks(), 1);
});
test('Space preserves focused controls, editable text and dialog interaction', () => {
  const f = fixture();
  assert(!f.key({ target: { isContentEditable: true } }).prevented);
  assert(
    !f.key({
      target: { closest: (s) => (s === '#board-fullscreen' ? null : {}) },
    }).prevented,
  );
  assert.equal(f.clicks(), 0);
});
test('Shortcuts ignore modifiers, composition, handled events and other keys', () => {
  const f = fixture();
  for (const flag of [
    'ctrlKey',
    'altKey',
    'metaKey',
    'shiftKey',
    'isComposing',
    'defaultPrevented',
  ])
    assert(!f.key({ [flag]: true }).prevented);
  assert(!f.key({ code: 'ArrowRight', key: 'ArrowRight' }).prevented);
  assert.equal(f.clicks(), 0);
});
test('Space is inactive before a recording loads or while playback is disabled', () => {
  for (const options of [{ loaded: false }, { disabled: true }]) {
    const f = fixture(options);
    assert(!f.key().prevented);
    assert.equal(f.clicks(), 0);
  }
});
