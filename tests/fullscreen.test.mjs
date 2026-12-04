import test from 'node:test';
import assert from 'node:assert/strict';
import { installBoardFullscreen } from '../viewer/fullscreen.mjs';

function fixture(native = true, withFollow = false) {
  const classes = () => ({
    values: new Set(),
    toggle(name, enabled) {
      if (enabled) this.values.add(name);
      else this.values.delete(name);
    },
  });
  const docEvents = new Map(),
    buttonEvents = new Map();
  const doc = {
    fullscreenElement: null,
    body: { classList: classes() },
    addEventListener: (name, fn) => docEvents.set(name, fn),
    async exitFullscreen() {
      this.fullscreenElement = null;
      docEvents.get('fullscreenchange')();
    },
  };
  const stage = { ownerDocument: doc, classList: classes() };
  if (native)
    stage.requestFullscreen = async () => {
      doc.fullscreenElement = stage;
      docEvents.get('fullscreenchange')();
    };
  const button = {
    attrs: { 'aria-pressed': 'false', 'aria-label': 'View board fullscreen' },
    focuses: 0,
    addEventListener: (name, fn) => buttonEvents.set(name, fn),
    setAttribute(name, value) {
      this.attrs[name] = value;
    },
    focus() {
      this.focuses++;
      doc.activeElement = this;
    },
  };
  const follow = {
    disabled: false,
    focus() {
      doc.activeElement = this;
    },
  };
  const errors = [];
  let resized = 0;
  installBoardFullscreen(stage, button, {
    onResize: () => resized++,
    onError: (error) => errors.push(error),
    controls: withFollow ? [follow, button] : [button],
  });
  return {
    doc,
    stage,
    button,
    follow,
    errors,
    docEvents,
    resized: () => resized,
    click: () => buttonEvents.get('click')(),
  };
}

test('Page fullscreen cycles only visible follow/exit controls and skips disabled follow', async () => {
  const f = fixture(false, true);
  await f.click();
  assert.equal(f.doc.activeElement, f.button);
  const tab = (shiftKey = false) =>
    f.docEvents.get('keydown')({
      key: 'Tab',
      shiftKey,
      preventDefault() {},
    });
  tab();
  assert.equal(f.doc.activeElement, f.follow);
  tab();
  assert.equal(f.doc.activeElement, f.button);
  tab(true);
  assert.equal(f.doc.activeElement, f.follow);
  f.follow.disabled = true;
  tab();
  assert.equal(f.doc.activeElement, f.button);
  tab(true);
  assert.equal(f.doc.activeElement, f.button);
});

test('Native board fullscreen toggles in place and follows browser Escape exit', async () => {
  const f = fixture();
  await f.click();
  assert.equal(f.doc.fullscreenElement, f.stage);
  assert.equal(f.button.attrs['aria-pressed'], 'true');
  assert.equal(f.button.attrs['aria-label'], 'Exit board fullscreen');
  assert(f.stage.classList.values.has('is-board-fullscreen'));
  assert(!f.doc.body.classList.values.has('board-fullscreen'));
  assert.equal(
    f.resized(),
    1,
    'request completion must not duplicate the fullscreen event resize',
  );
  await f.doc.exitFullscreen();
  assert.equal(f.button.attrs['aria-pressed'], 'false');
  assert.equal(f.button.focuses, 1);
  assert(!f.stage.classList.values.has('is-board-fullscreen'));
  assert(f.resized() > 0);
  await f.click();
  await f.click();
  assert.equal(f.doc.fullscreenElement, null);
});

test('Unrelated fullscreen events do not refit or repaint the board', () => {
  const f = fixture();
  f.doc.fullscreenElement = {};
  f.docEvents.get('fullscreenchange')();
  assert.equal(f.resized(), 0);
});

test('Unsupported browsers use page fullscreen with button and Escape exits', async () => {
  const f = fixture(false);
  await f.click();
  assert(f.doc.body.classList.values.has('board-fullscreen'));
  let prevented = false;
  f.docEvents.get('keydown')({
    key: 'Escape',
    preventDefault() {
      prevented = true;
    },
  });
  assert(prevented);
  assert(!f.doc.body.classList.values.has('board-fullscreen'));
  assert.equal(f.button.attrs['aria-pressed'], 'false');
  await f.click();
  await f.click();
  assert.equal(f.button.attrs['aria-pressed'], 'false');
});

test('Fullscreen-disabled documents fall back without requesting native fullscreen', async () => {
  const f = fixture();
  f.doc.fullscreenEnabled = false;
  f.stage.requestFullscreen = () =>
    assert.fail('Native fullscreen is disabled');
  await f.click();
  assert.equal(f.button.attrs['aria-pressed'], 'true');
  assert(f.doc.body.classList.values.has('board-fullscreen'));
});

test('Rejected requests report errors without trapping the board or future clicks', async () => {
  const f = fixture();
  f.stage.requestFullscreen = async () => {
    throw new Error('Fullscreen denied');
  };
  await f.click();
  assert.equal(f.errors.length, 1);
  assert.equal(f.button.attrs['aria-pressed'], 'false');
  assert(!f.stage.classList.values.has('is-board-fullscreen'));
  f.doc.fullscreenEnabled = false;
  await f.click();
  assert.equal(f.button.attrs['aria-pressed'], 'true');
});

test('Rapid clicks do not issue competing native requests', async () => {
  const f = fixture();
  let requests = 0,
    finish;
  f.stage.requestFullscreen = () => {
    requests++;
    return new Promise((resolve) => {
      finish = resolve;
    });
  };
  const first = f.click();
  await f.click();
  assert.equal(requests, 1);
  finish();
  await first;
});

test('Page fallback keeps keyboard focus on its visible exit control only while active', async () => {
  const f = fixture(false);
  await f.click();
  assert.equal(f.button.focuses, 1);
  for (const shiftKey of [false, true]) {
    let prevented = false;
    f.docEvents.get('keydown')({
      key: 'Tab',
      shiftKey,
      preventDefault() {
        prevented = true;
      },
    });
    assert(prevented);
  }
  assert.equal(f.button.focuses, 3);
  await f.click();
  let prevented = false;
  f.docEvents.get('keydown')({
    key: 'Tab',
    preventDefault() {
      prevented = true;
    },
  });
  assert.equal(prevented, false);
  const native = fixture();
  await native.click();
  native.docEvents.get('keydown')({
    key: 'Tab',
    preventDefault() {
      assert.fail('Native fullscreen keeps its browser focus handling');
    },
  });
});
