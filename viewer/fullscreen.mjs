// Fullscreen changes presentation only; the same canvas and playback stay alive.
export function installBoardFullscreen(stage, button, { onResize, onError }) {
  const doc = stage.ownerDocument;
  let fallback = false,
    pending = false,
    active = false;
  function sync() {
    const previous = active;
    const next = fallback || doc.fullscreenElement === stage;
    if (next === active) return;
    active = next;
    stage.classList.toggle('is-board-fullscreen', active);
    doc.body.classList.toggle('board-fullscreen', fallback);
    button.setAttribute('aria-pressed', String(active));
    const label = active ? 'Exit board fullscreen' : 'View board fullscreen';
    button.setAttribute('aria-label', label);
    button.title = active ? `${label} (Esc)` : label;
    if ((fallback && !previous) || (previous && !active))
      button.focus({ preventScroll: true });
    onResize();
  }
  button.addEventListener('click', async () => {
    if (pending) return;
    pending = true;
    try {
      if (doc.fullscreenElement === stage) await doc.exitFullscreen();
      else if (fallback) fallback = false;
      else if (stage.requestFullscreen && doc.fullscreenEnabled !== false)
        await stage.requestFullscreen();
      else fallback = true;
      sync();
    } catch (error) {
      sync();
      onError(error);
    } finally {
      pending = false;
    }
  });
  doc.addEventListener('fullscreenchange', sync);
  doc.addEventListener('keydown', (event) => {
    // The exit button is currently the board's only interactive element.
    // Page fallback does not get the native fullscreen focus boundary.
    if (fallback && event.key === 'Tab') {
      event.preventDefault();
      button.focus({ preventScroll: true });
      return;
    }
    if (fallback && event.key === 'Escape') {
      fallback = false;
      event.preventDefault();
      sync();
    }
  });
}
