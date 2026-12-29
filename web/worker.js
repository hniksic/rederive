// The engine worker: a Pyodide of its own, and Python answering on it.
//
// This file is the boot and nothing else. It loads the runtime, loads sympy and
// this package, and hands the message channel to `rederive.web.worker.prepare`,
// which owns it from then on - so every message after the two boot messages
// is a pickle between two Pythons, and nothing here knows what any of them say.
//
// A module worker and `await import`, because Pyodide 314 refuses to load under
// `importScripts` outright: a classic worker gets `Classic web workers are not
// supported` and nothing else.
//
// The one message this file may send is a string, which is how the page says
// that there is no worker to be had - a runtime that would not load, a wheel
// that would not install. `rederive.web.engine` reads a string as a death
// before the handshake, and three of those in a row are what put the engine
// down rather than spinning on a broken install.

let attach;
const connected = new Promise(resolve => { attach = resolve; });

self.onmessage = (event) => {
  self.onmessage = () => attach();
  boot(event.data);
};

async function boot(where) {
  try {
    const { loadPyodide } = await import(where.indexURL + 'pyodide.mjs');
    // The packages come down while the runtime is starting, which is the whole
    // reason they are named here rather than loaded afterwards.
    const pyodide = await loadPyodide({
      // Use CPython's bundled allocator for the worker's allocation-heavy
      // quadratures. Only this instance pays the extra heap reservation.
      env: { PYTHONMALLOC: 'mimalloc' },
      indexURL: where.indexURL,
      packages: [...where.packages, ...where.wheels],
    });
    const serve = pyodide.runPython(`
from rederive.web.worker import prepare
prepare()
`);
    await connected;
    try {
      serve();
    } finally {
      serve.destroy();
    }
  } catch (error) {
    await connected;
    // Only the last line is kept, which for a Python exception names what went
    // wrong; a message line has room for one line.
    const said = String((error && error.message) || error).trim().split('\n');
    self.postMessage('The engine could not be started: ' + said[said.length - 1].trim());
  }
}
