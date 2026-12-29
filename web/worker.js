// The engine worker: a Pyodide of its own, and Python answering on it.
//
// Requests are pickles between the two Pythons. A number cancels the plot
// request with that number. The page has at most one sampling in flight.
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

self.cancelledRequest = 0;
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
      listen(serve());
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

// A slow plot can suspend at a point boundary to read cancellations. Queue
// all other messages in arrival order, so none can reenter suspended Python.
// Browsers without JSPI finish the sampling and discard its stale answer.
function listen(dispatch) {
  // A channel queues a normal task without timer clamping or the priority
  // boost of scheduler.yield(), which can starve the cancellation message.
  const { port1, port2 } = new MessageChannel();
  self.pauseSampling = () => new Promise(resolve => {
    port1.onmessage = () => resolve();
    port2.postMessage(null);
  });
  const suspend = typeof WebAssembly.Suspending === 'function';
  let pending = Promise.resolve();
  self.onmessage = ({ data }) => {
    if (typeof data === 'number') {
      self.cancelledRequest = data;
      return;
    }
    pending = pending.then(() => suspend ? dispatch.callPromising(data) : dispatch(data))
      .catch(error => self.postMessage(String(error)));
  };
}
