// Run from the repository root with Node 22.7+ after build-web.sh.
// npm install --prefix /tmp/pyre-bench pyodide@314.0.8
// NODE_PATH=/tmp/pyre-bench/node_modules node pyre/pyre-wasm/compare-pyodide.mjs
//
// Each sample starts a new Node process. Both engines load local files,
// excluding network transfers and process launch. First result includes
// initialization. Repeat measures a second invocation in the same VM.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const cases = {
  hello: ['print(6 * 7)', '42'],
  // Match the playground example with a fixed date for reproducibility.
  stdlib: [`import json
import datetime
import random
print(json.dumps({"n": 8, "now": datetime.date(2026, 1, 2).isoformat()}))
print(random.Random(0).sample(range(10), 3))`, '{"n": 8, "now": "2026-01-02"}\n[6, 9, 0]'],
  loop: ['s = 0\nfor i in range(1000000):\n    s += i\nprint(s)', '499999500000'],
  fib: [`def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
print(fib(26))`, '121393'],
};

async function sample(engine, name) {
  const [source, expected] = cases[name];
  const start = performance.now();
  let run;
  if (engine === 'pyodide') {
    const { loadPyodide } = require('pyodide');
    let output = '';
    const py = await loadPyodide({ stdout: line => { output += line + '\n'; } });
    run = () => {
      output = '';
      py.runPython(source);
      return output;
    };
  } else {
    const { loadPyre } = await import('./www/load.mjs');
    const bytes = readFileSync(new URL('./www/pyre_wasm_bg.wasm', import.meta.url));
    const python = await loadPyre(bytes, { eagerJit: engine === 'eager' });
    run = () => python(source);
  }
  const ready = performance.now();
  const first = run();
  const end = performance.now();
  const second = run();
  const repeat = performance.now() - end;
  assert.equal(first, expected + '\n');
  assert.equal(second, first);
  return [ready - start, end - ready, end - start, repeat];
}

if (process.argv[2] === '--sample') {
  console.log(JSON.stringify(await sample(process.argv[3], process.argv[4])));
} else {
  const reps = Number(process.argv[2] ?? 5);
  assert(Number.isSafeInteger(reps) && reps > 0, 'usage: node compare-pyodide.mjs [repetitions]');
  const { version } = require('pyodide/package.json');
  console.log(`Node ${process.version}, Pyodide ${version}, medians of ${reps} fresh processes (ms)`);
  console.log('pyre starts the playground. eager also compiles the warmup loop.');
  console.log('case\tengine\tready\tfirst call\tfirst result\trepeat');
  for (const name of Object.keys(cases)) {
    const samples = { pyre: [], eager: [], pyodide: [] };
    for (let i = 0; i < reps; i++) {
      const engines = Object.keys(samples);
      engines.push(...engines.splice(0, i % engines.length));
      for (const engine of engines) {
        const args = [fileURLToPath(import.meta.url), '--sample', engine, name];
        samples[engine].push(JSON.parse(execFileSync(process.execPath, args, { timeout: 120000 })));
      }
    }
    for (const [engine, rows] of Object.entries(samples)) {
      const medians = rows[0].map((_, col) => {
        const sorted = rows.map(row => row[col]).sort((a, b) => a - b);
        return ((sorted[Math.floor((reps - 1) / 2)] + sorted[Math.floor(reps / 2)]) / 2).toFixed(2);
      });
      console.log([name, engine, ...medians].join('\t'));
    }
  }
}
