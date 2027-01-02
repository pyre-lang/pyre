import init, { run_python, warmup } from './pyre_wasm.js';
import { jit_set_memory, jit_set_table, jit_init_module_sigs } from './jit_glue.js';

// The playground and the Node benchmark use the same startup path.
export async function loadPyre(bytes, { eagerJit = false } = {}) {
  const wasm = await init({ module_or_path: bytes });
  jit_set_memory(wasm.memory);
  jit_set_table(wasm.__indirect_function_table);
  jit_init_module_sigs(bytes);

  if (eagerJit) {
    warmup();
  } else {
    // Bootstrap importlib and the persistent interpreter. Leave the first
    // trace to the user's program instead of compiling a throwaway loop.
    const error = run_python('');
    if (error) throw new Error(error);
  }
  return run_python;
}
