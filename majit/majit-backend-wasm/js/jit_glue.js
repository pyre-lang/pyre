// JIT glue layer for majit-backend-wasm.
//
// Called from Rust (via wasm-bindgen) to compile and execute
// dynamically generated wasm modules inside the browser.

let funcTable = {};
let nextFuncId = 1;
let mainMemory = null;
let mainTable = null;
let cachedView = null;
let cachedBuffer = null;

// Table slot -> packed func_sig.rs i64 encoding (BigInt64Array), populated
// from the main wasm binary's type/import/function/element sections so
// `jit_func_sig` matches the native wasmtime host (`jit_func_sig_of_slot`).
let slotSigs = new BigInt64Array(0);

// Call area offsets (must match codegen.rs constants).
const CALL_RESULT_OFS = 2000;
const CALL_FUNC_OFS = 2008;
const CALL_NARGS_OFS = 2016;
const CALL_ARGS_OFS = 2024;
const CALL_RESULT_SIZE_REL = 24 + 16 * 8; // CALL_RESULT_SIZE_OFS - CALL_RESULT_OFS
const CALL_SRET_REL = CALL_RESULT_SIZE_REL + 8; // CALL_SRET_OFS - CALL_RESULT_OFS
const MAX_CALL_ARGS = 16;
const MAX_SRET_BYTES = 8;

// Packed signature encoding (must match majit-backend-wasm/src/func_sig.rs).
const SIG_KNOWN_BIT = 1n << 63n;

function getMemoryView() {
  const buf = mainMemory.buffer;
  if (cachedBuffer !== buf) {
    cachedBuffer = buf;
    cachedView = new DataView(buf);
  }
  return cachedView;
}

export function jit_set_memory(mem) {
  mainMemory = mem;
  cachedBuffer = null;
  cachedView = null;
}

export function jit_set_table(table) {
  mainTable = table;
}

function wasmValTypeToParamKind(vt) {
  switch (vt) {
    case 0x7f: return 0n; // i32
    case 0x7e: return 1n; // i64
    case 0x7d: return 2n; // f32
    case 0x7c: return 3n; // f64
    default: return null;
  }
}

function wasmValTypeToResultKind(vt) {
  switch (vt) {
    case 0x7f: return 1n; // i32
    case 0x7e: return 2n; // i64
    case 0x7d: return 3n; // f32
    case 0x7c: return 4n; // f64
    default: return null;
  }
}

function encodeFuncSig(params, results) {
  if (params.length > MAX_CALL_ARGS || results.length > 1) {
    return 0n;
  }
  let resultKind = 0n;
  if (results.length === 1) {
    resultKind = wasmValTypeToResultKind(results[0]);
    if (resultKind === null) return 0n;
  }
  let bits = SIG_KNOWN_BIT | BigInt(params.length) | (resultKind << 5n);
  for (let i = 0; i < params.length; i++) {
    const pk = wasmValTypeToParamKind(params[i]);
    if (pk === null) return 0n;
    bits |= pk << BigInt(8 + 2 * i);
  }
  return BigInt.asIntN(64, bits);
}

// Parse the main wasm module's Type, Import, Function, and Element sections to
// map every table-0 function slot to its packed `func_sig.rs` i64 signature.
// Enables direct in-module `call_indirect` for convertible `i32`/`f32` residual
// callees and `COND_CALL` in the browser, matching the wasmtime host.
export function jit_init_module_sigs(wasmBytes) {
  slotSigs = new BigInt64Array(0);
  if (!wasmBytes) return 0;
  const bytes = wasmBytes instanceof Uint8Array
    ? wasmBytes
    : new Uint8Array(wasmBytes instanceof ArrayBuffer ? wasmBytes : wasmBytes.buffer);
  if (bytes.length < 8 ||
      bytes[0] !== 0x00 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
    return 0;
  }

  let pos = 8;
  const readU32 = () => {
    let val = 0;
    let shift = 0;
    while (pos < bytes.length) {
      const b = bytes[pos++];
      val |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) return val >>> 0;
      shift += 7;
    }
    return val >>> 0;
  };
  const readI32 = () => {
    let val = 0;
    let shift = 0;
    let b = 0;
    while (pos < bytes.length) {
      b = bytes[pos++];
      val |= (b & 0x7f) << shift;
      shift += 7;
      if ((b & 0x80) === 0) break;
    }
    if (shift < 32 && (b & 0x40) !== 0) {
      val |= (~0) << shift;
    }
    return val | 0;
  };
  const skipLimits = () => {
    const flags = bytes[pos++];
    readU32(); // min
    if (flags & 0x01) readU32(); // max
  };
  const readInitConstI32 = () => {
    // Only decode simple `i32.const <n>; end` offset expressions.
    const start = pos;
    if (bytes[pos] === 0x41) {
      pos++;
      const val = readI32();
      if (bytes[pos] === 0x0b) {
        pos++;
        return val >>> 0;
      }
    }
    pos = start;
    while (pos < bytes.length && bytes[pos] !== 0x0b) pos++;
    if (pos < bytes.length) pos++;
    return null;
  };

  const types = [];
  const funcTypeIndices = [];
  const ensureSlotCap = (len) => {
    if (len <= slotSigs.length) return;
    let next = slotSigs.length ? slotSigs.length : 1024;
    while (next < len) next *= 2;
    const grown = new BigInt64Array(next);
    grown.set(slotSigs);
    slotSigs = grown;
  };
  let populated = 0;
  const setSlot = (slot, sig) => {
    const prev = slotSigs[slot];
    slotSigs[slot] = sig;
    if (prev === 0n && sig !== 0n) populated++;
    else if (prev !== 0n && sig === 0n) populated--;
  };

  while (pos < bytes.length) {
    const sectionId = bytes[pos++];
    const sectionLen = readU32();
    const sectionEnd = pos + sectionLen;

    if (sectionId === 1) {
      // Type section
      const count = readU32();
      for (let i = 0; i < count; i++) {
        const form = bytes[pos++];
        if (form !== 0x60) {
          pos = sectionEnd;
          break;
        }
        const nparams = readU32();
        const params = [];
        for (let p = 0; p < nparams; p++) params.push(bytes[pos++]);
        const nresults = readU32();
        const results = [];
        for (let r = 0; r < nresults; r++) results.push(bytes[pos++]);
        types.push(encodeFuncSig(params, results));
      }
    } else if (sectionId === 2) {
      // Import section (imported functions come first in function index space)
      const count = readU32();
      for (let i = 0; i < count; i++) {
        const modLen = readU32();
        pos += modLen;
        const nameLen = readU32();
        pos += nameLen;
        const kind = bytes[pos++];
        if (kind === 0x00) {
          funcTypeIndices.push(readU32());
        } else if (kind === 0x01) {
          pos++; // elemtype
          skipLimits();
        } else if (kind === 0x02) {
          skipLimits();
        } else if (kind === 0x03) {
          pos += 2; // valtype + mutability
        } else if (kind === 0x04) {
          pos++; // attribute
          readU32(); // typeidx
        } else {
          pos = sectionEnd;
          break;
        }
      }
    } else if (sectionId === 3) {
      // Function section
      const count = readU32();
      for (let i = 0; i < count; i++) {
        funcTypeIndices.push(readU32());
      }
    } else if (sectionId === 9) {
      // Element section
      const count = readU32();
      for (let i = 0; i < count; i++) {
        const flags = readU32();
        const isActive = (flags & 1) === 0;
        const hasTableIdx = (flags & 2) !== 0;
        const usesExprs = (flags & 4) !== 0;
        if (!isActive) {
          // Passive or declarative segment (flags 1, 3, 5, 7): always carries
          // a 1-byte elemkind (flags 1, 3) or reftype (flags 5, 7) before the
          // item count, and does not populate table 0 at init.
          pos++;
          const n = readU32();
          if (!usesExprs) {
            for (let k = 0; k < n; k++) readU32();
          } else {
            for (let k = 0; k < n; k++) {
              while (pos < sectionEnd && bytes[pos] !== 0x0b) pos++;
              if (pos < sectionEnd) pos++;
            }
          }
          continue;
        }
        const tableIdx = hasTableIdx ? readU32() : 0;
        const offset = readInitConstI32();
        if (hasTableIdx) {
          pos++; // elemkind (0x00) or reftype
        }
        const n = readU32();
        if (tableIdx === 0 && offset !== null) {
          ensureSlotCap((offset + n) >>> 0);
        }
        if (!usesExprs) {
          for (let k = 0; k < n; k++) {
            const funcIdx = readU32();
            if (tableIdx === 0 && offset !== null) {
              const typeIdx = funcTypeIndices[funcIdx];
              const sig = typeIdx !== undefined ? (types[typeIdx] ?? 0n) : 0n;
              setSlot((offset + k) >>> 0, sig);
            }
          }
        } else {
          for (let k = 0; k < n; k++) {
            if (bytes[pos] === 0xd2) {
              pos++;
              const funcIdx = readU32();
              if (bytes[pos] === 0x0b) pos++;
              if (tableIdx === 0 && offset !== null) {
                const typeIdx = funcTypeIndices[funcIdx];
                const sig = typeIdx !== undefined ? (types[typeIdx] ?? 0n) : 0n;
                setSlot((offset + k) >>> 0, sig);
              }
            } else {
              while (pos < sectionEnd && bytes[pos] !== 0x0b) pos++;
              if (pos < sectionEnd) pos++;
              if (tableIdx === 0 && offset !== null) {
                setSlot((offset + k) >>> 0, 0n);
              }
            }
          }
        }
      }
      break; // No further sections needed after Element.
    }

    pos = sectionEnd;
  }

  return populated;
}

// Call trampoline — invoked by generated wasm when it encounters a CALL op
// that cannot go through direct `call_indirect`.
// Reads func_ptr + args from the call area, converts arguments using the
// table entry's real wasm signature when known, calls via `__indirect_function_table`,
// and writes the result back.
function jitCallTrampoline(framePtr, callAreaOfs = CALL_RESULT_OFS) {
  const view = getMemoryView();
  const area = (framePtr >>> 0) + (callAreaOfs >>> 0);
  const funcPtrLo = view.getUint32(area + 8, true);
  const numArgs = Number(view.getBigInt64(area + 16, true));
  const sig = funcPtrLo < slotSigs.length ? slotSigs[funcPtrLo] : 0n;

  const args = [];
  let sret = false;
  let resultSize = 0;
  let resultKind = 2; // default i64 when sig unknown
  const sretAddr = area + CALL_SRET_REL;

  if (sig !== 0n) {
    const nparams = Number(sig & 0x1fn);
    resultKind = Number((sig >> 5n) & 0x7n);
    resultSize = Number(view.getBigInt64(area + CALL_RESULT_SIZE_REL, true));
    sret = resultKind === 0 && resultSize > 0 && resultSize <= MAX_SRET_BYTES && nparams === numArgs + 1;
    const logical = sret ? numArgs : nparams;
    if (sret) {
      for (let b = 0; b < resultSize; b++) view.setUint8(sretAddr + b, 0);
      args.push(sretAddr | 0);
    }
    const paramOffset = sret ? 1 : 0;
    for (let i = 0; i < logical; i++) {
      const pKind = Number((sig >> BigInt(8 + 2 * (i + paramOffset))) & 0x3n);
      const argOfs = area + 24 + i * 8;
      if (pKind === 0) {
        args.push(view.getInt32(argOfs, true));
      } else if (pKind === 1) {
        args.push(view.getBigInt64(argOfs, true));
      } else if (pKind === 2) {
        args.push(view.getFloat32(argOfs, true));
      } else {
        args.push(view.getFloat64(argOfs, true));
      }
    }
  } else {
    // Fallback when module signatures were not initialized: descr word ABI (i64).
    for (let i = 0; i < numArgs; i++) {
      args.push(view.getBigInt64(area + 24 + i * 8, true));
    }
  }

  let result;
  let ok = false;
  if (mainTable) {
    // A trap inside the callee propagates, as it does through the wasmtime
    // host's trampoline; a zero here would be read as the call's result.
    result = mainTable.get(funcPtrLo)(...args);
    ok = true;
  }

  // Re-fetch DataView in case the callee grew linear memory.
  const outView = getMemoryView();
  if (!ok) {
    outView.setBigInt64(area, 0n, true);
  } else if (sret) {
    outView.setBigInt64(area, 0n, true);
    for (let b = 0; b < resultSize; b++) {
      outView.setUint8(area + b, outView.getUint8(sretAddr + b));
    }
  } else if (sig !== 0n) {
    if (resultKind === 0) {
      outView.setBigInt64(area, 0n, true);
    } else if (resultKind === 1) {
      outView.setUint32(area, result >>> 0, true);
      outView.setUint32(area + 4, 0, true);
    } else if (resultKind === 2) {
      outView.setBigInt64(area, result, true);
    } else if (resultKind === 3) {
      outView.setFloat32(area, result, true);
      outView.setUint32(area + 4, 0, true);
    } else {
      outView.setFloat64(area, result, true);
    }
  } else if (typeof result === "bigint") {
    outView.setBigInt64(area, result, true);
  } else if (typeof result === "number") {
    outView.setUint32(area, result >>> 0, true);
    outView.setUint32(area + 4, 0, true);
  } else {
    outView.setBigInt64(area, 0n, true);
  }
}

// Residual call the main module makes through the table entry's real signature
// (`residual_host_call`), the web side of the runner's `jit_call_host`.
export function jit_call_host(framePtr) {
  jitCallTrampoline(framePtr);
}

export function jit_func_sig(slot) {
  const idx = slot >>> 0;
  return idx < slotSigs.length ? slotSigs[idx] : 0n;
}
function jitFuncSig(slot) {
  const idx = slot >>> 0;
  return idx < slotSigs.length ? slotSigs[idx] : 0n;
}

export function jit_compile_wasm(bytesPtr, bytesLen) {
  const entries = instantiateTrace(bytesPtr, bytesLen);
  return registerTrace(entries);
}

function instantiateTrace(bytesPtr, bytesLen) {
  if (!mainMemory) {
    throw new Error("jit_set_memory() must be called before jit_compile_wasm()");
  }
  const bytes = new Uint8Array(mainMemory.buffer, bytesPtr, bytesLen).slice();
  const module = new WebAssembly.Module(bytes);
  // Check if the module needs jit_call import
  // (wasm-encoder adds it when trace has CALL ops)
  try {
    // `__indirect_function_table` is reserved for inter-trace call_indirect
    // chaining; the module imports it only when it has CALL ops. Extra
    // entries in the import object are ignored when not declared.
    const instance = new WebAssembly.Instance(module, {
      env: { memory: mainMemory, jit_call: jitCallTrampoline, jit_call_compact: jitCallTrampoline, jit_func_sig: jitFuncSig, __indirect_function_table: mainTable }
    });
    return traceEntries(instance);
  } catch (e) {
    // Retry without jit_call (for traces without CALL ops)
    const instance = new WebAssembly.Instance(module, {
      env: { memory: mainMemory }
    });
    return traceEntries(instance);
  }
}

// A resumable peeled loop exports a fixed-arity `trace_wide` beside the narrow
// `trace` shim, and the backend publishes its table slot as `handle + 1`. Both
// hosts must therefore install the pair adjacently or that published slot names
// an unrelated trace.
function traceEntries(instance) {
  return { trace: instance.exports.trace, wide: instance.exports.trace_wide };
}

// Compile and instantiate a trace, then overwrite an existing shared-table
// slot. A caller already running the old function retains that invocation;
// later indirect calls use the replacement.
export function jit_replace_wasm(funcId, bytesPtr, bytesLen) {
  try {
    if (!funcTable[funcId]) {
      return 0;
    }
    const { trace, wide } = instantiateTrace(bytesPtr, bytesLen);
    // Modules emitted while this slot was wide carry `call_indirect funcId + 1`
    // baked in. A narrow replacement cannot retract those, so accepting one
    // would leave the pair straddling two compiles: `funcId` on the new trace
    // and `funcId + 1` still on the old. `funcTable` records the wide entry
    // only when one existed, so it is the discriminator the shared table
    // cannot be — its spare slot holds the narrow function either way. Reject
    // the shape change before touching either table; narrow-to-wide stays
    // allowed, mirroring the wasmtime host.
    if (!wide && funcTable[funcId + 1] !== undefined) {
      console.error('[jit_replace_wasm] refused: id', funcId, 'has a published wide entry the replacement does not');
      return 0;
    }
    if (mainTable) {
      mainTable.set(funcId, trace);
      if (wide) {
        mainTable.set(funcId + 1, wide);
      }
    }
    funcTable[funcId] = trace;
    if (wide) {
      funcTable[funcId + 1] = wide;
    }
    return funcId;
  } catch (e) {
    console.error('[jit_replace_wasm] failed:', e);
    return 0;
  }
}

// Append a compiled trace to the shared indirect function table and use its
// table slot as the id, mirroring the wasmtime host. The slot is both the
// jit_execute_wasm handle and the index an in-module call_indirect targets.
// Falls back to a private counter when no table is available.
function registerTrace(entries) {
  const { trace, wide } = entries;
  let id;
  // The pair is appended even for a narrow module, mirroring the wasmtime
  // host. An emitted module names its wide entry `id + 1`, and a later
  // `jit_replace_wasm` may install one where this compile had none; without
  // the reservation that write would land on the next trace's own entry.
  if (mainTable) {
    id = mainTable.grow(2, trace);
    mainTable.set(id, trace);
    if (wide) {
      mainTable.set(id + 1, wide);
    }
  } else {
    id = nextFuncId;
    nextFuncId += 2;
  }
  funcTable[id] = trace;
  if (wide) {
    funcTable[id + 1] = wide;
  }
  return id;
}

export function jit_execute_wasm(funcId, framePtr) {
  const func = funcTable[funcId];
  if (!func) {
    throw new Error(`jit_execute_wasm: unknown funcId ${funcId}`);
  }
  return func(framePtr);
}

export function jit_free_wasm(funcId) {
  delete funcTable[funcId];
}

// (func (param i64 i64) (result i64 i64) local.get 0 local.get 1 i64.mul_wide_u)
const WIDE_ARITHMETIC_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x08, 0x01, 0x60, 0x02, 0x7e, 0x7e, 0x02, 0x7e, 0x7e,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0a, 0x01, 0x08, 0x00, 0x20, 0x00, 0x20, 0x01, 0xfc, 0x16, 0x0b,
]);
const hasWideArithmetic = WebAssembly.validate(WIDE_ARITHMETIC_PROBE) ? 1 : 0;

export function jit_has_wide_arithmetic() {
  return hasWideArithmetic;
}
