//! A repeated trace can have identical instructions but different cell,
//! descriptor and GC table addresses. Share one Wasmtime Module, never
//! the instance or the published function. Keep one candidate per store.
use std::ops::Range;
use wasm_encoder::{
    GlobalType, ImportSection, Instruction, ValType,
    reencode::{self, Reencode},
};
use wasmparser::{BinaryReader, Operator, Parser, Payload};
use wasmtime::{Engine, Module, Val};

#[derive(Default)]
pub struct TraceCompiler {
    previous: Vec<u8>,
    template: Option<(Vec<Parameter>, Module)>,
}

struct Parameter {
    immediate: Range<usize>,
    ty: ValType,
}

impl TraceCompiler {
    /// Only attempt a template on a second trace of the same size. The
    /// first keeps its optimized constants. The second picks the varying
    /// operands and subsequent matches need only byte comparisons and LEB
    /// decoding. A different layout starts a fresh run.
    pub fn compile(
        &mut self,
        engine: &Engine,
        bytes: &[u8],
    ) -> wasmtime::Result<(Module, Vec<Val>)> {
        if self.previous.len() == bytes.len() {
            if let Some((params, module)) = &self.template {
                if Engine::same(module.engine(), engine)
                    && let Some(values) = arguments(&self.previous, bytes, params)
                {
                    return Ok((module.clone(), values));
                }
            } else if let Some(params) = parameters(&self.previous, bytes)
                && let Some(values) = arguments(&self.previous, bytes, &params)
                && wasmparser::validate(bytes).is_ok()
            {
                let mut encoded = wasm_encoder::Module::new();
                let mut lift = Lift {
                    params: &params,
                    next: 0,
                };
                if lift
                    .parse_core_module(&mut encoded, Parser::new(0), bytes)
                    .is_ok()
                    && lift.next == params.len()
                    && let Ok(module) = Module::new(engine, encoded.finish())
                {
                    self.template = Some((params, module.clone()));
                    return Ok((module, values));
                }
            }
        }
        let module = Module::new(engine, bytes)?;
        self.previous.clear();
        self.previous.extend_from_slice(bytes);
        self.template = None;
        Ok((module, vec![]))
    }
}

// The first module was compiled normally. Admit only function bodies with
// the same byte layout. Existing global indices must not shift.
fn parameters(previous: &[u8], bytes: &[u8]) -> Option<Vec<Parameter>> {
    let mut params = vec![];
    for payload in Parser::new(0).parse_all(bytes) {
        match payload.ok()? {
            Payload::ImportSection(imports) => {
                for import in imports.into_imports() {
                    if matches!(import.ok()?.ty, wasmparser::TypeRef::Global(_)) {
                        return None;
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                let mut ops = body.get_operators_reader().ok()?;
                while !ops.eof() {
                    let start = ops.original_position() as usize;
                    let ty = match ops.read().ok()? {
                        Operator::I32Const { .. } => ValType::I32,
                        Operator::I64Const { .. } => ValType::I64,
                        _ => continue,
                    };
                    let immediate = start + 1..ops.original_position() as usize;
                    if bytes[immediate.clone()] != previous[immediate.clone()] {
                        params.push(Parameter { immediate, ty });
                    }
                }
            }
            Payload::Version { .. }
            | Payload::TypeSection(_)
            | Payload::FunctionSection(_)
            | Payload::ExportSection(_)
            | Payload::CodeSectionStart { .. }
            | Payload::End(_) => {}
            _ => return None,
        }
    }
    (!params.is_empty()).then_some(params)
}

// All bytes outside the selected immediates must match. Decode exactly
// one signed LEB in each gap so no following instruction can be consumed.
fn arguments(previous: &[u8], bytes: &[u8], params: &[Parameter]) -> Option<Vec<Val>> {
    let mut pos = 0;
    let mut values = Vec::with_capacity(params.len());
    for p in params {
        if previous[pos..p.immediate.start] != bytes[pos..p.immediate.start] {
            return None;
        }
        let mut reader = BinaryReader::new(&bytes[p.immediate.clone()], 0);
        values.push(match p.ty {
            ValType::I32 => Val::I32(reader.read_var_i32().ok()?),
            ValType::I64 => Val::I64(reader.read_var_i64().ok()?),
            _ => unreachable!(),
        });
        if !reader.eof() {
            return None;
        }
        pos = p.immediate.end;
    }
    (previous[pos..] == bytes[pos..]).then_some(values)
}

struct Lift<'a> {
    params: &'a [Parameter],
    next: usize,
}

impl Reencode for Lift<'_> {
    type Error = std::convert::Infallible;

    fn parse_import_section(
        &mut self,
        imports: &mut ImportSection,
        section: wasmparser::ImportSectionReader<'_>,
    ) -> Result<(), reencode::Error<Self::Error>> {
        reencode::utils::parse_import_section(self, imports, section)?;
        for p in self.params {
            imports.import(
                "trace",
                "constant",
                GlobalType {
                    val_type: p.ty,
                    mutable: false,
                    shared: false,
                },
            );
        }
        Ok(())
    }

    fn parse_instruction<'a>(
        &mut self,
        reader: &mut wasmparser::OperatorsReader<'a>,
    ) -> Result<Instruction<'a>, reencode::Error<Self::Error>> {
        let start = reader.original_position() as usize;
        if self
            .params
            .get(self.next)
            .is_some_and(|p| p.immediate.start == start + 1)
        {
            reader.read()?;
            self.next += 1;
            return Ok(Instruction::GlobalGet(self.next as u32 - 1));
        }
        reencode::utils::parse_instruction(self, reader)
    }
}
