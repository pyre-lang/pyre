//! Answer `framework.py`'s question over a charon artefact: which functions can
//! reach application-level Python, and therefore a collection.
//!
//! Usage: `cargo run -p majit-translate --release --example gc-root-reachability -- <file.ullbc>...`
//!
//! The donor set is not a matter of taste; see `GC_JOIN_WITH` below.  For the
//! interpreter the answer is
//!
//! ```text
//! GC_JOIN_WITH=target/llbc/pyre-jit.ullbc,target/llbc/pyre-object.ullbc,target/llbc/majit-rlib.ullbc \
//!   ./target/release/examples/gc-root-reachability target/llbc/pyre-interpreter.ullbc
//! ```

use majit_translate::memory::gctransform::{framework, liveness};

const PYTHON_DISPATCH_SEEDS_REF: &[&str] = framework::PYTHON_DISPATCH_SEEDS;

/// Write one artefact's rows out, truncating the file on the first artefact
/// of the run and appending for every one after it.
///
/// The scan takes a list of artefacts and each has its own rows, so a plain
/// write leaves only the last artefact's -- and leaves it looking complete.
/// `opened` is what tells the first artefact from the rest.
fn write_rows(
    path: &str,
    rows: &str,
    opened: &mut std::collections::HashSet<String>,
) -> std::io::Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    if opened.insert(path.to_string()) {
        opts.write(true).create(true).truncate(true);
    } else {
        opts.append(true).create(true);
    }
    opts.open(path)?.write_all(rows.as_bytes())
}

/// Append rows, creating the file if needed, never truncating.
///
/// `write_rows` truncates on the first open in this process. Host-malloc
/// rows are collected across two subject processes: the gate script deletes
/// the file once, then each run appends. Truncating here would drop the
/// first subject's rows.
fn append_rows(path: &str, rows: &str) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(rows.as_bytes())
}

fn callgraph_key<'a>(cg: &'a framework::CallGraph, f: &'a liveness::Finding) -> &'a str {
    cg.keys
        .get(&f.func)
        .map(String::as_str)
        .unwrap_or(&f.func_name)
}

/// Locals without a Charon name are stored as `_{index}` (`scan`'s
/// `gc_locals`); those cannot be named by `with_roots!(ident…)`.
fn is_mir_temporary(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('_') else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn live_names_nameable(non_arg: &[String], arg: &[String]) -> bool {
    non_arg
        .iter()
        .chain(arg.iter())
        .all(|n| !is_mir_temporary(n))
}

fn last_path_segment(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

/// Sorted `,`-joined union of the finding's live names (`livevars_after_op`).
fn finding_live_marker(f: &liveness::Finding) -> String {
    let mut live: Vec<&str> = f
        .live_non_arg
        .iter()
        .chain(f.live_arg.iter())
        .map(String::as_str)
        .collect();
    live.sort_unstable();
    live.dedup();
    live.join(",")
}

fn host_malloc_inserted(llbc: &majit_charon_reader::Llbc, f: &liveness::Finding) -> bool {
    let want = format!(
        " gc_roots {} {} {}",
        last_path_segment(&f.callee_name),
        f.callee_ordinal,
        finding_live_marker(f)
    );
    llbc.fn_by_id(f.func)
        .is_some_and(|fd| fd.item_meta.attr_info.has_doc_comment(&want))
}

fn host_malloc_annotated(llbc: &majit_charon_reader::Llbc, f: &liveness::Finding) -> bool {
    llbc.fn_by_id(f.func)
        .is_some_and(|fd| fd.item_meta.attr_info.has_doc_comment(" gc_roots"))
}

/// [`liveness::fn_place`] of the fn that makes the call. `names` holds the
/// [`liveness::fn_names`] of each file read so far. `None` when no fn of that
/// name is written where the item is, as for one a macro names.
fn finding_fn_place(
    llbc: &majit_charon_reader::Llbc,
    f: &liveness::Finding,
    names: &mut std::collections::BTreeMap<String, Vec<(String, proc_macro2::LineColumn)>>,
) -> std::io::Result<Option<(usize, usize)>> {
    let Some(span) = llbc
        .fn_by_id(f.func)
        .and_then(|fd| llbc.span_data(&fd.item_meta.span))
        .filter(|span| llbc.file_path(u64::from(span.file_id)) == Some(f.file.as_str()))
    else {
        return Ok(None);
    };
    if !names.contains_key(&f.file) {
        let read = liveness::fn_names(&std::fs::read_to_string(&f.file)?)
            .ok_or_else(|| std::io::Error::other(format!("{} does not lex", f.file)))?;
        names.insert(f.file.clone(), read);
    }
    Ok(liveness::fn_place(
        &names[&f.file],
        last_path_segment(&f.func_name),
        span,
    ))
}

/// Last path segment of the `impl` self type for a method, else `None`.
///
/// `ItemMeta::name_path` renders the impl as `<Impl>` and drops the
/// receiver type; a later `#[gc_roots]` attribute needs that leaf to
/// find the method on the right `impl` block.
fn impl_self_leaf(llbc: &majit_charon_reader::Llbc, func: u64) -> Option<String> {
    let fd = llbc.fn_by_id(func)?;
    let seg = fd.item_meta.name.iter().rev().find(|s| s.is_impl())?;
    let ty = seg.impl_ty_skip_binder().or_else(|| {
        let id = seg.impl_trait_id()?;
        llbc.trait_impls_raw()
            .get(id as usize)?
            .get("impl_trait")?
            .get("generics")?
            .get("types")?
            .as_array()?
            .first()
    })?;
    impl_adt_leaf(llbc, ty)
}

fn impl_adt_leaf<'a>(
    llbc: &'a majit_charon_reader::Llbc,
    mut node: &'a serde_json::Value,
) -> Option<String> {
    for _ in 0..24 {
        if let Some(id) = node.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(pair) = node.get("Value").and_then(serde_json::Value::as_array) {
            node = pair.get(1)?;
            continue;
        }
        break;
    }
    let adt = node.get("Adt")?;
    if let Some(id) = adt.get("id").and_then(serde_json::Value::as_u64) {
        let path = llbc.type_by_id(id)?.item_meta.name_path_str();
        return Some(path.rsplit("::").next().unwrap_or(path).to_string());
    }
    if let Some(path) = adt
        .get("id")
        .and_then(|i| i.get("Path"))
        .and_then(serde_json::Value::as_str)
    {
        return Some(path.rsplit("::").next().unwrap_or(path).to_string());
    }
    None
}

/// Resident set size in MB, or `None` where the platform has no cheap answer.
///
/// A phase trace, not a budget: this run holds a multi-hundred-megabyte
/// artefact and builds several indexes over it, and which of those the peak
/// belongs to is not inferable from the total.  Off unless `GC_RSS_TRACE` is
/// set, and written to stderr, so the gate's stdout stays exactly what it was.
fn rss_mb() -> Option<u64> {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    let kb: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kb / 1024)
}

fn mark(label: &str) {
    if std::env::var_os("GC_RSS_TRACE").is_none() {
        return;
    }
    match rss_mb() {
        Some(mb) => eprintln!("[rss] {mb:6} MB  {label}"),
        None => eprintln!("[rss]      ?     {label}"),
    }
}

fn load_artefacts_parallel(
    paths: &[String],
    workspace_crates: &std::collections::HashSet<String>,
) -> Vec<(String, majit_charon_reader::Llbc, framework::CallGraph)> {
    if paths.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<(usize, u64)> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| (i, std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)))
        .collect();
    // Dispatch largest first so `pyre-interpreter.ullbc` starts immediately
    // while smaller artefacts finish on the remaining workers.
    order.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4)
        .min(paths.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<(majit_charon_reader::Llbc, framework::CallGraph)>>> =
        (0..paths.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next = &next;
            let order = &order;
            let slots = &slots;
            scope.spawn(move || {
                loop {
                    let pos = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(idx, _)) = order.get(pos) else {
                        break;
                    };
                    let path = &paths[idx];
                    let llbc = match majit_charon_reader::Llbc::load(path) {
                        Ok(l) => l,
                        Err(e) => {
                            eprintln!("{path}: {e:?}");
                            std::process::exit(1);
                        }
                    };
                    mark(&format!("loaded  {path}"));
                    let cg = framework::build_with_workspace_crates(&llbc, workspace_crates);
                    mark(&format!("graphed {path}"));
                    *slots[idx].lock().expect("loader slot lock") = Some((llbc, cg));
                }
            });
        }
    });

    paths
        .iter()
        .zip(slots)
        .map(|(path, slot)| {
            let (llbc, cg) = slot
                .into_inner()
                .expect("loader slot lock")
                .expect("all paths loaded");
            (path.clone(), llbc, cg)
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    mark("start");
    // A run that says it wrote and did not must not exit 0: the file it
    // named is what a consumer reads, and an absent one reads as no findings.
    let mut write_failed = false;
    let mut opened: std::collections::HashSet<String> = Default::default();
    if args.is_empty() {
        eprintln!("usage: gc-root-reachability <file.ullbc>...");
        std::process::exit(2);
    }
    // Artefacts whose call graph is joined in but whose bodies are not scanned.
    // One artefact is not one program: `pyre-jit.ullbc` carries the portal and
    // the blackhole but hardly any of the interpreter they hand control to, so
    // asked alone it answers that nothing reaches a collection.  Naming
    // `pyre-interpreter.ullbc` here is what makes that answer mean anything.
    // Donors are loaded once and their `Llbc` dropped: only the graph is kept,
    // because holding two multi-hundred-megabyte artefacts open at once is what
    // the memory goes to.
    //
    // `pyre-object.ullbc` is not optional either, and leaving it out fails
    // quietly rather than loudly.  `gc_hook::try_gc_alloc_collecting` --
    // the hook every host-side collecting allocation goes through -- occurs 16
    // times in `pyre-object.ullbc` and **zero** times in
    // `pyre-interpreter.ullbc` (a nonsense pattern scores zero in both, so the
    // search is not the thing that is broken).  Charon inlines only the callees
    // a crate reaches, and 1359 `pyre_object` bodies is not the whole crate.
    // Joined with `pyre-jit.ullbc` alone the run therefore reports that seed as
    // UNMATCHED and then answers, measured 2026-08-24 over the same artefacts:
    //
    // | | jit only | + pyre-object | + majit-rlib |
    // |---|---|---|---|
    // | can reach a collection | 5365 | 6856 | 6899 |
    // | brackets reaching NO collection | 262 | 3 | 3 |
    // | unbracketed collecting calls, live ref | 1331 | 2066 | 2066 |
    //
    // The middle row is the one that misleads: 262 `push_roots` brackets read
    // as protecting nothing, and every one of them was a false report of a
    // pointless bracket.  Only the two `standalone_*` seeds stay unmatched with
    // all three donors, and those are the no-GC-box test configuration, so
    // their absence from a production artefact is the correct answer.
    //
    // What did NOT move across the three runs: tier 1 (10 calls in 8 fns),
    // tier 1.5 (0), and frames carried across a collecting call (0).  The
    // move-hazard verdict is donor-independent; only the liveness backlog is
    // not.
    let donors: Vec<String> = std::env::var("GC_JOIN_WITH")
        .ok()
        .map(|v| {
            v.split(',')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    // Cargo workspace package names (`-` → `_`), from the gate script.
    // Absent or empty: no callee is external (`GraphAnalyzer.analyze_external_call`
    // is not applied).
    let workspace_crates: std::collections::HashSet<String> = std::env::var("GC_WORKSPACE_CRATES")
        .ok()
        .map(|v| {
            v.split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.trim().to_string())
                .collect()
        })
        .unwrap_or_default();
    let join_subjects =
        std::env::var_os("GC_JOIN_SUBJECTS").is_some_and(|v| !v.is_empty() && v != "0");
    let mut all_paths: Vec<String> = Vec::new();
    let mut seen_paths: std::collections::HashSet<&str> = Default::default();
    if join_subjects {
        for p in donors.iter().chain(args.iter()) {
            if seen_paths.insert(p.as_str()) {
                all_paths.push(p.clone());
            }
        }
    } else {
        for p in &donors {
            if seen_paths.insert(p.as_str()) {
                all_paths.push(p.clone());
            }
        }
        if args.len() == 1 && seen_paths.insert(args[0].as_str()) {
            all_paths.push(args[0].clone());
        }
    }
    let loaded = load_artefacts_parallel(&all_paths, &workspace_crates);
    let path_index: std::collections::HashMap<&str, usize> = loaded
        .iter()
        .enumerate()
        .map(|(i, (p, _, _))| (p.as_str(), i))
        .collect();
    let mut fallback_subject: Option<(String, majit_charon_reader::Llbc, framework::CallGraph)>;
    mark("all donors graphed");

    for path in &args {
        let subject_idx = path_index.get(path.as_str()).copied();
        let (llbc, cg, donor_graphs, donor_pairs): (
            &majit_charon_reader::Llbc,
            &framework::CallGraph,
            Vec<(&str, &framework::CallGraph)>,
            Vec<(&majit_charon_reader::Llbc, &framework::CallGraph)>,
        ) = if let Some(idx) = subject_idx {
            let donor_iter = loaded.iter().enumerate().filter(|(j, _)| {
                if join_subjects {
                    *j != idx
                } else {
                    donors.iter().any(|d| d == &loaded[*j].0)
                }
            });
            let mut dgraphs = Vec::new();
            let mut dpairs = Vec::new();
            for (_, (dp, dllbc, dcg)) in donor_iter {
                dgraphs.push((dp.as_str(), dcg));
                dpairs.push((dllbc, dcg));
            }
            (&loaded[idx].1, &loaded[idx].2, dgraphs, dpairs)
        } else {
            let loaded_subj =
                load_artefacts_parallel(std::slice::from_ref(path), &workspace_crates);
            fallback_subject = loaded_subj.into_iter().next();
            let (_, sllbc, scg) = fallback_subject.as_ref().expect("subject loaded");
            let mut dgraphs = Vec::new();
            let mut dpairs = Vec::new();
            for (dp, dllbc, dcg) in &loaded {
                dgraphs.push((dp.as_str(), dcg));
                dpairs.push((dllbc, dcg));
            }
            (sllbc, scg, dgraphs, dpairs)
        };
        let total = cg.names.len();
        println!("== {} ({} fun_decls) ==", llbc.crate_name(), total);
        // Which crates this artefact actually carries bodies for.  Charon
        // inlines the dependency graph, so one artefact is usually enough for
        // a cross-crate answer — but that has to be shown, not assumed.
        let mut per_crate: std::collections::BTreeMap<&str, usize> = Default::default();
        for name in cg.names.values() {
            per_crate
                .entry(name.split("::").next().unwrap_or("?"))
                .and_modify(|c| *c += 1)
                .or_insert(1);
        }
        let mut roots: Vec<(&&str, &usize)> = per_crate.iter().collect();
        roots.sort_by(|a, b| b.1.cmp(a.1));
        let shown: Vec<String> = roots
            .iter()
            .take(6)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!(
            "   crates with bodies   : {} ({}{})",
            per_crate.len(),
            shown.join(" "),
            if per_crate.len() > 6 { " …" } else { "" }
        );
        // Every question below — the seeds, the closure, the opaque taint — is
        // asked of the joined graph and the answer projected back onto this
        // artefact's ids, because the liveness scan walks *these* bodies.  With
        // no donors the join is a renumbering of `cg` and nothing changes.
        let mut parts: Vec<&framework::CallGraph> = vec![cg];
        parts.extend(donor_graphs.iter().map(|(_, g)| *g));
        let joined = framework::Joined::build(&parts);
        mark("joined graph built");
        for (donor, g) in &donor_graphs {
            println!(
                "   joined with          : {} ({} fun_decls)",
                donor,
                g.names.len()
            );
        }
        if !donor_graphs.is_empty() {
            println!(
                "   joined graph          : {} nodes; {} spelling(s) merged across artefacts, \
                 {} held apart as ambiguous",
                joined.graph.names.len(),
                joined.joined_names,
                joined.ambiguous_names
            );
        }
        // A seed that matches nothing empties half the closure silently, and
        // the name table is the only place to see why.  Substring, not the
        // anchored form the seeds use, so a near-miss spelling still shows up.
        if let Ok(pat) = std::env::var("GC_NAME_GREP") {
            let mut hits: Vec<&String> = joined
                .graph
                .names
                .values()
                .filter(|n| n.contains(&pat))
                .collect();
            hits.sort();
            println!("   names containing {pat:?}: {}", hits.len());
            for n in hits.iter().take(60) {
                println!("       {n}");
            }
        }
        // "Can this particular helper collect?" is the question every
        // adjudication of an opaque finding turns on, and a reachability bit
        // is worthless without the chain behind it.
        if let Ok(pat) = std::env::var("GC_PATH_FROM") {
            let (py0, _) = joined.graph.seeds_for(PYTHON_DISPATCH_SEEDS_REF);
            let col0 = joined.graph.collecting_seed_ids();
            let mut sd = py0;
            sd.extend(col0);
            let mut hits: Vec<(&u64, &String)> = joined
                .graph
                .names
                .iter()
                .filter(|(_, n)| n.contains(&pat))
                .collect();
            hits.sort_by_key(|(_, n)| n.as_str());
            for (id, n) in hits.iter().take(20) {
                match joined.graph.path_to(**id, &sd) {
                    Some(chain) => println!("   {n}\n       REACHES: {}", chain.join(" -> ")),
                    None => println!("   {n}\n       reaches no seed"),
                }
            }
        }
        println!(
            "   python-dispatch seeds : {}",
            joined.graph.seed_report(framework::PYTHON_DISPATCH_SEEDS)
        );
        println!(
            "   collecting-alloc seeds: {}",
            joined.graph.seed_report(framework::COLLECTING_SEEDS)
        );
        println!(
            "   safepoint seeds       : {}",
            joined.graph.seed_report(framework::SAFEPOINT_SEEDS)
        );
        let (jpy, _) = joined.graph.seeds_for(framework::PYTHON_DISPATCH_SEEDS);
        let jcol = joined.graph.collecting_seed_ids();
        let mut joined_seeds = jpy;
        joined_seeds.extend(jcol);
        let reach = joined.project(0, &joined.graph.reaching(&joined_seeds));
        // A wait outside the RUNNING census lets another mutator collect.
        // That justifies a bracket already open across the wait. It does not
        // enter `reach`: callers that hold a word across the wait stay out of
        // the unbracketed ratchet (`SAFEPOINT_SEEDS`).
        let (jsp, _) = joined.graph.seeds_for(framework::SAFEPOINT_SEEDS);
        let safepoint = joined.project(0, &joined.graph.reaching(&jsp));
        // CollectAnalyzer.analyze_simple_operation answers True for `malloc`
        // flavor gc. Host `alloc_nursery_typed` / `alloc_oldgen_typed` are
        // that malloc; this closure is reused for the "if host malloc
        // collected" scan and to justify `push_roots` brackets below.
        let mut host_malloc_seeds = joined_seeds.clone();
        host_malloc_seeds.extend(joined.graph.fixedsize_gc_malloc_ids());
        let host_malloc_reach = joined.project(0, &joined.graph.reaching(&host_malloc_seeds));
        mark("reachability closure done");
        // The seeds as *this* artefact spells them.  The tiering below compares
        // a finding's `callee_id`, which is an id in this artefact, so it needs
        // the local set; the closure above needs the joined one.
        let (py, _) = cg.seeds_for(framework::PYTHON_DISPATCH_SEEDS);
        let col = cg.collecting_seed_ids();
        let mut seeds = py;
        seeds.extend(col);
        println!(
            "   can reach a collection: {} / {} ({}%)",
            reach.len(),
            total,
            if total == 0 {
                0
            } else {
                reach.len() * 100 / total
            }
        );
        // What the join bought, so a run without donors is never mistaken for
        // the whole-program answer this one is.
        if !donor_graphs.is_empty() {
            let alone = cg.reaching(&seeds).len();
            println!(
                "       without the join  : {alone} / {total} — the join admits {} more",
                reach.len().saturating_sub(alone)
            );
        }
        println!(
            "   unresolved-callee fns : {} (call through fn-ptr / dyn / unresolved trait)",
            cg.indirect.len()
        );

        // Judge the hand-written brackets: a root scope can only be protecting
        // against a collection if its own function can reach one.  This is a
        // *necessary* condition, so a function that fails it holds a bracket
        // that nothing in this crate can justify.
        //
        // `CollectAnalyzer.analyze_simple_operation` answers True for
        // `malloc` / `malloc_varsize` with `flavor == 'gc'`. Host
        // `alloc_nursery_typed` / `alloc_oldgen_typed` are that malloc, so a
        // function in `host_malloc_reach` is also justified — the same set
        // `framework.py` `gct_direct_call` / `push_roots` would root across.
        //
        // `push_roots` opens the native source-level bracket. The translator's
        // separate `gc_push_roots` graph marker is later reduced to one
        // coloured frame per function, but that graph operation is not a Rust
        // callee in the extracted ULLBC and therefore does not belong here.
        let pin_ids: Vec<u64> = cg
            .names
            .iter()
            .filter(|(_, n)| n.ends_with("gc_roots::push_roots"))
            .map(|(&id, _)| id)
            .collect();
        if pin_ids.is_empty() {
            // Not a reason to stop: an artefact that brackets nothing is the
            // one most likely to hold defects, and the liveness scan below is
            // exactly what answers for it.
            println!("   (no gc_roots root-scope opener in this artefact's name table)");
        }
        let mut bracketed: Vec<u64> = cg
            .callees
            .iter()
            .filter(|(_, cs)| pin_ids.iter().any(|p| cs.contains(p)))
            .map(|(&id, _)| id)
            .collect();
        bracketed.sort_unstable();
        // An unresolved callee is undecidable *transitively*: a helper that
        // dispatches through a `global_hook!` function pointer makes every one
        // of its callers undecidable too, not just itself.  Without this the
        // "cannot reach a collection" bucket silently absorbs them.
        let opaque = joined.project(0, &joined.graph.reaching(&joined.graph.indirect));
        let (mut justified, mut undecidable, mut unjustified) = (0usize, 0usize, Vec::new());
        for id in &bracketed {
            if reach.contains(id) || safepoint.contains(id) || host_malloc_reach.contains(id) {
                justified += 1;
            } else if opaque.contains(id) {
                undecidable += 1;
            } else {
                unjustified.push(*id);
            }
        }
        let mut traits: Vec<(&String, &usize)> = cg.opaque.dyn_trait.iter().collect();
        traits.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let top: Vec<String> = traits
            .iter()
            .take(8)
            .map(|(n, c)| format!("{}={c}", n.rsplit("::").next().unwrap_or(n)))
            .collect();
        println!(
            "   opaque call census    : dyn-trait={} sites over {} traits, fn-value={}, unknown={}",
            traits.iter().map(|(_, c)| **c).sum::<usize>(),
            traits.len(),
            cg.opaque.fn_value,
            cg.opaque.unknown
        );
        let mut variants: Vec<(&&str, &usize)> = cg.opaque.by_variant.iter().collect();
        variants.sort_by(|a, b| b.1.cmp(a.1));
        println!(
            "       by charon spelling: {}",
            variants
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!("       top traits: {}", top.join(" "));
        if std::env::var("GC_OPAQUE_SOURCES").is_ok() {
            let src = framework::dynamic_call_sources(llbc);
            let mut rows: Vec<(&String, &usize)> = src.iter().collect();
            rows.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            println!("       fn-value callee sources:");
            for (label, count) in rows.iter().take(20) {
                println!("           {count:5}  {label}");
            }
        }
        println!(
            "   fns tainted by an unresolved callee (transitive): {} / {}",
            opaque.len(),
            total
        );
        println!(
            "   functions holding a push_roots bracket: {}",
            bracketed.len()
        );
        println!("       can reach a collection (justified) : {justified}");
        println!("       hold an unresolved call (undecided): {undecidable}");
        println!(
            "       cannot reach any collection        : {}",
            unjustified.len()
        );
        for id in unjustified.iter().take(40) {
            println!(
                "           {}",
                cg.names.get(id).map_or("?", String::as_str)
            );
        }
        if let Ok(path) = std::env::var("GC_UNJUSTIFIED_BRACKETS_JSON") {
            let rows = unjustified
                .iter()
                .map(|id| serde_json::json!({"func": cg.names.get(id)}).to_string() + "\n")
                .collect::<String>();
            if let Err(e) = write_rows(&path, &rows, &mut opened) {
                println!("       FAILED to write {path}: {e}");
                write_failed = true;
            }
        }
        if unjustified.len() > 40 {
            println!("           … and {} more", unjustified.len() - 40);
        }

        // The other direction, and the one that finds defects rather than
        // overhead: a call that can collect, a GC pointer live across it, and
        // no bracket anywhere in the function.
        // How far past a named callee the movable ranking looks.  0 is the
        // shipped behaviour and the one the gate's `tier 1.5` invariant was
        // recorded against; raising it is a measurement, not a new default.
        let movable_hops: u32 = std::env::var("GC_MOVABLE_HOPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        // Asked of the JOINED graph and projected back, the same way `reach` is:
        // `w_tuple_getitem` and most of the rest of the markers are declared in
        // this artefact but bodied in a donor, so resolving them against `cg`
        // alone answers with whatever subset happens to carry a body here.
        let movable_callees = joined.project(
            0,
            &liveness::movable_callee_ids(
                &joined.graph,
                liveness::MOVABLE_GC_MARKERS,
                movable_hops,
            ),
        );
        println!(
            "   movable-addressing callees at {movable_hops} hop(s): {} \
             ({} before the join)",
            movable_callees.len(),
            liveness::movable_callee_ids(cg, liveness::MOVABLE_GC_MARKERS, movable_hops).len()
        );
        let mut gc_tys = liveness::gc_ptr_type_ids(llbc);
        if gc_tys.is_empty() {
            println!("   (no PyObjectRef type id found — liveness scan skipped)");
            continue;
        }
        // `Option<PyObjectRef>` locals are the same word behind a tag.  Behind
        // an env var because the gate parses this output and its baseline was
        // recorded over bare `PyObjectRef` locals only.
        if std::env::var("GC_OPTION_REFS").is_ok() {
            let opt = liveness::gc_option_type_ids(llbc, &gc_tys);
            println!("   Option<PyObjectRef> type ids: {}", opt.len());
            gc_tys.extend(opt);
        }
        if std::env::var("GC_SLICE_ARGS").is_ok() {
            let slices = liveness::gc_slice_type_ids(llbc, &gc_tys);
            println!("   &[PyObjectRef] type ids: {}", slices.len());
            gc_tys.extend(slices);
        }
        let push_root_ids: std::collections::HashSet<u64> = pin_ids.iter().copied().collect();
        let mut conservative = reach.clone();
        conservative.extend(opaque.iter().copied());
        let scan_t0 = std::time::Instant::now();
        let ((found, stats), (found_conservative, stats_conservative), (found_host_malloc, _)) =
            std::thread::scope(|scope| {
                let h1 = scope.spawn(|| {
                    liveness::scan(
                        llbc,
                        cg,
                        &reach,
                        &push_root_ids,
                        &gc_tys,
                        &movable_callees,
                        &donor_pairs,
                    )
                });
                let h2 = scope.spawn(|| {
                    liveness::scan(
                        llbc,
                        cg,
                        &conservative,
                        &push_root_ids,
                        &gc_tys,
                        &movable_callees,
                        &donor_pairs,
                    )
                });
                let h3 = scope.spawn(|| {
                    liveness::scan(
                        llbc,
                        cg,
                        &host_malloc_reach,
                        &push_root_ids,
                        &gc_tys,
                        &movable_callees,
                        &donor_pairs,
                    )
                });
                (
                    h1.join().expect("resolved gc scan"),
                    h2.join().expect("opaque-folded gc scan"),
                    h3.join().expect("host-malloc gc scan"),
                )
            });
        mark(&format!(
            "scans 1-2 + host-malloc (gc locals, parallel) in {:.3}s",
            scan_t0.elapsed().as_secs_f64()
        ));
        println!(
            "   liveness scan: {} bodies; {} with a terminator this reader could not parse; \
             {} call(s) withheld as dominated by a push_roots",
            stats.bodies_scanned, stats.unparsed_terminator_bodies, stats.withheld_under_a_bracket
        );
        println!(
            "       and {} body/bodies with a statement this reader could not parse",
            stats.unparsed_statement_bodies
        );
        // What the `movable` columns below had to work with.  A zero says the
        // ranking never had an input, which is not the same answer as a clean
        // corpus and must not be read as one.
        println!(
            "       movable-argument supply: {} bodies hand {} GC pointer(s) to one",
            stats.bodies_with_movable_args, stats.movable_arg_locals
        );
        // The withheld figure above says a bracket dominates the call.  It does
        // not say the root the call needed is in that bracket, and nothing has
        // ever asked: `postprocess_double_check` asserts exactly this upstream,
        // after `shadowcolor.py` has run, whereas every bracket in this
        // artefact is hand-written and ungraded.  A bracket read as coverage
        // while pinning the wrong set is worse than no bracket, because it also
        // removes the call from the finding count above.
        println!(
            "       of those withheld: {} pin every live pointer, {} are SHORT a root, \
             {} could not be read",
            stats.withheld_bracket_covers,
            stats.withheld_bracket_short,
            stats.withheld_contents_opaque
        );
        // Overlapping root scopes are read rather than withheld, so this is a
        // measurement of how much of the unread set happens to be nested, not
        // of what nesting costs.  Behind an env var because the gate parses
        // this output by regex and every pattern there must match exactly once.
        if std::env::var("GC_NESTED_CENSUS").is_ok() {
            println!(
                "           nested-scope census: {} of {} bodies hold two live root \
                 scopes, and {} of the {} unread calls come from one",
                stats.bodies_with_nested_scopes,
                stats.bodies_scanned,
                stats.withheld_opaque_from_nested,
                stats.withheld_contents_opaque
            );
        }
        println!(
            "           of the SHORT, {} miss a root the body produced itself \
             (no caller's bracket can be covering those)",
            stats.withheld_bracket_short_body_local
        );
        println!(
            "           of the SHORT, {} miss a root this body later addresses \
             as a list/dict (a caller's pin cannot rescue those)",
            stats.withheld_bracket_short_movable
        );
        for sb in stats.short_brackets.iter().take(20) {
            println!(
                "           SHORT {}:{} {} -> {}  missing [{}]  body-local [{}]  movable [{}]  pinned [{}]",
                sb.file,
                sb.line,
                sb.func_name,
                sb.callee_name,
                sb.missing.join(", "),
                sb.missing_local.join(", "),
                sb.missing_movable.join(", "),
                sb.pinned.join(", ")
            );
        }
        if stats.short_brackets.len() > 20 {
            println!(
                "           ... and {} more (set GC_SHORT_BRACKETS_JSON to read them all)",
                stats.short_brackets.len() - 20
            );
        }
        // Item 11 of the GC advisory: a site that pins and then goes on using
        // the local it passed in, rather than the word the pin handed back.
        // `let _ = pin_root(x)` is the sanctioned spelling for a liveness-only
        // pin, and writing it asserts that x's kind never moves; the `movable`
        // column is that assertion checked.
        let by_pin: std::collections::BTreeMap<&str, usize> =
            stats
                .stale_pin_reads
                .iter()
                .fold(Default::default(), |mut m, r| {
                    *m.entry(r.pin_name.rsplit("::").next().unwrap_or("?"))
                        .or_default() += 1;
                    m
                });
        println!(
            "   pins whose argument the body still reads afterwards: {} ({} reading a local \
             later addressed as a list/dict)",
            stats.pin_arg_read_after, stats.pin_arg_read_after_movable
        );
        println!(
            "       by pin: {}",
            by_pin
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        for r in stats
            .stale_pin_reads
            .iter()
            .filter(|r| !r.movable.is_empty())
            .take(20)
        {
            println!(
                "           STALE-PIN {}:{} {} [{}]  movable [{}]  via {}",
                r.file,
                r.line,
                r.func_name,
                r.locals.join(", "),
                r.movable.join(", "),
                r.pin_name.rsplit("::").next().unwrap_or("?")
            );
        }
        // Two filters sit between the count above and the rows just printed:
        // only a non-empty `movable` column prints, and only the first 20 of
        // those. A run whose stale pins are all non-movable prints the count
        // and no rows at all, so say where the rest are — the short-bracket
        // block above owes and prints the same hint.
        let stale_pins_shown = stats
            .stale_pin_reads
            .iter()
            .filter(|r| !r.movable.is_empty())
            .count()
            .min(20);
        if stats.stale_pin_reads.len() > stale_pins_shown {
            println!(
                "           ... and {} more (set GC_STALE_PIN_JSON to read them all)",
                stats.stale_pin_reads.len() - stale_pins_shown
            );
        }
        if let Ok(path) = std::env::var("GC_STALE_PIN_JSON") {
            let mut out = String::new();
            for r in &stats.stale_pin_reads {
                let row = serde_json::json!({
                    "file": r.file, "line": r.line, "func": r.func_name,
                    "pin": r.pin_name, "locals": r.locals, "movable": r.movable,
                });
                out.push_str(&row.to_string());
                out.push('\n');
            }
            match write_rows(&path, &out, &mut opened) {
                Ok(()) => println!(
                    "       wrote {} stale-pin read(s) to {path}",
                    stats.stale_pin_reads.len()
                ),
                Err(e) => {
                    println!("       FAILED to write {path}: {e}");
                    write_failed = true;
                }
            }
        }
        // Why the unread brackets went unread.  Behind an env var for the same
        // reason as the nested-scope census: the gate matches this output by
        // regex.
        if let Ok(path) = std::env::var("GC_OPAQUE_JSON") {
            for (reason, n) in &stats.opaque_by_reason {
                println!("           unread because {reason}: {n} call(s)");
            }
            let mut out = String::new();
            for (func, file, reason, calls) in &stats.opaque_bodies {
                let row = serde_json::json!({
                    "func": func, "file": file, "reason": reason, "calls": calls,
                });
                out.push_str(&row.to_string());
                out.push('\n');
            }
            match write_rows(&path, &out, &mut opened) {
                Ok(()) => println!(
                    "       wrote {} unread bracket body/bodies to {path}",
                    stats.opaque_bodies.len()
                ),
                Err(e) => {
                    println!("       FAILED to write {path}: {e}");
                    write_failed = true;
                }
            }
        }
        if let Ok(path) = std::env::var("GC_SHORT_BRACKETS_JSON") {
            let mut out = String::new();
            for sb in &stats.short_brackets {
                let row = serde_json::json!({
                    "file": sb.file, "line": sb.line, "func": sb.func_name,
                    "callee": sb.callee_name,
                    "missing": sb.missing,
                    "missing_local": sb.missing_local,
                    "missing_movable": sb.missing_movable,
                    "pinned": sb.pinned,
                });
                out.push_str(&row.to_string());
                out.push('\n');
            }
            match write_rows(&path, &out, &mut opened) {
                Ok(()) => println!(
                    "       wrote {} short bracket(s) to {path}",
                    stats.short_brackets.len()
                ),
                Err(e) => {
                    println!("       FAILED to write {path}: {e}");
                    write_failed = true;
                }
            }
        }
        // The resolved graph is an *under*-approximation of what collects: a
        // call whose dispatch edge is unresolved is excluded, so a clean
        // resolved census is not a clean census.  Reported from the parallel
        // opaque-folded scan above, rather than let the difference go unsaid.
        if let Ok(path) = std::env::var("GC_CONSERVATIVE_JSON") {
            // Chain from the callee to the nearest function that itself holds
            // an unresolved call; null when the callee only reaches a
            // collection seed.  Cached per callee: many findings share one.
            let mut via_cache: std::collections::HashMap<u64, Option<Vec<String>>> =
                Default::default();
            let mut out = String::new();
            for f in &found_conservative {
                let via = via_cache
                    .entry(f.callee_id)
                    .or_insert_with(|| {
                        joined
                            .canonical_id(0, f.callee_id)
                            .and_then(|id| joined.graph.path_to(id, &joined.graph.indirect))
                    })
                    .clone();
                let indirect_root = via.as_ref().and_then(|c| c.last()).cloned();
                let row = serde_json::json!({
                    "file": f.file, "line": f.line, "func": f.func_name,
                    "callee": f.callee_name,
                    "movable": f.movable_use,
                    "live_non_arg": f.live_non_arg,
                    "live_arg": f.live_arg,
                    "via": via,
                    "indirect_root": indirect_root,
                });
                out.push_str(&row.to_string());
                out.push('\n');
            }
            match write_rows(&path, &out, &mut opened) {
                Ok(()) => println!(
                    "       wrote {} conservative finding(s) to {path}",
                    found_conservative.len()
                ),
                Err(e) => {
                    println!("       FAILED to write {path}: {e}");
                    write_failed = true;
                }
            }
        }
        let conservative_fns: std::collections::BTreeSet<&str> = found_conservative
            .iter()
            .map(|f| f.func_name.as_str())
            .collect();
        let mut by_fn: std::collections::BTreeMap<&str, Vec<&liveness::Finding>> =
            Default::default();
        for f in &found {
            by_fn.entry(f.func_name.as_str()).or_default().push(f);
        }
        let non_arg_fns: Vec<&&str> = by_fn
            .iter()
            .filter(|(_, v)| v.iter().any(|f| !f.live_non_arg.is_empty()))
            .map(|(k, _)| k)
            .collect();
        println!(
            "   unbracketed calls that can collect with a live PyObjectRef: {} in {} fn(s)",
            found.len(),
            by_fn.len()
        );
        // Named even at zero-count columns: the gate holds `unbracketed_calls`
        // and `tier15_calls` at zero, and a count without the site is not a
        // work item. Printed after the tally so `check-gc-root-brackets.py`
        // can still read that line positionally.
        let mut unbracketed_sites: Vec<&liveness::Finding> = found.iter().collect();
        unbracketed_sites.sort_by(|a, b| a.func_name.cmp(&b.func_name).then(a.line.cmp(&b.line)));
        for f in &unbracketed_sites {
            println!(
                "       unbracketed call: {}:{}  {}  across {}  live_non_arg={:?} live_arg={:?}",
                if f.file.is_empty() {
                    "<unknown>"
                } else {
                    f.file.as_str()
                },
                f.line,
                f.func_name,
                f.callee_name.rsplit("::").next().unwrap_or(&f.callee_name),
                f.live_non_arg,
                f.live_arg
            );
        }
        // Same resolved scan as above, with host `alloc_nursery_typed` /
        // `alloc_oldgen_typed` treated as collecting (computed in parallel
        // above). Those twins do not collect today; this line is the
        // "if host malloc collected" measurement.
        // `CollectAnalyzer.analyze_simple_operation` answers True for `malloc`
        // flavor gc. `host_malloc_reach` was built with the other reachability
        // closures above.
        let inserted_flags: Vec<bool> = found_host_malloc
            .iter()
            .map(|f| host_malloc_inserted(llbc, f))
            .collect();
        let annotated_flags: Vec<bool> = found_host_malloc
            .iter()
            .map(|f| host_malloc_annotated(llbc, f))
            .collect();
        let inserted_n = inserted_flags.iter().filter(|flag| **flag).count();
        let annotated_not_inserted = inserted_flags
            .iter()
            .zip(annotated_flags.iter())
            .filter(|(inserted, annotated)| **annotated && !**inserted)
            .count();
        let host_malloc_fns: std::collections::BTreeSet<&str> = found_host_malloc
            .iter()
            .zip(inserted_flags.iter())
            .filter(|(_, inserted)| !**inserted)
            .map(|(f, _)| f.func_name.as_str())
            .collect();
        println!(
            "   unbracketed calls if host malloc collected: {} in {} fn(s)",
            found_host_malloc.len() - inserted_n,
            host_malloc_fns.len()
        );
        println!("   inserted_by_table: {inserted_n}");
        println!("   annotated_not_inserted: {annotated_not_inserted}");
        // Named for the same reason as the unbracketed calls above.
        for (f, _) in found_host_malloc
            .iter()
            .zip(inserted_flags.iter().zip(annotated_flags.iter()))
            .filter(|(_, (inserted, annotated))| **annotated && !**inserted)
        {
            println!(
                "       annotated call: {}:{}  {}  across {}  live_non_arg={:?} live_arg={:?}",
                f.file, f.line, f.func_name, f.callee_name, f.live_non_arg, f.live_arg
            );
        }
        println!(
            "       counting unresolved dispatch as collecting too: {} in {} fn(s)",
            found_conservative.len(),
            conservative_fns.len()
        );
        // The conservative scan covers a superset of bodies, so its own
        // withheld and unparsed figures are the ones its finding count has to
        // be read against; quoting the resolved scan's line next to it would
        // pair a count with another scan's accounting.
        println!(
            "           over {} bodies; {} with an unparsable terminator, {} with an \
             unparsable statement; {} call(s) withheld under a push_roots",
            stats_conservative.bodies_scanned,
            stats_conservative.unparsed_terminator_bodies,
            stats_conservative.unparsed_statement_bodies,
            stats_conservative.withheld_under_a_bracket
        );
        println!(
            "       of which hold a NON-ARGUMENT live pointer: {} fn(s)",
            non_arg_fns.len()
        );
        // The findings as data rather than as a report.  The printed lines
        // above are shaped for a reader and are parsed positionally by
        // `scripts/check-gc-root-brackets.py`; a rewriter needs the site
        // itself -- which file, which line, which callee, and the names to
        // bracket -- and needs it to survive a change to the prose.
        if let Ok(path) = std::env::var("GC_FINDINGS_JSON") {
            let mut out = String::new();
            for f in &found {
                let row = serde_json::json!({
                    "file": f.file,
                    "line": f.line,
                    "func": f.func_name,
                    "callee": f.callee_name,
                    // Audit columns of `livevars_after_op` /
                    // moving-GC `get_livevars_for_roots`. The table uses
                    // the union; args used later stay in `live_arg`.
                    "live_non_arg": f.live_non_arg,
                    "live_arg": f.live_arg,
                    "movable_use": f.movable_use,
                });
                out.push_str(&row.to_string());
                out.push('\n');
            }
            match write_rows(&path, &out, &mut opened) {
                Ok(()) => println!("       wrote {} finding(s) to {path}", found.len()),
                // A report that says it wrote and did not is worse than one
                // that fails, so this is loud even though the scan itself
                // succeeded, and the run's exit status carries it too.
                Err(e) => {
                    println!("       FAILED to write {path}: {e}");
                    write_failed = true;
                }
            }
        }
        // Host-malloc column as data. The printed count above is parsed
        // positionally by the gate; a later insertion table needs the
        // site itself. Append-only: two subject processes share the path.
        if let Ok(path) = std::env::var("GC_HOST_MALLOC_JSON") {
            let subject = llbc.crate_name();
            let mut out = String::new();
            let mut names = std::collections::BTreeMap::new();
            for ((f, inserted), annotated) in found_host_malloc
                .iter()
                .zip(inserted_flags.iter())
                .zip(annotated_flags.iter())
            {
                let place = finding_fn_place(llbc, f, &mut names).unwrap_or_else(|e| {
                    println!("       FAILED to read {}: {e}", f.file);
                    write_failed = true;
                    None
                });
                let row = serde_json::json!({
                    "subject": subject,
                    "file": f.file,
                    "func": f.func_name,
                    "func_key": callgraph_key(cg, f),
                    "line": f.line,
                    "col": f.col,
                    "end_line": f.end_line,
                    "end_col": f.end_col,
                    "callee": f.callee_name,
                    "callee_ordinal": f.callee_ordinal,
                    "segment_calls": f.segment_calls,
                    "span_dups": f.span_dups,
                    "segment_span_dups": f.segment_span_dups,
                    "live_non_arg": f.live_non_arg,
                    "live_non_arg_types": f.live_non_arg_types,
                    "live_arg": f.live_arg,
                    "live_arg_types": f.live_arg_types,
                    "shadowed_live": f.shadowed_live,
                    "nameable": live_names_nameable(&f.live_non_arg, &f.live_arg),
                    "impl_self": impl_self_leaf(llbc, f.func),
                    "fn_index": place.map(|(index, _)| index),
                    "fn_count": place.map(|(_, count)| count),
                    "inserted": inserted,
                    "annotated": annotated,
                });
                out.push_str(&row.to_string());
                out.push('\n');
            }
            match append_rows(&path, &out) {
                Ok(()) => println!(
                    "       wrote {} host-malloc finding(s) to {path}",
                    found_host_malloc.len()
                ),
                Err(e) => {
                    println!("       FAILED to write {path}: {e}");
                    write_failed = true;
                }
            }
        }
        // Tier 1: the callee is *itself* a dispatch seed, so "this call runs
        // Python" needs no transitive argument.  Tier 2 reaches Python only
        // through further calls and is far likelier to be a false positive.
        let mut tier1: Vec<&liveness::Finding> = found
            .iter()
            .filter(|f| seeds.contains(&f.callee_id) && !f.live_non_arg.is_empty())
            .collect();
        tier1.sort_by(|a, b| a.func_name.cmp(&b.func_name).then(a.line.cmp(&b.line)));
        let t1_fns: std::collections::BTreeSet<&str> =
            tier1.iter().map(|f| f.func_name.as_str()).collect();
        println!(
            "       tier 1 (callee IS a dispatch seed): {} call(s) in {} fn(s)",
            tier1.len(),
            t1_fns.len()
        );
        if std::env::var("GC_LIVENESS_TIER1").is_ok() {
            for f in &tier1 {
                println!(
                    "           {}:{}  across {}  live: {:?}",
                    f.func_name,
                    f.line,
                    f.callee_name.rsplit("::").next().unwrap_or(""),
                    f.live_non_arg
                );
            }
        }
        // Tier 1.5: not a direct dispatch seed, but a live pointer that this
        // body later hands to a `list`/`dict` accessor — the shape both
        // confirmed defects in `list.index` and `mul` had.
        let mut tier15: Vec<&liveness::Finding> = found
            .iter()
            .filter(|f| !seeds.contains(&f.callee_id) && !f.movable_use.is_empty())
            .collect();
        tier15.sort_by(|a, b| a.func_name.cmp(&b.func_name).then(a.line.cmp(&b.line)));
        let t15_fns: std::collections::BTreeSet<&str> =
            tier15.iter().map(|f| f.func_name.as_str()).collect();
        println!(
            "       tier 1.5 (live ptr later addressed as list/dict): {} call(s) in {} fn(s)",
            tier15.len(),
            t15_fns.len()
        );
        for f in &tier15 {
            println!(
                "       tier 1.5 call: {}:{}  {}  across {}  movable-use={:?}",
                if f.file.is_empty() {
                    "<unknown>"
                } else {
                    f.file.as_str()
                },
                f.line,
                f.func_name,
                f.callee_name.rsplit("::").next().unwrap_or(&f.callee_name),
                f.movable_use
            );
        }
        let t15_conservative = found_conservative
            .iter()
            .filter(|f| !seeds.contains(&f.callee_id) && !f.movable_use.is_empty())
            .count();
        println!("       tier 1.5 counting unresolved dispatch too: {t15_conservative} call(s)");
        if std::env::var("GC_LIVENESS_TIER15").is_ok() {
            for f in &tier15 {
                println!(
                    "           {}:{}  across {}  movable-use: {:?}",
                    f.func_name,
                    f.line,
                    f.callee_name.rsplit("::").next().unwrap_or(""),
                    f.movable_use
                );
                match cg.path_to(f.callee_id, &seeds) {
                    Some(chain) => println!("               path: {}", chain.join(" -> ")),
                    None => println!("               path: (none — reached only via a seed alias)"),
                }
            }
        }
        let show: usize = std::env::var("GC_LIVENESS_SHOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        for name in non_arg_fns.iter().take(show) {
            // Every such call in the body, not the first one found.  A single
            // row per function hides a second unrooted use further down the
            // same body — and that is precisely the one a repair pass, working
            // from this list, then leaves behind.
            for f in by_fn[**name].iter().filter(|f| !f.live_non_arg.is_empty()) {
                println!(
                    "           {}:{}  across {}  live: {:?}",
                    name,
                    f.line,
                    f.callee_name.rsplit("::").next().unwrap_or(""),
                    f.live_non_arg
                );
            }
        }

        // The same question asked of the running frame.  A `PyObjectRef` has a
        // root stack to be pinned on; the frame is carried as a bare
        // `&mut PyFrame` no walker reaches, so the only repair is to re-read it
        // out of a `FrameAnchor` after the call.  That reload kills the stale
        // local at the call, so no bracket set is passed — a body that reloads
        // correctly simply has nothing live across the call to report.
        let frame_tys = liveness::frame_ptr_type_ids(llbc);
        if frame_tys.is_empty() {
            println!("   (no PyFrame pointer type id found — frame scan skipped)");
            continue;
        }
        let no_bracket: std::collections::HashSet<u64> = Default::default();
        // The frame has no list/dict-addressing call to rank by: a stale frame
        // is read back through `FrameAnchor`, not dereferenced as a container.
        let no_movable: std::collections::HashSet<u64> = Default::default();
        let frame_t0 = std::time::Instant::now();
        let ((frames, frame_stats), (frames_conservative, _)) = std::thread::scope(|scope| {
            let h1 = scope.spawn(|| {
                liveness::scan(
                    llbc,
                    cg,
                    &reach,
                    &no_bracket,
                    &frame_tys,
                    &no_movable,
                    &donor_pairs,
                )
            });
            let h2 = scope.spawn(|| {
                liveness::scan(
                    llbc,
                    cg,
                    &conservative,
                    &no_bracket,
                    &frame_tys,
                    &no_movable,
                    &donor_pairs,
                )
            });
            (
                h1.join().expect("resolved frame scan"),
                h2.join().expect("opaque-folded frame scan"),
            )
        });
        mark(&format!(
            "scans 3-4 (frame locals, parallel) in {:.3}s",
            frame_t0.elapsed().as_secs_f64()
        ));
        let frame_fns: std::collections::BTreeSet<&str> =
            frames.iter().map(|f| f.func_name.as_str()).collect();
        println!(
            "   frame carried across a call that can collect: {} in {} fn(s)",
            frames.len(),
            frame_fns.len()
        );
        println!(
            "       counting unresolved dispatch as collecting too: {} call(s)",
            frames_conservative.len()
        );
        println!(
            "           over {} bodies; {} with an unparsable terminator, {} with an \
             unparsable statement",
            frame_stats.bodies_scanned,
            frame_stats.unparsed_terminator_bodies,
            frame_stats.unparsed_statement_bodies
        );
        // The frame reaches the callee as an argument in most of these, and an
        // argument goes just as stale as any other local here (the module
        // header records why upstream can drop them and pyre cannot).  Both
        // columns are therefore hazards; they are split only because a frame
        // the call does not even see is the more obviously wrong shape.
        let mut frame_tier1: Vec<&liveness::Finding> = frames
            .iter()
            .filter(|f| seeds.contains(&f.callee_id))
            .collect();
        frame_tier1.sort_by(|a, b| a.func_name.cmp(&b.func_name).then(a.line.cmp(&b.line)));
        let ft1_fns: std::collections::BTreeSet<&str> =
            frame_tier1.iter().map(|f| f.func_name.as_str()).collect();
        println!(
            "       tier 1 (callee IS a dispatch seed): {} call(s) in {} fn(s)",
            frame_tier1.len(),
            ft1_fns.len()
        );
        if let Ok(filter) = std::env::var("GC_FRAME_SCAN") {
            // A whole-crate list is not a work item; the filter is how a
            // surface (`OpcodeStepExecutor`, say) is cut out of it and read.
            // The resolved rows are marked, so the ones only the conservative
            // scan finds — a body whose dispatch this reader cannot follow —
            // are adjudicated as the weaker claim they are rather than read
            // beside the others.
            let resolved: std::collections::HashSet<(u64, u64, u64)> = frames
                .iter()
                .map(|f| (f.func, f.line, f.callee_id))
                .collect();
            for f in &frames_conservative {
                if !filter.is_empty() && !f.func_name.contains(&filter) {
                    continue;
                }
                let mark = if resolved.contains(&(f.func, f.line, f.callee_id)) {
                    "resolved"
                } else {
                    "opaque  "
                };
                println!(
                    "           [{mark}] {}:{}  across {}  live: {:?} arg: {:?}",
                    f.func_name,
                    f.line,
                    f.callee_name.rsplit("::").next().unwrap_or(""),
                    f.live_non_arg,
                    f.live_arg
                );
            }
        }
    }
    if write_failed {
        std::process::exit(1);
    }
}
