use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufWriter, Write};

#[derive(Default)]
struct Trace {
    steps: u64,
    pcs: HashMap<u32, u64>,
    dynamic: HashMap<(u32, u32), (u64, u64)>,
    mmi: HashMap<(u32, u32), u64>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub fn start() {
    TRACE.with(|trace| *trace.borrow_mut() = Some(Trace::default()));
}

pub(crate) fn interpreter_step(pc: u32) {
    TRACE.with(|trace| {
        if let Some(trace) = trace.borrow_mut().as_mut() {
            trace.steps += 1;
            if trace.steps % 64 == 0 {
                *trace.pcs.entry(pc).or_default() += 1;
            }
        }
    });
}

pub(crate) fn interpreter_steps() -> Option<u64> {
    TRACE.with(|trace| trace.borrow().as_ref().map(|trace| trace.steps))
}

pub(crate) fn dynamic_fallback(target: u32, ret: u32, start_steps: u64) {
    TRACE.with(|trace| {
        if let Some(trace) = trace.borrow_mut().as_mut() {
            let (calls, steps) = trace.dynamic.entry((target, ret)).or_default();
            *calls += 1;
            *steps += trace.steps.saturating_sub(start_steps);
        }
    });
}

pub(crate) fn mmi(pc: u32, op: u32) {
    TRACE.with(|trace| {
        if let Some(trace) = trace.borrow_mut().as_mut() {
            *trace.mmi.entry((pc, op)).or_default() += 1;
        }
    });
}

pub fn report() {
    let Some(trace) = TRACE.with(|trace| trace.borrow_mut().take()) else { return };
    eprintln!("ee trace: {} interpreter steps, {} dynamic fallbacks, {} interpreted MMI", trace.steps,
        trace.dynamic.values().map(|(calls, _)| calls).sum::<u64>(), trace.mmi.values().sum::<u64>());
    let pcs = ranked(trace.pcs);
    for (pc, n) in pcs.iter().take(24) {
        eprintln!("ee interp pc {pc:08x} samples {n}");
    }
    if std::env::var_os("DL_EE_TRACE_ALL_PCS").is_some_and(|value| value == "1") {
        if let Err(error) = write_pc_profile(&pcs) {
            eprintln!("ee trace: cannot write dl-ee-pcs.txt: {error}");
        }
    }
    let mut dynamic: Vec<_> = trace.dynamic.into_iter().collect();
    dynamic.sort_unstable_by_key(|&(address, (calls, steps))| {
        (std::cmp::Reverse(steps), std::cmp::Reverse(calls), address)
    });
    for ((target, ret), (calls, steps)) in dynamic.into_iter().take(24) {
        eprintln!("ee dynamic target {target:08x} return {ret:08x} calls {calls}, inclusive interpreter steps {steps}");
    }
    for ((pc, op), n) in ranked(trace.mmi).into_iter().take(24) {
        eprintln!("ee mmi pc {pc:08x} op {op:08x} calls {n}");
    }
}

fn write_pc_profile(pcs: &[(u32, u64)]) -> std::io::Result<()> {
    let mut out = BufWriter::new(std::fs::File::create("dl-ee-pcs.txt")?);
    for (pc, n) in pcs {
        writeln!(out, "ee interp pc {pc:08x} samples {n}")?;
    }
    out.flush()
}

fn ranked<K: Ord>(counts: HashMap<K, u64>) -> Vec<(K, u64)> {
    let mut counts: Vec<_> = counts.into_iter().collect();
    counts.sort_unstable_by(|(ka, a), (kb, b)| b.cmp(a).then_with(|| ka.cmp(kb)));
    counts
}
