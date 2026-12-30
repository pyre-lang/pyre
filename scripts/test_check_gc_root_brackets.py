from __future__ import annotations

import importlib.util
import io
import pathlib
import unittest
from contextlib import redirect_stdout


SCRIPT = pathlib.Path(__file__).with_name("check-gc-root-brackets.py")
SPEC = importlib.util.spec_from_file_location("check_gc_root_brackets", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)

# After `register_module` supplies a PyObjectRef id, liveness prints
# but the crate has no PyFrame, so the frame scan is omitted.
MODULE_NO_FRAME = """\
== pyre_module (290 fun_decls) ==
   collecting-alloc seeds: 10 seed function(s); UNMATCHED patterns: ["majit_gc::standalone_alloc_nursery_collecting_typed_rooted"]
        cannot reach any collection        : 0
       of those withheld: 4 pin every live pointer, 1 are SHORT a root, 2 could not be read
   pins whose argument the body still reads afterwards: 0 (0 reading a local later addressed as a list/dict)
   unbracketed calls that can collect with a live PyObjectRef: 1 in 1 fn
   unbracketed calls if host malloc collected: 6 in 2 fn
   inserted_by_table: 0
   annotated_not_inserted: 0
       counting unresolved dispatch as collecting too: 3 in 2 fn(s)
       tier 1 (callee IS a dispatch seed): 0 call(s) in 0 fn
       tier 1.5 (live ptr later addressed as list/dict): 0 call(s) in 0 fn
       tier 1.5 counting unresolved dispatch too: 5 call(s)
   (no PyFrame pointer type id found — frame scan skipped)
"""

# Trimmed from a pyre-interpreter report whose frame scan ran.  Detail rows
# are omitted; every counted line is verbatim.
INTERPRETER_WITH_FRAMES = """\
== pyre_interpreter (34114 fun_decls) ==
   collecting-alloc seeds: 11 seed function(s); UNMATCHED patterns: ["majit_gc::standalone_alloc_nursery_collecting_typed_rooted", "majit_gc::standalone_alloc_fast_nursery_collecting_typed_rooted", "majit_gc::standalone_alloc_fast_nursery_collecting_typed_roots"]
       cannot reach any collection        : 10
       of those withheld: 4396 pin every live pointer, 297 are SHORT a root, 298 could not be read
   pins whose argument the body still reads afterwards: 4 (0 reading a local later addressed as a list/dict)
   unbracketed calls that can collect with a live PyObjectRef: 1 in 1 fn(s)
   unbracketed calls if host malloc collected: 9 in 4 fn(s)
   inserted_by_table: 0
   annotated_not_inserted: 0
       counting unresolved dispatch as collecting too: 7452 in 1629 fn(s)
       tier 1 (callee IS a dispatch seed): 0 call(s) in 0 fn(s)
       tier 1.5 (live ptr later addressed as list/dict): 0 call(s) in 0 fn(s)
       tier 1.5 counting unresolved dispatch too: 3567 call(s)
   frame carried across a call that can collect: 2 in 2 fn(s)
       counting unresolved dispatch as collecting too: 37 call(s)
       tier 1 (callee IS a dispatch seed): 0 call(s) in 0 fn(s)
"""

# Trimmed from a pyre-module report.  No PyFrame id, so the frame scan is omitted.
MODULE_WITH_LIVENESS = """\
== pyre_module (13323 fun_decls) ==
   collecting-alloc seeds: 11 seed function(s); UNMATCHED patterns: ["majit_gc::standalone_alloc_nursery_collecting_typed_rooted", "majit_gc::standalone_alloc_fast_nursery_collecting_typed_rooted", "majit_gc::standalone_alloc_fast_nursery_collecting_typed_roots"]
       cannot reach any collection        : 0
       of those withheld: 1404 pin every live pointer, 131 are SHORT a root, 106 could not be read
   pins whose argument the body still reads afterwards: 0 (0 reading a local later addressed as a list/dict)
   unbracketed calls that can collect with a live PyObjectRef: 3 in 2 fn(s)
   unbracketed calls if host malloc collected: 5 in 3 fn(s)
   inserted_by_table: 0
   annotated_not_inserted: 0
       counting unresolved dispatch as collecting too: 3479 in 482 fn(s)
       tier 1 (callee IS a dispatch seed): 0 call(s) in 0 fn(s)
       tier 1.5 (live ptr later addressed as list/dict): 0 call(s) in 0 fn(s)
       tier 1.5 counting unresolved dispatch too: 832 call(s)
   (no PyFrame pointer type id found — frame scan skipped)
"""

# The scan bailed out before any liveness line, but the older totals are
# still present.  The columns that scan would have printed are zero.
SKIPPED_LIVENESS_WITH_CALLS = """\
== pyre_module (282 fun_decls) ==
   collecting-alloc seeds: 10 seed function(s); UNMATCHED patterns: ["x"]
        cannot reach any collection        : 0
    (no PyObjectRef type id found — liveness scan skipped)
   unbracketed calls that can collect with a live PyObjectRef: 0 in 0 fn
       tier 1 (callee IS a dispatch seed): 0 call(s) in 0 fn
       tier 1.5 (live ptr later addressed as list/dict): 0 call(s) in 0 fn
   (no PyFrame pointer type id found — frame scan skipped)
"""

SKIPPED_LIVENESS = """\
== pyre_module (282 fun_decls) ==
   collecting-alloc seeds: 10 seed function(s); UNMATCHED patterns: ["x"]
        cannot reach any collection        : 0
    (no PyObjectRef type id found — liveness scan skipped)
"""


class GcRootParseTests(unittest.TestCase):
    def test_module_without_frames_is_zero_frames_not_a_shape_error(self) -> None:
        got = CHECKER.parse(MODULE_NO_FRAME)
        self.assertEqual(got["unbracketed_calls"], 1)
        self.assertEqual(got["unbracketed_if_host_malloc_collects"], 6)
        self.assertEqual(got["unbracketed_if_host_malloc_collects_fns"], 2)
        self.assertEqual(got["inserted_by_table"], 0)
        self.assertEqual(got["annotated_not_inserted"], 0)
        self.assertEqual(got["frames_across_collecting"], 0)
        self.assertEqual(got["frame_tier1_calls"], 0)
        self.assertEqual(got["frames_unresolved_calls"], 0)

    def test_skipped_liveness_is_still_a_shape_error(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            CHECKER.parse(SKIPPED_LIVENESS)
        self.assertIn("unbracketed_calls", str(raised.exception))

    def test_skipped_liveness_zeros_the_new_columns(self) -> None:
        got = CHECKER.parse(SKIPPED_LIVENESS_WITH_CALLS)
        self.assertEqual(got["short_brackets"], 0)
        self.assertEqual(got["unread_brackets"], 0)
        self.assertEqual(got["stale_pins"], 0)
        self.assertEqual(got["unresolved_collecting_calls"], 0)
        self.assertEqual(got["unresolved_collecting_calls_fns"], 0)
        self.assertEqual(got["unbracketed_if_host_malloc_collects"], 0)
        self.assertEqual(got["unbracketed_if_host_malloc_collects_fns"], 0)
        self.assertEqual(got["inserted_by_table"], 0)
        self.assertEqual(got["annotated_not_inserted"], 0)
        self.assertEqual(got["tier15_unresolved_calls"], 0)
        self.assertEqual(got["frames_unresolved_calls"], 0)
        self.assertEqual(got["unbracketed_calls"], 0)

    def test_module_is_a_subject(self) -> None:
        self.assertTrue(any("pyre-module" in path for path in CHECKER.SUBJECTS))

    def test_site_lines_name_unbracketed_and_tier15_calls(self) -> None:
        report = INTERPRETER_WITH_FRAMES + (
            "       unbracketed call: pyre/pyre-interpreter/src/module/_codecs/mod.rs:701"
            "  pyre_interpreter::module::_codecs::register_builtin_error_handlers"
            "  across codec_error_registry  live_non_arg=['w_handler'] live_arg=[]\n"
            "       unbracketed call: pyre/pyre-interpreter/src/baseobjspace.rs:16445"
            "  pyre_interpreter::baseobjspace::object_setattr"
            "  across mutated  live_non_arg=['obj'] live_arg=[]\n"
            "       tier 1.5 call: pyre/pyre-interpreter/src/module/_codecs/mod.rs:701"
            "  pyre_interpreter::module::_codecs::register_builtin_error_handlers"
            "  across codec_error_registry  movable-use=['w_handler']\n"
            "       annotated call: pyre/pyre-module/src/module/_ctypes/metaclass.rs:3029"
            "  pyre_module::module::_ctypes::metaclass::pointer_init_stginfo"
            "  across pyre_interpreter::baseobjspace::lookup_in_type"
            "  live_non_arg=['cls'] live_arg=[]\n"
        )
        got = CHECKER.parse(report)
        self.assertEqual(
            got["unbracketed_sites"],
            [
                (
                    "pyre_interpreter::module::_codecs::register_builtin_error_handlers"
                    "  across codec_error_registry"
                    "  at pyre/pyre-interpreter/src/module/_codecs/mod.rs:701"
                ),
                (
                    "pyre_interpreter::baseobjspace::object_setattr"
                    "  across mutated"
                    "  at pyre/pyre-interpreter/src/baseobjspace.rs:16445"
                ),
            ],
        )
        self.assertEqual(
            got["tier15_sites"],
            [
                (
                    "pyre_interpreter::module::_codecs::register_builtin_error_handlers"
                    "  across codec_error_registry"
                    "  at pyre/pyre-interpreter/src/module/_codecs/mod.rs:701"
                ),
            ],
        )
        self.assertEqual(
            got["annotated_sites"],
            [
                (
                    "pyre_module::module::_ctypes::metaclass::pointer_init_stginfo"
                    "  across pyre_interpreter::baseobjspace::lookup_in_type"
                    "  at pyre/pyre-module/src/module/_ctypes/metaclass.rs:3029"
                ),
            ],
        )

    def test_compare_prints_sites_on_fail(self) -> None:
        got = measured(
            tier15_calls=1,
            annotated_sites=["h  across lookup_in_type  at c.rs:3"],
            unbracketed_calls=2,
            unbracketed_sites=[
                "f  across codec_error_registry  at a.rs:1",
                "g  across mutated  at b.rs:2",
            ],
            tier15_sites=["f  across codec_error_registry  at a.rs:1"],
        )
        want = measured()
        text, rc = run_compare(got, want)
        self.assertEqual(rc, 1)
        self.assertIn("across codec_error_registry  at a.rs:1", text)
        self.assertIn("across mutated  at b.rs:2", text)
        self.assertIn("across lookup_in_type  at c.rs:3", text)
        self.assertNotIn("unbracketed_sites", text)
        self.assertNotIn("tier15_sites", text)
        self.assertNotIn("annotated_sites", text)


class RealReportParseTests(unittest.TestCase):
    def test_interpreter_with_frames_parses_each_new_column(self) -> None:
        got = CHECKER.parse(INTERPRETER_WITH_FRAMES)
        self.assertEqual(got["short_brackets"], 297)
        self.assertEqual(got["unread_brackets"], 298)
        self.assertEqual(got["stale_pins"], 4)
        self.assertEqual(got["unresolved_collecting_calls"], 7452)
        self.assertEqual(got["unresolved_collecting_calls_fns"], 1629)
        self.assertEqual(got["unbracketed_if_host_malloc_collects"], 9)
        self.assertEqual(got["unbracketed_if_host_malloc_collects_fns"], 4)
        self.assertEqual(got["inserted_by_table"], 0)
        self.assertEqual(got["annotated_not_inserted"], 0)
        self.assertEqual(got["tier15_unresolved_calls"], 3567)
        self.assertEqual(got["frames_unresolved_calls"], 37)
        self.assertEqual(got["frames_across_collecting"], 2)
        self.assertEqual(got["frame_tier1_calls"], 0)
        self.assertEqual(got["tier1_calls"], 0)
        self.assertEqual(got["tier15_calls"], 0)

    def test_module_without_frames_parses_each_new_column(self) -> None:
        got = CHECKER.parse(MODULE_WITH_LIVENESS)
        self.assertEqual(got["short_brackets"], 131)
        self.assertEqual(got["unread_brackets"], 106)
        self.assertEqual(got["stale_pins"], 0)
        self.assertEqual(got["unresolved_collecting_calls"], 3479)
        self.assertEqual(got["unresolved_collecting_calls_fns"], 482)
        self.assertEqual(got["unbracketed_if_host_malloc_collects"], 5)
        self.assertEqual(got["unbracketed_if_host_malloc_collects_fns"], 3)
        self.assertEqual(got["inserted_by_table"], 0)
        self.assertEqual(got["annotated_not_inserted"], 0)
        self.assertEqual(got["tier15_unresolved_calls"], 832)
        self.assertEqual(got["frames_unresolved_calls"], 0)
        self.assertEqual(got["frames_across_collecting"], 0)
        self.assertEqual(got["frame_tier1_calls"], 0)
        self.assertEqual(got["unbracketed_calls"], 3)

    def test_new_columns_sum_across_subjects(self) -> None:
        merged = CHECKER.merge_counts(
            CHECKER.parse(INTERPRETER_WITH_FRAMES),
            CHECKER.parse(MODULE_WITH_LIVENESS),
        )
        self.assertEqual(merged["short_brackets"], 297 + 131)
        self.assertEqual(merged["unread_brackets"], 298 + 106)
        self.assertEqual(merged["stale_pins"], 4)
        self.assertEqual(merged["unresolved_collecting_calls"], 7452 + 3479)
        self.assertEqual(merged["unresolved_collecting_calls_fns"], 1629 + 482)
        self.assertEqual(merged["unbracketed_if_host_malloc_collects"], 9 + 5)
        self.assertEqual(merged["unbracketed_if_host_malloc_collects_fns"], 4 + 3)
        self.assertEqual(merged["annotated_not_inserted"], 0)
        self.assertEqual(merged["tier15_unresolved_calls"], 3567 + 832)
        self.assertEqual(merged["frames_unresolved_calls"], 37)


def measured(**overrides: object) -> dict:
    got: dict = {
        "base": "a" * 40,
        "unmatched_seeds": [
            "majit_gc::standalone_alloc_nursery_collecting_typed_rooted",
        ],
        "brackets_reaching_no_collection": 1,
        "short_brackets": 10,
        "unread_brackets": 11,
        "stale_pins": 2,
        "unbracketed_calls": 4,
        "unbracketed_calls_fns": 3,
        "unbracketed_if_host_malloc_collects": 12,
        "unbracketed_if_host_malloc_collects_fns": 5,
        "annotated_not_inserted": 0,
        "unresolved_collecting_calls": 20,
        "unresolved_collecting_calls_fns": 6,
        "tier1_calls": 0,
        "tier1_calls_fns": 0,
        "tier15_calls": 0,
        "tier15_calls_fns": 0,
        "tier15_unresolved_calls": 7,
        "frames_across_collecting": 1,
        "frames_across_collecting_fns": 1,
        "frames_unresolved_calls": 8,
        "frame_tier1_calls": 0,
        "frame_tier1_calls_fns": 0,
    }
    got.update(overrides)
    return got


def run_compare(got: dict, want: dict) -> tuple[str, int]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = CHECKER.compare(got, want)
    return buf.getvalue(), rc


class GateTests(unittest.TestCase):
    def test_rise_over_moved_base_fails(self) -> None:
        got = measured(base="b" * 40, short_brackets=8)
        want = measured(base="a" * 40, short_brackets=3)
        text, rc = run_compare(got, want)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL", text)
        self.assertIn("short_brackets rose 3 -> 8", text)
        self.assertIn("Root the new call", text)
        self.assertIn("--update", text)
        self.assertIn("NOTE:", text)
        self.assertNotIn("WARN", text)

    def test_unrecorded_key_is_reported_and_fails(self) -> None:
        got = measured(short_brackets=999)
        want = measured()
        del want["short_brackets"]
        text, rc = run_compare(got, want)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL", text)
        self.assertRegex(text, r"short_brackets\s+999\s+\(unrecorded\)")
        self.assertIn("short_brackets is 999 (unrecorded)", text)
        self.assertNotIn("rose", text)

    def test_tier15_calls_above_zero_fails_as_invariant(self) -> None:
        # Equal to the baseline, so a ratchet would let it through.
        got = measured(tier15_calls=4)
        want = measured(tier15_calls=4)
        text, rc = run_compare(got, want)
        self.assertEqual(rc, 1)
        self.assertIn("tier15_calls is 4", text)
        self.assertIn("held at zero", text)

    def test_annotated_not_inserted_above_zero_fails_as_invariant(self) -> None:
        got = measured(annotated_not_inserted=2)
        want = measured(annotated_not_inserted=2)
        text, rc = run_compare(got, want)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL", text)
        self.assertIn("annotated_not_inserted is 2", text)
        self.assertIn("held at zero", text)

    def test_run_one_counts_option_refs_and_slice_args(self) -> None:
        seen: dict = {}

        class Proc:
            returncode = 0
            stdout = "report"
            stderr = ""

        def fake_run(*_args, **kwargs):
            seen["env"] = kwargs["env"]
            return Proc()

        original = CHECKER.subprocess.run
        CHECKER.subprocess.run = fake_run
        try:
            report = CHECKER.run_one("subj.ullbc", ["donor.ullbc"], "crate_a,crate_b")
        finally:
            CHECKER.subprocess.run = original
        self.assertEqual(report, "report")
        self.assertEqual(seen["env"]["GC_OPTION_REFS"], "1")
        self.assertEqual(seen["env"]["GC_SLICE_ARGS"], "1")
        self.assertEqual(seen["env"]["GC_JOIN_WITH"], "donor.ullbc")
        self.assertEqual(seen["env"]["GC_WORKSPACE_CRATES"], "crate_a,crate_b")
        self.assertNotIn("GC_ROOTS_TABLE", seen["env"])

    def test_split_subject_reports_matches_individual_parses(self) -> None:
        combined = INTERPRETER_WITH_FRAMES + "\n" + MODULE_WITH_LIVENESS
        sections = CHECKER.split_subject_reports(combined)
        self.assertEqual(len(sections), 2)
        self.assertEqual(CHECKER.parse(sections[0]), CHECKER.parse(INTERPRETER_WITH_FRAMES))
        self.assertEqual(CHECKER.parse(sections[1]), CHECKER.parse(MODULE_WITH_LIVENESS))

    def test_run_many_sets_join_subjects_and_all_llbc(self) -> None:
        seen: dict = {}

        class Proc:
            returncode = 0
            stdout = "multi-report"
            stderr = ""

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            seen["env"] = kwargs["env"]
            return Proc()

        original = CHECKER.subprocess.run
        CHECKER.subprocess.run = fake_run
        try:
            report = CHECKER.run_many(
                ["interp.ullbc", "mod.ullbc"],
                ["rlib.ullbc", "obj.ullbc", "interp.ullbc", "mod.ullbc", "jit.ullbc"],
                "crate_a,crate_b",
            )
        finally:
            CHECKER.subprocess.run = original
        self.assertEqual(report, "multi-report")
        self.assertEqual(seen["cmd"][1:], ["interp.ullbc", "mod.ullbc"])
        self.assertEqual(seen["env"]["GC_JOIN_SUBJECTS"], "1")
        self.assertEqual(
            seen["env"]["GC_JOIN_WITH"],
            "rlib.ullbc,obj.ullbc,interp.ullbc,mod.ullbc,jit.ullbc",
        )
        self.assertEqual(seen["env"]["GC_OPTION_REFS"], "1")
        self.assertEqual(seen["env"]["GC_SLICE_ARGS"], "1")
        self.assertEqual(seen["env"]["GC_WORKSPACE_CRATES"], "crate_a,crate_b")

    def test_run_analysis_merges_single_multi_subject_invocation(self) -> None:
        import tempfile

        calls: list[tuple] = []
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            example = root / "gc-root-reachability"
            example.write_text("", encoding="utf-8")
            llbc = []
            for name in ("a.ullbc", "b.ullbc", "c.ullbc"):
                p = root / name
                p.write_text("{}", encoding="utf-8")
                llbc.append(name)

            def fake_run_many(subjects, all_llbc, crates, host_malloc_json=None):
                calls.append((subjects, all_llbc, crates, host_malloc_json))
                return INTERPRETER_WITH_FRAMES + "\n" + MODULE_WITH_LIVENESS

            orig_root = CHECKER.ROOT
            orig_example = CHECKER.EXAMPLE
            orig_llbc = CHECKER.LLBC
            orig_subjects = CHECKER.SUBJECTS
            orig_crates = CHECKER.workspace_crates
            orig_run_many = CHECKER.run_many
            CHECKER.ROOT = root
            CHECKER.EXAMPLE = example
            CHECKER.LLBC = tuple(llbc)
            CHECKER.SUBJECTS = ("b.ullbc", "c.ullbc")
            CHECKER.workspace_crates = lambda: "crate_a"
            CHECKER.run_many = fake_run_many
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    got = CHECKER.run_analysis()
            finally:
                CHECKER.ROOT = orig_root
                CHECKER.EXAMPLE = orig_example
                CHECKER.LLBC = orig_llbc
                CHECKER.SUBJECTS = orig_subjects
                CHECKER.workspace_crates = orig_crates
                CHECKER.run_many = orig_run_many

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ["b.ullbc", "c.ullbc"])
        self.assertEqual(calls[0][1], llbc)
        p1 = CHECKER.parse(INTERPRETER_WITH_FRAMES)
        p2 = CHECKER.parse(MODULE_WITH_LIVENESS)
        p1.pop("inserted_by_table", None)
        p2.pop("inserted_by_table", None)
        expected = CHECKER.merge_counts(p1, p2)
        self.assertEqual(got, expected)

    def test_table_row_impl_method_keeps_fn_ident_and_impl_self(self) -> None:
        row = CHECKER.table_row(
            {
                "file": "pyre/pyre-module/src/module/_random/mod.rs",
                "func": "pyre_module::module::_random::<Impl>::__new__",
                "func_key": "pyre_module::module::_random::<Impl>::__new__@167",
                "impl_self": "W_Random",
                "callee": "pyre_interpreter::typedef::check_user_subclass",
                "callee_ordinal": 0,
                "segment_calls": 1,
                "live_non_arg": ["cls", "w_anything"],
                "line": 177,
                "col": 8,
            }
        )
        self.assertEqual(row["fn_ident"], "__new__")
        self.assertEqual(row["impl_self"], "W_Random")
        mmap_row = CHECKER.table_row(
            {
                "file": "pyre/pyre-module/src/module/mmap/interp_mmap.rs",
                "func": "pyre_module::module::mmap::interp_mmap::<Impl>::acquire",
                "func_key": "pyre_module::module::mmap::interp_mmap::<Impl>::acquire@852",
                "impl_self": "MmapPattern",
                "callee": "pyre_interpreter::builtins::acquire_readbuf",
                "callee_ordinal": 0,
                "segment_calls": 1,
                "live_non_arg": ["obj"],
                "line": 857,
                "col": 8,
            }
        )
        self.assertEqual(mmap_row["fn_ident"], "acquire")
        self.assertEqual(mmap_row["impl_self"], "MmapPattern")


def table_src(**overrides: object) -> dict:
    row: dict = {
        "file": "a.rs",
        "func": "crate::f",
        "func_key": "crate::f",
        "impl_self": None,
        "callee": "crate::foo",
        "callee_ordinal": 0,
        "segment_calls": 1,
        "segment_span_dups": 1,
        "nameable": True,
        "live_non_arg": ["y"],
        "live_non_arg_types": [CHECKER.PYOBJECTREF_TYPE],
        "live_arg": [],
        "live_arg_types": [],
        "shadowed_live": [],
        "line": 10,
        "col": 1,
    }
    row.update(overrides)
    return row


class SharedNameTests(unittest.TestCase):
    def test_only_a_shared_name_records_which_fn_it_is(self) -> None:
        row = {"file": "a.rs", "func": "m::f", "callee": "m::g", "line": 12}
        for place in ({}, {"fn_index": None, "fn_count": None}, {"fn_index": 0, "fn_count": 1}):
            self.assertNotIn("fn_index", CHECKER.table_row(row | place))
            self.assertNotIn("fn_count", CHECKER.table_row(row | place))
        shared = CHECKER.table_row(row | {"fn_index": 1, "fn_count": 3})
        self.assertEqual((shared["fn_index"], shared["fn_count"]), (1, 3))


class TableLiveSetTests(unittest.TestCase):
    def test_table_row_puts_live_arg_used_after_the_call_into_live(self) -> None:
        row = CHECKER.table_row(
            table_src(
                live_non_arg=["y"],
                live_non_arg_types=[CHECKER.PYOBJECTREF_TYPE],
                live_arg=["x"],
                live_arg_types=[CHECKER.PYOBJECTREF_TYPE],
            )
        )
        self.assertEqual(row["live"], ["y", "x"])

    def test_filter_table_rows_drops_shadowed_live_name(self) -> None:
        kept, dropped = CHECKER.filter_table_rows(
            [
                table_src(
                    live_non_arg=["a"],
                    live_non_arg_types=[CHECKER.PYOBJECTREF_TYPE],
                    live_arg=["b"],
                    live_arg_types=[CHECKER.PYOBJECTREF_TYPE],
                    shadowed_live=["a"],
                )
            ]
        )
        self.assertEqual(kept, [])
        self.assertEqual(dropped["shadowed_live"], 1)
        self.assertEqual(dropped["too_many_live"], 0)

    def test_filter_table_rows_drops_eleven_live_names(self) -> None:
        names = [f"v{i}" for i in range(11)]
        types = [CHECKER.PYOBJECTREF_TYPE] * 11
        kept, dropped = CHECKER.filter_table_rows(
            [
                table_src(
                    live_non_arg=names,
                    live_non_arg_types=types,
                    live_arg=[],
                    live_arg_types=[],
                )
            ]
        )
        self.assertEqual(kept, [])
        self.assertEqual(dropped["too_many_live"], 1)
        self.assertEqual(dropped["shadowed_live"], 0)


if __name__ == "__main__":
    unittest.main()
