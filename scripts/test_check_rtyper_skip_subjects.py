from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = pathlib.Path(__file__).with_name("check-rtyper-skip-subjects.py")
SPEC = importlib.util.spec_from_file_location("check_rtyper_skip_subjects", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class SkipSubjectRatchetTests(unittest.TestCase):
    def test_corpus_names_every_llbc_crate(self) -> None:
        self.assertIn("pyre-module", CHECKER.CORPUS_CRATES)

    @staticmethod
    def empty_skip_census() -> str:
        return (
            "=== majit decline census [analyze_pipeline]: 3 events, 1 rows ===\n"
            f"  {CHECKER.GATE}\n"
            "         3         3  match-real-rtyper (ACCEPT, not a decline)\n"
        )

    def test_gate_summary_makes_an_empty_skip_set_observable(self) -> None:
        census = self.empty_skip_census()
        self.assertEqual(CHECKER.parse(census), {})
        self.assertIsNotNone(CHECKER.gate_summary(CHECKER.GATE).search(census))

    def test_an_absent_gate_is_not_mistaken_for_zero_skips(self) -> None:
        census = (
            "=== majit decline census [analyze_pipeline]: 0 events, 0 rows ===\n"
            "  (no instrumented gate recorded a decline in this process)\n"
        )
        self.assertIsNone(CHECKER.gate_summary(CHECKER.GATE).search(census))

    def test_main_rejects_a_census_that_never_observed_the_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            stderr = root / "stderr"
            baseline = root / "baseline.txt"
            stderr.write_text(
                "=== majit decline census [analyze_pipeline]: 0 events, 0 rows ===\n"
                "  (no instrumented gate recorded a decline in this process)\n"
            )
            baseline.write_text("# corpus=abc platform=test\n")
            with (
                mock.patch.object(CHECKER, "scan_for_stderr", return_value=stderr),
                mock.patch.object(CHECKER, "baseline_path", return_value=baseline),
                mock.patch.object(CHECKER, "ROOT", root),
                mock.patch.object(CHECKER, "RATCHETS", (CHECKER.SKIPS,)),
                mock.patch.object(sys, "argv", [str(SCRIPT), "--no-build"]),
            ):
                with self.assertRaisesRegex(SystemExit, "never observed the gate"):
                    CHECKER.main()

    def test_existing_empty_baseline_differs_from_missing_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "baseline.txt"
            exists, header, subjects = CHECKER.read_baseline(path)
            self.assertFalse(exists)
            self.assertEqual((header, subjects), ({}, {}))

            path.write_text("# corpus=abc platform=test\n")
            exists, header, subjects = CHECKER.read_baseline(path)
            self.assertTrue(exists)
            self.assertEqual(header, {"corpus": "abc", "platform": "test"})
            self.assertEqual(subjects, {})

    def test_main_accepts_an_existing_empty_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            stderr = root / "stderr"
            baseline = root / "baseline.txt"
            stderr.write_text(self.empty_skip_census())
            baseline.write_text("# corpus=abc platform=test\n")
            with (
                mock.patch.object(CHECKER, "scan_for_stderr", return_value=stderr),
                mock.patch.object(CHECKER, "baseline_path", return_value=baseline),
                mock.patch.object(CHECKER, "ROOT", root),
                mock.patch.object(CHECKER, "RATCHETS", (CHECKER.SKIPS,)),
                mock.patch.object(CHECKER, "corpus_key", return_value=("abc", [])),
                mock.patch.object(CHECKER, "platform_key", return_value="test"),
                mock.patch.object(sys, "argv", [str(SCRIPT), "--no-build"]),
            ):
                self.assertEqual(CHECKER.main(), 0)

    def test_update_can_record_the_terminal_empty_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            stderr = root / "stderr"
            baseline = root / "baseline.txt"
            stderr.write_text(self.empty_skip_census())
            with (
                mock.patch.object(CHECKER, "scan_for_stderr", return_value=stderr),
                mock.patch.object(CHECKER, "baseline_path", return_value=baseline),
                mock.patch.object(CHECKER, "ROOT", root),
                mock.patch.object(CHECKER, "RATCHETS", (CHECKER.SKIPS,)),
                mock.patch.object(CHECKER, "corpus_key", return_value=("abc", [])),
                mock.patch.object(CHECKER, "platform_key", return_value="test"),
                mock.patch.object(
                    sys, "argv", [str(SCRIPT), "--no-build", "--update"]
                ),
            ):
                self.assertEqual(CHECKER.main(), 0)
            exists, header, subjects = CHECKER.read_baseline(baseline)
            self.assertTrue(exists)
            self.assertEqual(header, {"corpus": "abc", "platform": "test"})
            self.assertEqual(subjects, {})

    def test_abort_markers_have_their_own_shrinking_list(self) -> None:
        gate = CHECKER.MARKERS.gate
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            stderr = root / "stderr"
            baseline = root / "baseline.txt"
            baseline.write_text(
                "# corpus=abc platform=test\nraw-address\ta::kept\nraw-address\ta::gone\n"
            )
            with (
                mock.patch.object(CHECKER, "scan_for_stderr", return_value=stderr),
                mock.patch.object(CHECKER, "baseline_path", return_value=baseline),
                mock.patch.object(CHECKER, "ROOT", root),
                mock.patch.object(CHECKER, "RATCHETS", (CHECKER.MARKERS,)),
                mock.patch.object(CHECKER, "corpus_key", return_value=("abc", [])),
                mock.patch.object(CHECKER, "platform_key", return_value="test"),
                mock.patch.object(sys, "argv", [str(SCRIPT), "--no-build"]),
            ):
                for names, status in ((("kept",), 0), (("kept", "new"), 1)):
                    stderr.write_text(
                        "".join(
                            f"[decline] {gate} raw-address a::{name}: RawAddr\n"
                            for name in names
                        )
                        + f"{CHECKER.CENSUS_BANNER}: 1 events, 1 rows ===\n  {gate}\n"
                    )
                    self.assertEqual(CHECKER.main(), status, names)

    def test_module_move_key_keeps_the_spec_digest(self) -> None:
        name = "foo::bar__spec_Trait_0123456789abcdef"
        self.assertEqual(CHECKER.module_move_key(name), name)
        self.assertEqual(
            CHECKER.module_move_key(
                "pyre_interpreter::module::x__spec_T_0123456789abcdef"
            ),
            "module::x__spec_T_0123456789abcdef",
        )
        self.assertEqual(
            CHECKER.module_move_key("pyre_module::module::x__spec_T_fedcba9876543210"),
            "module::x__spec_T_fedcba9876543210",
        )

    def test_digest_respell_of_one_spec_is_not_an_addition(self) -> None:
        want = {"two-phase-annotate-skipped": {"leaf__spec_T_0123456789abcdef"}}
        got = {"two-phase-annotate-skipped": {"leaf__spec_T_fedcba9876543210"}}
        added, gone, relocated, renamed = CHECKER.diff_skip_subjects(got, want)
        self.assertEqual(added, [])
        self.assertEqual(gone, [])
        self.assertEqual(relocated, [])
        self.assertEqual(len(renamed), 1)

    def test_accessdirect_readable_and_hash_only_spec_share_a_stem(self) -> None:
        self.assertEqual(
            CHECKER.spec_stem(
                "leaf__spec_PyFrame_0123456789abcdef__AccessDirect_None"
            ),
            "leaf__spec__AccessDirect_None",
        )
        self.assertEqual(
            CHECKER.spec_stem("leaf__spec_fedcba9876543210__AccessDirect_None"),
            "leaf__spec__AccessDirect_None",
        )
        want = {
            "two-phase-annotate-skipped": {
                "leaf__spec_ae4c335137cea4d8__AccessDirect_None"
            }
        }
        got = {
            "two-phase-annotate-skipped": {
                "leaf__spec_PyFrame_9376dcbeb8fac1a8__AccessDirect_None"
            }
        }
        added, gone, relocated, renamed = CHECKER.diff_skip_subjects(got, want)
        self.assertEqual(added, [])
        self.assertEqual(gone, [])
        self.assertEqual(relocated, [])
        self.assertEqual(len(renamed), 1)

    def test_unspecialized_accessdirect_does_not_pair_with_spec(self) -> None:
        self.assertEqual(
            CHECKER.spec_stem("leaf__AccessDirect_None"),
            "leaf__AccessDirect_None",
        )
        want = {"two-phase-annotate-skipped": {"leaf__AccessDirect_None"}}
        got = {
            "two-phase-annotate-skipped": {
                "leaf__spec_PyFrame_0123456789abcdef__AccessDirect_None"
            }
        }
        added, gone, relocated, renamed = CHECKER.diff_skip_subjects(got, want)
        self.assertEqual(len(added), 1)
        self.assertEqual(len(gone), 1)
        self.assertEqual(relocated, [])
        self.assertEqual(renamed, [])

    def test_new_specialization_under_the_same_stem_is_an_addition(self) -> None:
        want = {"two-phase-annotate-skipped": {"leaf__spec_T_0123456789abcdef"}}
        got = {
            "two-phase-annotate-skipped": {
                "leaf__spec_T_0123456789abcdef",
                "leaf__spec_T_fedcba9876543210",
            }
        }
        added, gone, relocated, renamed = CHECKER.diff_skip_subjects(got, want)
        self.assertEqual(
            added,
            [("two-phase-annotate-skipped", "leaf__spec_T_fedcba9876543210")],
        )
        self.assertEqual(gone, [])
        self.assertEqual(relocated, [])
        self.assertEqual(renamed, [])

    def test_module_move_and_digest_respell_is_not_an_addition(self) -> None:
        want = {
            "two-phase-annotate-skipped": {
                "pyre_interpreter::module::x__spec_T_0123456789abcdef"
            }
        }
        got = {
            "two-phase-annotate-skipped": {
                "pyre_module::module::x__spec_T_fedcba9876543210"
            }
        }
        added, gone, relocated, renamed = CHECKER.diff_skip_subjects(got, want)
        self.assertEqual(added, [])
        self.assertEqual(gone, [])
        self.assertEqual(relocated, [])
        self.assertEqual(len(renamed), 1)


if __name__ == "__main__":
    unittest.main()
