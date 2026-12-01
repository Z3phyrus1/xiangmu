import ast
import hashlib
import unittest
from pathlib import Path


DECODING_DIR = Path(__file__).resolve().parents[1]


def source_text(filename):
    return (DECODING_DIR / filename).read_text(encoding="utf-8-sig")


def module_tree(filename):
    return ast.parse(source_text(filename))


def assigned_literals(filename):
    values = {}
    for node in module_tree(filename).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    return values


def function_hash(filename, function_name):
    node = next(
        node
        for node in module_tree(filename).body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    payload = ast.dump(node, annotate_fields=True, include_attributes=False).encode()
    return hashlib.sha256(payload).hexdigest().upper()


def option_keywords(filename, option):
    for node in ast.walk(module_tree(filename)):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        if not any(isinstance(arg, ast.Constant) and arg.value == option for arg in node.args):
            continue
        return {keyword.arg: keyword.value for keyword in node.keywords}
    raise AssertionError(f"{filename} 缺少参数 {option}")


def option_default_name(filename, option):
    default = option_keywords(filename, option).get("default")
    return default.id if isinstance(default, ast.Name) else None


def option_is_required(filename, option):
    required = option_keywords(filename, option).get("required")
    return isinstance(required, ast.Constant) and required.value is True


class EntrypointContractTests(unittest.TestCase):
    def test_standard_user_variables_exist(self):
        files = (
            "1.0.decoding.py",
            "3.0.server_single_subject_decoding_all.py",
            "8.0.server_single_subject_decoding_session_compare.py",
        )
        for filename in files:
            with self.subTest(filename=filename):
                values = assigned_literals(filename)
                self.assertRegex(values["sub"], r"^sub\d+$")
                self.assertIn(values["load_data"], ("s1", "r1", "s2"))
                self.assertIn(values["decode_type"], ("acc", "acc1", "acc2", "w1", "c"))
                self.assertEqual(values["decode_method"], "sliding")
                self.assertGreaterEqual(values.get("n_jobs", 0), 1)

    def test_19_defaults_describe_one_concrete_job(self):
        values = assigned_literals("19.0.decoding_sliding_gateabs2.py")
        self.assertRegex(values["sub"], r"^sub\d+$")
        self.assertIn(values["load_data"], ("s1", "r1", "s2"))
        self.assertIn(values["decode_type"], ("acc1", "acc2", "w1"))
        self.assertEqual(values["decode_method"], "sliding")
        self.assertEqual(values["n_jobs"], 4)

    def test_specialized_single_subject_variables_exist(self):
        files = (
            "6.0.server_single_subject_generalization_session_compare.py",
            "10.0.single_subject_confidence_conditioned_auc.py",
            "17.0.server_single_subject_sliding_confidence_distance.py",
        )
        for filename in files:
            with self.subTest(filename=filename):
                values = assigned_literals(filename)
                self.assertRegex(str(values.get("sub", "")), r"^sub\d+$")
                self.assertGreaterEqual(values.get("n_jobs", 0), 1)
        self.assertIn(
            assigned_literals(files[0]).get("session_set"), ("early", "late")
        )

    def test_generated_scripts_can_run_without_cli_arguments(self):
        defaults = (
            ("1.0.decoding.py", "--subject", "sub"),
            ("1.0.decoding.py", "--n-jobs", "n_jobs"),
            ("3.0.server_single_subject_decoding_all.py", "--subject", "sub"),
            ("3.0.server_single_subject_decoding_all.py", "--n-jobs", "n_jobs"),
            ("6.0.server_single_subject_generalization_session_compare.py", "--subject", "sub"),
            ("6.0.server_single_subject_generalization_session_compare.py", "--session-set", "session_set"),
            ("8.0.server_single_subject_decoding_session_compare.py", "--subject", "sub"),
            ("8.0.server_single_subject_decoding_session_compare.py", "--session-set", "session_set"),
            ("8.0.server_single_subject_decoding_session_compare.py", "--n-jobs", "n_jobs"),
            ("10.0.single_subject_confidence_conditioned_auc.py", "--subject", "sub"),
            ("17.0.server_single_subject_sliding_confidence_distance.py", "--subject", "sub"),
        )
        for filename, option, expected_default in defaults:
            with self.subTest(filename=filename, option=option):
                self.assertFalse(option_is_required(filename, option))
                self.assertEqual(
                    option_default_name(filename, option), expected_default
                )

    def test_19_cli_defaults_reference_top_level_settings(self):
        filename = "19.0.decoding_sliding_gateabs2.py"
        for option, expected_default in (
            ("--subject", "sub"),
            ("--load-data", "load_data"),
            ("--decode-type", "decode_type"),
            ("--decode-method", "decode_method"),
            ("--n-jobs", "n_jobs"),
        ):
            with self.subTest(option=option):
                self.assertFalse(option_is_required(filename, option))
                self.assertEqual(
                    option_default_name(filename, option), expected_default
                )

    def test_19_cli_cannot_run_the_legacy_multi_analysis_mode(self):
        with self.assertRaisesRegex(AssertionError, "缺少参数"):
            option_keywords(
                "19.0.decoding_sliding_gateabs2.py", "--legacy-all"
            )

    def test_standard_cli_and_selected_runner_exist(self):
        files = (
            "1.0.decoding.py",
            "3.0.server_single_subject_decoding_all.py",
            "8.0.server_single_subject_decoding_session_compare.py",
            "19.0.decoding_sliding_gateabs2.py",
        )
        for filename in files:
            with self.subTest(filename=filename):
                text = source_text(filename)
                self.assertIn("def build_arg_parser", text)
                for option in (
                    "--subject",
                    "--load-data",
                    "--decode-type",
                    "--decode-method",
                    "--n-jobs",
                ):
                    self.assertIn(option, text)
                self.assertIn("def run_selected_sliding", text)
                self.assertIn("build_decoding_core_name", text)
                self.assertIn("save_standard_sliding_npz", text)

    def test_copyfile_side_effect_is_removed(self):
        for filename in (
            "1.0.decoding.py",
            "19.0.decoding_sliding_gateabs2.py",
        ):
            with self.subTest(filename=filename):
                self.assertNotIn("copyfile(", source_text(filename))

    def test_generalization_cores_are_unchanged(self):
        # Baseline: user-provided 2026-09-14 revision, before this migration.
        self.assertEqual(
            function_hash("1.0.decoding.py", "run_cross_generalization"),
            "55FE017FB2B57298710B817720406260A1525BCB07AC5425A08BB99E82E7D569",
        )
        self.assertEqual(
            function_hash(
                "3.0.server_single_subject_decoding_all.py", "run_generalization"
            ),
            "4F32CB4A9F7A6046FA92EACF41B66ABB7240AC158D5D15D5C8997FCBAEE34975",
        )
        self.assertEqual(
            function_hash(
                "6.0.server_single_subject_generalization_session_compare.py",
                "run_generalization_core",
            ),
            "F3BE1102EEAF5C0A7EBA1B2F3F9D3B5AE37105BB2D67988FA44950C77BCA7B27",
        )


if __name__ == "__main__":
    unittest.main()
