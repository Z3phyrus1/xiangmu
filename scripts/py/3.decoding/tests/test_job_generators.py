import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


DECODING_DIR = Path(__file__).resolve().parents[1]
CONDA_SETUP = "/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV = "/home/ChenQi_13/miniconda3/envs/decoding_env"


def load_script(filename):
    path = DECODING_DIR / filename
    module_name = "testload_" + filename.replace(".", "_")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def read_top_level_literals(path, names):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    wanted = set(names)
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            values[target.id] = ast.literal_eval(node.value)
    return values


class GeneratorContractTests(unittest.TestCase):
    simple_generators = (
        (
            "1.2.generate_jobs_decoding.py",
            "1.0.decoding.py",
            {"sub": "sub18", "load_data": "r1", "decode_type": "acc",
             "decode_method": "sliding", "n_jobs": 4},
        ),
        (
            "3.1.generate_jobs_decoding_all.py",
            "3.0.server_single_subject_decoding_all.py",
            {"sub": "sub18", "load_data": "r1", "decode_type": "acc",
             "decode_method": "sliding", "n_jobs": 4},
        ),
        (
            "10.1.generate_confidence_conditioned_auc.py",
            "10.0.single_subject_confidence_conditioned_auc.py",
            {"sub": "sub18", "n_jobs": 1},
        ),
        (
            "17.1.generate_sliding_confidence_distance.py",
            "17.0.server_single_subject_sliding_confidence_distance.py",
            {"sub": "sub18", "n_jobs": 1},
        ),
    )

    session_generators = (
        (
            "6.1.generate_jobs_generalization_session_compare.py",
            "6.0.server_single_subject_generalization_session_compare.py",
            {"sub": "sub18", "session_set": None, "n_jobs": 1},
            1,
        ),
        (
            "8.1.generate_jobs_decoding_session_compare.py",
            "8.0.server_single_subject_decoding_session_compare.py",
            {"sub": "sub18", "session_set": None, "load_data": "r1",
             "decode_type": "acc", "decode_method": "sliding", "n_jobs": 4},
            4,
        ),
    )

    def load_generator(self, generator_name):
        path = DECODING_DIR / generator_name
        self.assertTrue(path.is_file(), f"缺少生成器: {generator_name}")
        try:
            generator = load_script(generator_name)
        except ModuleNotFoundError as exc:
            self.fail(f"{generator_name} 不是自包含生成器: {exc}")
        self.assertEqual(generator.subjects, "auto")
        return generator

    def assert_server_shell(self, shell_path, python_name, cpus):
        shell = shell_path.read_text(encoding="utf-8")
        lines = shell.splitlines()
        self.assertEqual(lines[0], "#!/bin/bash -l")
        sbatch_indices = [i for i, line in enumerate(lines) if line.startswith("#SBATCH")]
        self.assertTrue(sbatch_indices)
        self.assertLess(max(sbatch_indices), lines.index("set -euo pipefail"))
        self.assertIn(f"#SBATCH --cpus-per-task={cpus}", lines)
        self.assertIn("#SBATCH --account=ChenQi_13", lines)
        self.assertIn(f"source {CONDA_SETUP}", lines)
        self.assertIn(f"conda activate {CONDA_ENV}", lines)
        self.assertIn('cd "$SLURM_SUBMIT_DIR"', lines)
        self.assertEqual(lines[-1], f"python3 {python_name}")
        self.assertNotIn("module load", shell)
        for option in (
            "--subject", "--load-data", "--decode-type", "--decode-method",
            "--session-set", "--n-jobs",
        ):
            self.assertNotIn(option, shell)
        self.assertNotIn(b"\r\n", shell_path.read_bytes())

    def test_family_generators_emit_complete_matrix(self):
        configs = (
            ("1.2.generate_jobs_decoding.py", 9, True, False),
            ("3.1.generate_jobs_decoding_all.py", 9, True, False),
            ("6.1.generate_jobs_generalization_session_compare.py", 2, False, True),
            ("8.1.generate_jobs_decoding_session_compare.py", 18, True, True),
            ("10.1.generate_confidence_conditioned_auc.py", 1, False, False),
            ("17.1.generate_sliding_confidence_distance.py", 1, False, False),
        )
        for filename, count, matrix, sessions in configs:
            with self.subTest(filename=filename):
                generator = self.load_generator(filename)
                with tempfile.TemporaryDirectory() as tmp:
                    target = Path(tmp) / "bundle"
                    generator.generate_subject_bundle(["sub18", "sub20"], target_dir=target)
                    expected = {"outputs", "common_settings.py", "utils.py", "eeg_baseline.py"}
                    for subject in ("sub18", "sub20"):
                        for period in (("early", "late") if sessions else (None,)):
                            for lock in (("s1", "r1", "s2") if matrix else (None,)):
                                for label in (("acc1", "acc2", "w1") if matrix else (None,)):
                                    key = "_".join(x for x in (subject, period, lock, label) if x)
                                    py, sh = f"decode_{key}.py", f"proc_{key}.sh"
                                    expected.update((py, sh))
                                    settings = {"sub": subject, "n_jobs": generator.n_jobs}
                                    if period:
                                        settings["session_set"] = period
                                    if lock:
                                        settings.update(load_data=lock, decode_type=label, decode_method="sliding")
                                    self.assertEqual(read_top_level_literals(target / py, settings), settings)
                                    compile((target / py).read_text(encoding="utf-8"), py, "exec")
                                    self.assert_server_shell(target / sh, py, generator.n_jobs)
                                    self.assertIn(f"out_{key}_%j.txt", (target / sh).read_text())
                    self.assertEqual(len(list(target.glob("decode_*.py"))), count * 2)
                    self.assertEqual({p.name for p in target.iterdir()}, expected)
                    with self.assertRaises(FileExistsError):
                        generator.generate_subject_bundle(["sub18"], target_dir=target)

    def test_family_generators_validate_before_writing(self):
        for filename in ("1.2.generate_jobs_decoding.py", "3.1.generate_jobs_decoding_all.py",
                         "8.1.generate_jobs_decoding_session_compare.py"):
            generator = self.load_generator(filename)
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "bundle"
                generator.load_data, generator.decode_type = "r1", "acc2"
                if hasattr(generator, "session_sets"):
                    generator.session_sets = "late"
                generator.generate_subject_bundle(["sub18"], target_dir=target)
                self.assertEqual(len(list(target.glob("proc_*.sh"))), 1)
                generator.load_data = ("r1", "r2")
                with self.assertRaises(ValueError):
                    generator.generate_subject_bundle(["sub18"], target_dir=Path(tmp) / "bad")
                self.assertFalse((Path(tmp) / "bad").exists())

    def test_19_generator_writes_full_subject_lock_target_matrix(self):
        """Dropping a loop dimension or omitting it from names must fail this test."""
        generator = self.load_generator(
            "19.1.generate_sliding_gateabs2_generate.py"
        )
        self.assertEqual(generator.template.name, "19.0.decoding_sliding_gateabs2.py")

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bundle"
            generator.generate_subject_bundle(["sub18"], target_dir=target)

            expected_names = {"outputs", "common_settings.py", "utils.py", "eeg_baseline.py"}
            for load_data in ("s1", "r1", "s2"):
                for decode_type in ("acc1", "acc2", "w1"):
                    job_key = f"sub18_{load_data}_{decode_type}"
                    python_name = f"decode_{job_key}.py"
                    shell_name = f"proc_{job_key}.sh"
                    expected_names.update((python_name, shell_name))

                    expected_settings = {
                        "sub": "sub18",
                        "load_data": load_data,
                        "decode_type": decode_type,
                        "decode_method": "sliding",
                        "n_jobs": 4,
                    }
                    self.assertEqual(
                        read_top_level_literals(
                            target / python_name, expected_settings
                        ),
                        expected_settings,
                    )
                    self.assert_server_shell(
                        target / shell_name, python_name, 4
                    )
                    shell = (target / shell_name).read_text(encoding="utf-8")
                    self.assertIn(f"#SBATCH --job-name=P-{job_key}", shell)
                    self.assertIn(
                        f"#SBATCH --output=outputs/out_{job_key}_%j.txt", shell
                    )
                    self.assertIn(
                        f"#SBATCH --error=outputs/err_{job_key}_%j.txt", shell
                    )

            self.assertEqual({path.name for path in target.iterdir()}, expected_names)

    def test_19_generator_discovers_subjects_and_refuses_overwrite(self):
        generator = self.load_generator(
            "19.1.generate_sliding_gateabs2_generate.py"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_eeg = root / "clean_EEG"
            for subject in ("sub20", "sub3", "sub11"):
                (clean_eeg / subject).mkdir(parents=True)
            (clean_eeg / "sub_backup").mkdir()
            self.assertEqual(
                generator.discover_subjects(clean_eeg, "auto"),
                ["sub3", "sub11", "sub20"],
            )

            target = root / "existing_bundle"
            generator.generate_subject_bundle(["sub18"], target_dir=target)
            sentinel = target / "keep_me.txt"
            sentinel.write_text("unchanged", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "拒绝覆盖"):
                generator.generate_subject_bundle(["sub18"], target_dir=target)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")

    def test_19_generator_treats_string_settings_as_single_values(self):
        """A quick one-lock edit must not iterate over the string's characters."""
        generator = self.load_generator(
            "19.1.generate_sliding_gateabs2_generate.py"
        )
        generator.load_data = "r1"
        generator.decode_type = "acc2"
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bundle"
            generator.generate_subject_bundle(["sub18"], target_dir=target)
            self.assertEqual(
                {path.name for path in target.iterdir()},
                {
                    "outputs",
                    "common_settings.py",
                    "utils.py",
                    "eeg_baseline.py",
                    "decode_sub18_r1_acc2.py",
                    "proc_sub18_r1_acc2.sh",
                },
            )

    def test_19_generator_rejects_duplicate_or_unsupported_settings(self):
        generator = self.load_generator(
            "19.1.generate_sliding_gateabs2_generate.py"
        )
        with tempfile.TemporaryDirectory() as tmp:
            generator.load_data = ("r1", "r1")
            with self.assertRaisesRegex(ValueError, "重复"):
                generator.generate_subject_bundle(
                    ["sub18"], target_dir=Path(tmp) / "duplicate"
                )

            generator.load_data = ("r1", "r2")
            with self.assertRaisesRegex(ValueError, "不支持"):
                generator.generate_subject_bundle(
                    ["sub18"], target_dir=Path(tmp) / "unsupported"
                )

    def test_19_generator_rejects_nonpositive_cpu_count(self):
        generator = self.load_generator(
            "19.1.generate_sliding_gateabs2_generate.py"
        )
        generator.n_jobs = -1
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "n_jobs"):
                generator.generate_subject_bundle(
                    ["sub18"], target_dir=Path(tmp) / "invalid_cpu"
                )

    def test_generators_discover_subjects_and_refuse_overwrite(self):
        generator_names = tuple(
            item[0] for item in self.simple_generators + self.session_generators
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_eeg = root / "clean_EEG"
            for subject in ("sub20", "sub3", "sub11"):
                (clean_eeg / subject).mkdir(parents=True)
            for generator_name in generator_names:
                with self.subTest(generator=generator_name):
                    generator = self.load_generator(generator_name)
                    self.assertEqual(
                        generator.discover_subjects(clean_eeg, "auto"),
                        ["sub3", "sub11", "sub20"],
                    )

            generator = self.load_generator(
                "19.1.generate_sliding_gateabs2_generate.py"
            )
            target = root / "existing_bundle"
            generator.generate_subject_bundle(["sub18"], target_dir=target)
            sentinel = target / "keep_me.txt"
            sentinel.write_text("unchanged", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "拒绝覆盖"):
                generator.generate_subject_bundle(["sub18"], target_dir=target)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
