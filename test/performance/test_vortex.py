# =============================================================================
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import duckdb
import concurrent_benchmark
import performance_test as runner


class TestVortexSources(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tpch'vortex-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def populate(self, extension="vortex"):
        for table in runner.TPCH_TABLES:
            (self.root / f"{table}.{extension}").touch()

    def test_resolution_includes_all_local_layouts_in_order(self):
        for relative in (
            "nation.vortex",
            "nation_b.vortex",
            "nation_a.vortex",
            "nation/part.vortex",
            "nation.parquet",
            "nation/ignored.txt",
            "other.vortex",
        ):
            path = self.root / relative
            path.parent.mkdir(exist_ok=True)
            path.touch()
        self.assertEqual(
            runner._resolve_vortex_files(str(self.root), "nation"),
            [
                str(self.root / path)
                for path in (
                    "nation.vortex",
                    "nation_a.vortex",
                    "nation_b.vortex",
                    "nation/part.vortex",
                )
            ],
        )

    def test_vortex_directory_is_literal(self):
        literal = self.root / "sf[1]"
        neighbor = self.root / "sf1"
        for directory in (literal, neighbor):
            directory.mkdir()
            (directory / "nation.vortex").touch()
        (neighbor / "nation_1.vortex").touch()
        self.assertEqual(
            runner._resolve_vortex_files(str(literal), "nation"),
            [str(literal / "nation.vortex")],
        )

    def test_concurrent_input_fingerprint_tracks_vortex_files(self):
        self.populate()
        args = SimpleNamespace(input=str(self.root), data_source="vortex")
        before = concurrent_benchmark.input_identity(args)
        self.assertEqual(before["file_count"], len(runner.TPCH_TABLES))
        (self.root / "nation.vortex").write_bytes(b"changed")
        self.assertNotEqual(before, concurrent_benchmark.input_identity(args))

    @unittest.skipUnless(
        callable(getattr(duckdb, "connect", None)), "needs DuckDB Python bindings"
    )
    def test_each_file_layout_and_union_all_views_execute_with_escaped_paths(self):
        # A DuckDB table macro exercises the generated SQL without loading Sirius.
        with duckdb.connect() as con:
            con.execute(
                "CREATE MACRO sirius_read_vortex(path) AS TABLE SELECT path AS file"
            )
            for layout in ("single", "shards", "directory", "mixed"):
                with self.subTest(layout=layout), tempfile.TemporaryDirectory(
                    dir=self.root
                ) as temp:
                    directory = Path(temp)
                    expected = {}
                    for table in runner.TPCH_TABLES:
                        names = []
                        if layout in ("single", "mixed"):
                            names.append(f"{table}.vortex")
                        if layout in ("shards", "mixed"):
                            names.extend((f"{table}_a.vortex", f"{table}_b.vortex"))
                        if layout in ("directory", "mixed"):
                            names.extend((f"{table}/a.vortex", f"{table}/b.vortex"))
                        expected[table] = [str(directory / name) for name in names]
                        for name in names:
                            path = directory / name
                            path.parent.mkdir(exist_ok=True)
                            path.touch()
                    sql = runner._build_views_sql(str(directory), data_source="vortex")
                    self.assertEqual(sql.count("CREATE OR REPLACE VIEW"), 8)
                    self.assertEqual(
                        sql.count(" UNION ALL "),
                        sum(len(paths) - 1 for paths in expected.values()),
                    )
                    con.execute(sql)
                    for table, paths in expected.items():
                        self.assertCountEqual(
                            [
                                row[0]
                                for row in con.execute(
                                    f"SELECT * FROM {table}"
                                ).fetchall()
                            ],
                            paths,
                        )

    def test_missing_table_refuses_view_registration(self):
        self.populate()
        (self.root / "orders.vortex").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "vortex.*orders"):
            runner._build_views_sql(str(self.root), data_source="vortex")

    def test_cpu_and_gpu_connection_setup_and_existing_sources(self):
        self.populate()
        self.populate("parquet")
        for source in ("vortex", "parquet", "duckdb"):
            for gpu in (False, True):
                with self.subTest(source=source, gpu=gpu):
                    con = Mock()
                    with patch.object(
                        runner.duckdb, "connect", return_value=con, create=True
                    ) as connect, patch.object(runner, "log"):
                        self.assertIs(
                            runner.open_connection(
                                str(self.root), gpu_execution=gpu, data_source=source
                            ),
                            con,
                        )
                    statements = [call.args[0] for call in con.execute.call_args_list]
                    loads = [sql for sql in statements if sql.startswith("LOAD ")]
                    self.assertEqual(
                        loads,
                        (
                            [f"LOAD '{runner.EXTENSION_PATH}'"]
                            if gpu or source == "vortex"
                            else []
                        ),
                    )
                    disabled = "SET gpu_execution = false"
                    self.assertEqual(
                        disabled in statements, source == "vortex" and not gpu
                    )
                    views = [
                        sql
                        for sql in statements
                        if sql.startswith("CREATE OR REPLACE VIEW")
                    ]
                    self.assertEqual(len(views), 0 if source == "duckdb" else 8)
                    if source == "duckdb":
                        connect.assert_called_once_with(
                            str(self.root),
                            read_only=True,
                            config={"allow_unsigned_extensions": "true"},
                        )
                    else:
                        connect.assert_called_once_with(
                            ":memory:", config={"allow_unsigned_extensions": "true"}
                        )
                        function = (
                            "sirius_read_vortex"
                            if source == "vortex"
                            else "read_parquet"
                        )
                        self.assertTrue(all(function in sql for sql in views))
                        if source == "vortex":
                            self.assertLess(
                                statements.index(loads[0]), statements.index(views[0])
                            )
                            if not gpu:
                                self.assertLess(
                                    statements.index(disabled),
                                    statements.index(views[0]),
                                )

    def test_external_runner_sql_contains_vortex_views(self):
        self.populate()
        (self.root / "nation_2.vortex").touch()
        for precmd in ("nsys", "gdb"):
            with self.subTest(precmd=precmd):
                script = runner._build_precmd_temp_sql(
                    1,
                    "SELECT * FROM nation",
                    str(self.root),
                    2,
                    "none",
                    str(self.root),
                    precmd,
                    "vortex",
                )
                sql = Path(script).read_text()
                self.assertIn(
                    runner._build_views_sql(
                        str(self.root), data_source="vortex"
                    ).strip(),
                    sql,
                )
                self.assertIn(" UNION ALL ", sql)
                self.assertNotIn("read_parquet(", sql)
                self.assertLess(
                    sql.index("LOAD "), sql.index("CREATE TEMP TABLE _timings")
                )
                self.assertIn(runner._sql_literal(str(self.root / "timings.csv")), sql)
                self.assertLess(
                    sql.index("CREATE OR REPLACE VIEW"),
                    sql.index("SET gpu_execution = true"),
                )
                self.assertIn("SET gpu_execution = false", sql)
                self.assertEqual("CALL profiler_start()" in sql, precmd == "nsys")

    def test_existing_parquet_and_duckdb_external_sql(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for table in runner.TPCH_TABLES:
                (directory / f"{table}.parquet").touch()
            (directory / "nation_a.parquet").touch()
            sql = runner._build_views_sql(temp)
            self.assertIn(
                f"read_parquet(['{temp}/nation.parquet','{temp}/nation_a.parquet'])",
                sql,
            )
            self.assertNotIn("sirius_read_vortex", sql)
            for source in ("parquet", "duckdb"):
                script = runner._build_precmd_temp_sql(
                    1, "SELECT 1", temp, 1, "none", temp, "gdb", source
                )
                text = Path(script).read_text()
                self.assertEqual("CREATE OR REPLACE VIEW" in text, source == "parquet")

    def test_external_and_union_vortex_pin_compression(self):
        self.populate()
        for flag, expected in (
            ("--pin-compression", "compression => true"),
            ("--no-pin-compression", "compression => false"),
            (None, None),
        ):
            argv = [
                "performance_test.py",
                "--input",
                str(self.root),
                "--data-source",
                "vortex",
                "--pin",
                "gpu",
            ]
            if flag:
                argv.append(flag)
            with self.subTest(flag=flag), patch.object(sys, "argv", argv):
                args = runner.parse_args()
                script = runner._build_precmd_temp_sql(
                    14,
                    "SELECT 1",
                    args.input,
                    1,
                    args.pin,
                    args.input,
                    "nsys",
                    args.data_source,
                    pin_compression=args.pin_compression,
                )
                union = runner.emit_pin_all(
                    args.input,
                    args.data_source,
                    queries=[6, 14],
                    pin_compression=args.pin_compression,
                )
                for sql in (Path(script).read_text(), union):
                    pins = [
                        s for s in sql.splitlines() if s.startswith("CALL pin_table")
                    ]
                    self.assertEqual(len(pins), 2)
                    for pin in pins:
                        if expected is None:
                            self.assertNotIn("compression", pin)
                        else:
                            self.assertIn(expected, pin)

    def test_s3_vortex_rejected_before_setup(self):
        for extra in ([], ["--concurrency", "2"], ["--precmd", "nsys"]):
            with self.subTest(extra=extra), patch.object(
                sys,
                "argv",
                [
                    "performance_test.py",
                    "--input",
                    "s3://bucket/tpch",
                    "--data-source",
                    "vortex",
                    "--engine",
                    "gpu",
                    "--scale-factor",
                    "10",
                    *extra,
                ],
            ), patch.object(runner, "S3Input") as s3:
                with self.assertRaisesRegex(
                    SystemExit, "vortex requires a local directory"
                ):
                    runner.main()
                s3.assert_not_called()
        with self.assertRaisesRegex(ValueError, "local directory"):
            runner._build_views_sql("s3://bucket/tpch", data_source="vortex")
        parquet = runner._build_views_sql("s3://bucket/tpch/", data_source="parquet")
        self.assertIn("read_parquet('s3://bucket/tpch/nation/*.parquet')", parquet)

    def test_s3_parquet_saved_results_validation(self):
        reference = self.root / "duckdb"
        (reference / "q1").mkdir(parents=True)
        (reference / "q1" / "result.txt").write_text("(1,)\n")
        with patch.object(runner, "S3Input"), patch.object(
            sys,
            "argv",
            [
                "performance_test.py",
                "--input",
                "s3://bucket/tpch",
                "--data-source",
                "parquet",
                "--engine",
                "gpu",
                "--pin",
                "none",
                "--queries",
                "1",
                "--scale-factor",
                "10",
                "--validation",
                "--duckdb-results",
                str(reference),
            ],
        ), patch.object(
            runner,
            "setup_benchmark_dir",
            side_effect=RuntimeError("validated arguments"),
        ) as setup, contextlib.redirect_stdout(
            io.StringIO()
        ):
            with self.assertRaisesRegex(RuntimeError, "validated arguments"):
                runner.main()
            self.assertEqual(
                setup.call_args.kwargs["duckdb_results_source"], str(reference)
            )

    def test_cli_rejects_unsupported_input(self):
        for source in (
            "https://example.com/tpch",
            str(self.root / "missing"),
        ):
            with self.subTest(source=source), patch.object(
                sys,
                "argv",
                [
                    "performance_test.py",
                    "--input",
                    source,
                    "--data-source",
                    "vortex",
                    "--engine",
                    "gpu",
                    "--scale-factor",
                    "1",
                ],
            ):
                with self.assertRaisesRegex(
                    SystemExit, "vortex requires a local directory"
                ):
                    runner.main()
        regular_file = self.root / "nation.vortex"
        regular_file.touch()
        with patch.object(
            sys,
            "argv",
            [
                "performance_test.py",
                "--input",
                str(regular_file),
                "--data-source",
                "vortex",
                "--scale-factor",
                "1",
            ],
        ):
            with self.assertRaisesRegex(SystemExit, "local directory"):
                runner.main()
        with patch.object(
            sys,
            "argv",
            [
                "performance_test.py",
                "--input",
                str(self.root),
                "--data-source",
                "vortex",
                "--pin",
                "parquet",
                "--scale-factor",
                "1",
            ],
        ):
            with self.assertRaisesRegex(SystemExit, r"supports --pin gpu\|host\|none"):
                runner.main()

    def test_cli_accepts_local_vortex_pins(self):
        self.populate()
        for pin in ("gpu", "host"):
            with self.subTest(pin=pin), patch.object(
                sys,
                "argv",
                [
                    "performance_test.py",
                    "--input",
                    str(self.root),
                    "--data-source",
                    "vortex",
                    "--engine",
                    "gpu",
                    "--pin",
                    pin,
                    "--scale-factor",
                    "1",
                ],
            ), patch.object(
                runner,
                "setup_benchmark_dir",
                side_effect=RuntimeError("validated arguments"),
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                with self.assertRaisesRegex(RuntimeError, "validated arguments"):
                    runner.main()

    def test_cli_accepts_local_cpu_and_gpu_unpinned_inputs(self):
        for engine in ("cpu", "gpu", "both"):
            with self.subTest(engine=engine), patch.object(
                sys,
                "argv",
                [
                    "performance_test.py",
                    "--input",
                    str(self.root),
                    "--data-source",
                    "vortex",
                    "--engine",
                    engine,
                    "--pin",
                    "none",
                    "--scale-factor",
                    "1",
                ],
            ), patch.object(
                runner,
                "setup_benchmark_dir",
                side_effect=RuntimeError("validated arguments"),
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                with self.assertRaisesRegex(RuntimeError, "validated arguments"):
                    runner.main()


if __name__ == "__main__":
    unittest.main()
