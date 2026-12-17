# Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0.
"""Test pin lifetimes and input formats in the TPC-H benchmark runner."""

import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import performance_test as bench
from tpch_pin_columns import QUERY_COLUMNS, union_columns_by_table


class Connection:
    def __init__(self, fail_table=None):
        self.sql = []
        self.fail_table = fail_table
        self.closed = False

    def execute(self, sql):
        self.sql.append(sql)
        if sql.startswith("CALL pin_table") and f"name='{self.fail_table}'" in sql:
            raise RuntimeError("pin failed")
        return self

    def fetchall(self):
        return [(42,)]

    def close(self):
        self.closed = True


class PinningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for table in ("lineitem", "part"):
            (self.root / f"{table}.parquet").touch()
            (self.root / f"{table}.vortex").touch()
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {}, clear=True).start()
        patch.object(bench, "PIN_COMPRESSION_PLAN_DIR", None).start()

    def run_benchmark(
        self,
        runner,
        scope=None,
        after=0,
        *,
        con=None,
        pin="gpu",
        profile=None,
        queries=(6, 14),
        pin_compression=None,
        iterations=3,
        result_format="rows",
        **options,
    ):
        con = con or Connection()
        output = io.StringIO()
        writer = bench.RuntimeCsv(csv.writer(output), len(queries))
        writer.pin_compression = pin_compression
        writer.result_format = result_format
        writer.parquet_compression = "snappy"
        with patch.object(bench, "open_connection", return_value=con), patch.dict(
            os.environ, {"SIRIUS_PIN_TIER": pin}
        ):
            runner(
                str(self.root),
                queries,
                [("sirius", True)],
                iterations,
                writer,
                benchmark_dir=str(self.root),
                pin=pin,
                profile=profile or {"drop_scope": "none"},
                query_texts={"q6": "SELECT 6", "q14": "SELECT 14"},
                pin_after_iteration=after,
                **options,
                **({"pin_scope": scope} if scope is not None else {}),
            )
        self.assertTrue(con.closed)
        return con, list(csv.reader(io.StringIO(output.getvalue())))

    def test_union_contains_only_selected_tables_and_columns(self):
        self.assertEqual(
            union_columns_by_table([6]),
            {table: sorted(cols) for table, cols in QUERY_COLUMNS[6].items()},
        )
        columns = union_columns_by_table([6, 14])
        self.assertEqual(set(columns), {"lineitem", "part"})
        self.assertEqual(
            set(columns["lineitem"]),
            set(QUERY_COLUMNS[6]["lineitem"]) | set(QUERY_COLUMNS[14]["lineitem"]),
        )

    def test_union_pins_once_across_queries_and_iterations(self):
        for runner in (bench.run_grouped, bench.run_sequential):
            with self.subTest(runner=runner.__name__):
                con, runs = self.run_benchmark(runner, "union")
                first_query = con.sql.index("SELECT 6")
                pins = [sql for sql in con.sql if sql.startswith("CALL pin_table")]
                self.assertEqual(len(pins), 2)
                self.assertTrue(all(sql in con.sql[:first_query] for sql in pins))
                self.assertEqual(
                    con.sql[-2:],
                    ["CALL unpin_table('part');", "CALL unpin_table('lineitem');"],
                )
                self.assertCountEqual(
                    [(row[1], row[2]) for row in runs],
                    [(f"q{q}", str(i)) for q in (6, 14) for i in range(3)],
                )
                for q in (6, 14):
                    result = self.root / "sirius" / f"q{q}" / "result.txt"
                    self.assertEqual(result.read_text(), "(42,)\n")

    def test_delayed_query_pins_after_requested_iteration(self):
        con, _ = self.run_benchmark(bench.run_grouped, after=1)
        q6 = [i for i, sql in enumerate(con.sql) if sql == "SELECT 6"]
        pins = [i for i, sql in enumerate(con.sql) if sql.startswith("CALL pin_table")]
        self.assertEqual(len(pins), 3)
        self.assertLess(q6[0], pins[0])
        self.assertLess(pins[0], q6[1])
        self.assertLess(q6[-1], con.sql.index("CALL unpin_table('lineitem');"))
        self.assertLess(q6[-1], pins[1])

    def test_sequential_default_pins_once_after_the_requested_round(self):
        con, _ = self.run_benchmark(bench.run_sequential, after=1)
        q6 = [i for i, sql in enumerate(con.sql) if sql == "SELECT 6"]
        first_q14 = con.sql.index("SELECT 14")
        pins = [i for i, sql in enumerate(con.sql) if sql.startswith("CALL pin_table")]
        self.assertEqual(len(pins), 2)
        self.assertLess(first_q14, pins[0])
        self.assertLess(pins[1], q6[1])

    def test_parquet_pins_cover_every_query_after_cache_resets(self):
        for runner, drop_scope, resets in (
            (bench.run_grouped, "group", 2),
            (bench.run_grouped, "run", 6),
            (bench.run_sequential, "iteration", 3),
            (bench.run_sequential, "run", 6),
        ):
            for scope in ("query", "union"):
                with self.subTest(runner=runner.__name__, drop=drop_scope, scope=scope):
                    con, runs = self.run_benchmark(
                        runner,
                        scope,
                        pin="parquet",
                        profile={
                            "drop_scope": drop_scope,
                            "reset_cache_between": True,
                            "drop_os_cache_between": False,
                        },
                    )
                    self.assertEqual(len(runs), 6)
                    self.assertEqual(
                        con.sql.count("CALL reset_sirius_cache();"), resets
                    )
                    pinned = set()
                    for sql in con.sql:
                        if sql.startswith("CALL reset_sirius_cache"):
                            pinned.clear()
                        elif sql.startswith("CALL pin_table"):
                            self.assertIn("tier='parquet'", sql)
                            pinned.add(sql.split("name='")[1].split("'")[0])
                        elif sql.startswith("CALL unpin_table"):
                            pinned.remove(sql.split("'")[1])
                        elif sql.startswith("SELECT"):
                            expected = {"lineitem", "part"}
                            if scope == "query" and sql == "SELECT 6":
                                expected = {"lineitem"}
                            self.assertEqual(pinned, expected)
                    self.assertFalse(pinned)

    def test_sequential_keep_going_skips_only_failed_query_pins(self):
        with patch.object(
            bench.duckdb, "InterruptException", InterruptedError, create=True
        ):
            con, runs = self.run_benchmark(
                bench.run_sequential,
                "query",
                con=Connection(fail_table="part"),
                queries=(14, 6),
                keep_going=True,
            )
        self.assertEqual(runs[0], ["sirius", "q14", "0", "nan"])
        self.assertEqual([row[1] for row in runs[1:]], ["q6"] * 3)
        self.assertNotIn("SELECT 14", con.sql)
        self.assertEqual(con.sql.count("SELECT 6"), 3)
        self.assertEqual(con.sql.count("CALL unpin_table('lineitem');"), 4)
        error = self.root / "sirius" / "q14" / "error.txt"
        self.assertIn("iter0 pin: RuntimeError: pin failed", error.read_text())

    def test_sequential_keep_going_propagates_pin_interrupts(self):
        for scope in ("query", "union"):
            with self.subTest(scope=scope), patch.object(
                bench, "_query_pins", side_effect=KeyboardInterrupt
            ):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_benchmark(bench.run_sequential, scope, keep_going=True)

    def test_grouped_union_pin_failure_isolated_across_resets(self):
        class RenewalFailure(Connection):
            def execute(self, sql):
                if sql == "SELECT 6":
                    self.fail_table = "part"
                return super().execute(sql)

        for drop_scope, renewal in (
            ("none", False),
            ("group", False),
            ("run", False),
            ("run", True),
        ):
            with self.subTest(drop_scope=drop_scope, renewal=renewal):
                con, runs = self.run_benchmark(
                    bench.run_grouped,
                    "union",
                    con=RenewalFailure() if renewal else Connection(fail_table="part"),
                    pin="parquet",
                    keep_going=True,
                    profile={
                        "drop_scope": drop_scope,
                        "reset_cache_between": drop_scope != "none",
                        "drop_os_cache_between": False,
                    },
                )
                self.assertEqual(con.sql.count("SELECT 6"), 3)
                self.assertNotIn("SELECT 14", con.sql)
                self.assertEqual(
                    [r[1:3] for r in runs[:-1]], [["q6", str(i)] for i in range(3)]
                )
                self.assertEqual(runs[-1], ["sirius", "q14", "0", "nan"])
                # After the failed union, only Q14 should try part again.
                self.assertEqual(
                    sum("name='part'" in sql for sql in con.sql), 3 if renewal else 2
                )
                self.assertEqual(
                    con.sql.count("CALL unpin_table('lineitem');"),
                    sum("name='lineitem'" in sql for sql in con.sql),
                )

    def test_sequential_union_pin_failure_isolated_across_resets(self):
        for drop_scope in ("iteration", "run"):
            with self.subTest(drop_scope=drop_scope), patch.object(
                bench.duckdb, "InterruptException", InterruptedError, create=True
            ):
                con, runs = self.run_benchmark(
                    bench.run_sequential,
                    "union",
                    con=Connection(fail_table="part"),
                    queries=(14, 6),
                    pin="parquet",
                    keep_going=True,
                    profile={
                        "drop_scope": drop_scope,
                        "reset_cache_between": True,
                        "drop_os_cache_between": False,
                    },
                )
                self.assertEqual(runs[0], ["sirius", "q14", "0", "nan"])
                self.assertEqual(
                    [r[1:3] for r in runs[1:]], [["q6", str(i)] for i in range(3)]
                )
                self.assertNotIn("SELECT 14", con.sql)
                self.assertEqual(con.sql.count("SELECT 6"), 3)
                after_first = con.sql[con.sql.index("SELECT 6") + 1 :]
                self.assertFalse(any("name='part'" in sql for sql in after_first))
                error = self.root / "sirius" / "q14" / "error.txt"
                self.assertIn("iter0 pin: RuntimeError: pin failed", error.read_text())

    def test_sequential_union_renewal_failure_does_not_blame_current_query(self):
        class RenewalFailure(Connection):
            def execute(self, sql):
                if sql == "SELECT 14":
                    self.fail_table = "part"
                return super().execute(sql)

        with patch.object(
            bench.duckdb, "InterruptException", InterruptedError, create=True
        ):
            con, runs = self.run_benchmark(
                bench.run_sequential,
                "union",
                con=RenewalFailure(),
                queries=(14, 6),
                pin="parquet",
                keep_going=True,
                profile={
                    "drop_scope": "run",
                    "reset_cache_between": True,
                    "drop_os_cache_between": False,
                },
            )
        self.assertEqual(con.sql.count("SELECT 14"), 1)
        self.assertEqual(con.sql.count("SELECT 6"), 3)
        self.assertEqual(
            [row for row in runs if row[3] == "nan"], [["sirius", "q14", "1", "nan"]]
        )

    def test_sequential_s3_wildcard_pin_after_parquet_export(self):
        wildcard = "s3://bucket/tpch/lineitem/*.parquet"
        s3 = Mock()
        s3.pin_globs.return_value = {"lineitem": wildcard}

        class RemoteConnection(Connection):
            gpu_enabled = True

            def execute(self, sql):
                if sql.startswith("SET gpu_execution"):
                    self.gpu_enabled = sql.rstrip(";").endswith("true")
                if wildcard in sql and not self.gpu_enabled:
                    raise RuntimeError("S3 wildcard expansion requires GPU execution")
                return super().execute(sql)

        def read_metadata(con, *args, **kwargs):
            self.assertFalse(con.gpu_enabled)

        with patch.object(
            bench, "copy_statements", return_value=([], "COPY (SELECT 6)", [])
        ), patch.object(
            bench, "export_metadata", side_effect=read_metadata
        ) as readback:
            con, runs = self.run_benchmark(
                bench.run_sequential,
                "union",
                con=RemoteConnection(),
                queries=(6,),
                iterations=2,
                pin="parquet",
                result_format="parquet",
                s3_input=s3,
                profile={
                    "drop_scope": "iteration",
                    "reset_cache_between": True,
                    "drop_os_cache_between": False,
                },
            )
        self.assertEqual(len(runs), 2)
        self.assertEqual(sum(wildcard in sql for sql in con.sql), 2)
        self.assertEqual(readback.call_count, 2)
        self.assertTrue(con.gpu_enabled)

    def test_in_process_vortex_pin_compression(self):
        for runner in (bench.run_grouped, bench.run_sequential):
            for setting in (True, False, None):
                with self.subTest(runner=runner.__name__, setting=setting):
                    con, _ = self.run_benchmark(
                        runner, data_source="vortex", pin_compression=setting
                    )
                    pins = [sql for sql in con.sql if sql.startswith("CALL pin_table")]
                    self.assertTrue(pins)
                    for sql in pins:
                        if setting is None:
                            self.assertNotIn("compression", sql)
                        else:
                            self.assertIn(f"compression => {str(setting).lower()}", sql)

    def test_pin_failure_unpins_successful_tables(self):
        con = Connection(fail_table="part")
        with self.assertRaisesRegex(RuntimeError, "pin failed"):
            with bench.pinned_tables(
                con,
                union_columns_by_table([6, 14]),
                str(self.root),
                "parquet",
            ):
                self.fail("failed pin must not run queries")
        self.assertEqual(con.sql[-1], "CALL unpin_table('lineitem');")

    def test_mixed_sources_pin_each_table_with_its_format_and_tier(self):
        con = Connection()
        with patch.dict(
            os.environ,
            {
                "SIRIUS_PARQUET_TABLES": "part",
                "SIRIUS_PARQUET_TABLES_DIR": str(self.root),
                "SIRIUS_PIN_TIER": "gpu",
                "SIRIUS_PIN_TIER_PART": "host",
            },
        ), patch.object(bench, "PIN_COMPRESSION_PLAN_DIR", "/plans"):
            with bench.pinned_tables(
                con,
                union_columns_by_table([6, 14]),
                str(self.root),
                "vortex",
            ):
                pass
        lineitem, part = [sql for sql in con.sql if sql.startswith("CALL pin_table")]
        self.assertIn("lineitem.vortex', format='vortex', tier='gpu'", lineitem)
        self.assertIn("part.parquet', tier='host'", part)
        self.assertNotIn("compression", lineitem)
        self.assertNotIn("compression", part)

    def test_query_error_still_unpins_the_union(self):
        con = Connection()
        with self.assertRaisesRegex(ValueError, "query failed"):
            with bench.pinned_tables(
                con,
                union_columns_by_table([6, 14]),
                str(self.root),
                "parquet",
            ):
                raise ValueError("query failed")
        self.assertEqual(
            con.sql[-2:], ["CALL unpin_table('part');", "CALL unpin_table('lineitem');"]
        )


if __name__ == "__main__":
    unittest.main()
