"""Async SQLite persistence for PharmaGuard-Synth batches, recipes, and benchmark results."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional
import aiosqlite

from backend.config import DB_PATH


async def init_db() -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS batches (
                batch_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                count INTEGER NOT NULL,
                throughput_ips REAL NOT NULL,
                elapsed_sec REAL NOT NULL,
                physics_json TEXT NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS samples (
                recipe_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                seed INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                degradation_bucket TEXT NOT NULL,
                glare_intensity REAL NOT NULL,
                crinkle_depth REAL NOT NULL,
                camera_tilt_deg REAL NOT NULL,
                recipe_json TEXT NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_runs (
                run_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                models_json TEXT NOT NULL,
                total_tasks INTEGER NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                recipe_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                mode TEXT NOT NULL,
                category TEXT NOT NULL,
                degradation_bucket TEXT NOT NULL,
                glare_intensity REAL NOT NULL,
                crinkle_depth REAL NOT NULL,
                camera_tilt_deg REAL NOT NULL,
                passed INTEGER NOT NULL,
                score REAL NOT NULL,
                iou REAL,
                latency_ms REAL NOT NULL,
                tokens_used INTEGER NOT NULL,
                failure_category TEXT,
                question TEXT NOT NULL,
                ground_truth TEXT NOT NULL,
                raw_response TEXT NOT NULL,
                normalized_prediction TEXT NOT NULL,
                image_url TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        await db.commit()


async def save_batch_record(
    batch_id: str,
    count: int,
    throughput_ips: float,
    elapsed_sec: float,
    physics_dict: Dict[str, Any],
    samples: List[Dict[str, Any]],
) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO batches (batch_id, created_at, count, throughput_ips, elapsed_sec, physics_json) VALUES (?, ?, ?, ?, ?, ?)",
            (batch_id, time.time(), count, throughput_ips, elapsed_sec, json.dumps(physics_dict)),
        )
        await db.executemany(
            """
            INSERT OR REPLACE INTO samples
            (recipe_id, batch_id, seed, image_path, degradation_bucket, glare_intensity, crinkle_depth, camera_tilt_deg, recipe_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s["recipe_id"],
                    batch_id,
                    s["seed"],
                    s["image_path"],
                    s["degradation_bucket"],
                    s["glare_intensity"],
                    s["crinkle_depth"],
                    s["camera_tilt_deg"],
                    s["recipe_json"],
                )
                for s in samples
            ],
        )
        await db.commit()


async def create_eval_run(run_id: str, models: List[str], total_tasks: int) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO eval_runs (run_id, created_at, models_json, total_tasks, status) VALUES (?, ?, ?, ?, ?)",
            (run_id, time.time(), json.dumps(models), total_tasks, "running"),
        )
        await db.commit()


async def complete_eval_run(run_id: str, status: str = "completed") -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE eval_runs SET status = ? WHERE run_id = ?", (status, run_id))
        await db.commit()


async def insert_eval_results(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executemany(
            """
            INSERT INTO eval_results (
                run_id, task_id, recipe_id, model_id, model_name, mode, category,
                degradation_bucket, glare_intensity, crinkle_depth, camera_tilt_deg,
                passed, score, iou, latency_ms, tokens_used, failure_category,
                question, ground_truth, raw_response, normalized_prediction, image_url, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["run_id"], r["task_id"], r["recipe_id"], r["model_id"], r["model_name"],
                    r["mode"], r["category"], r["degradation_bucket"], r["glare_intensity"],
                    r["crinkle_depth"], r["camera_tilt_deg"], 1 if r["passed"] else 0,
                    r["score"], r.get("iou"), r["latency_ms"], r["tokens_used"],
                    r.get("failure_category"), r["question"], r["ground_truth"],
                    r["raw_response"], r["normalized_prediction"], r["image_url"], time.time()
                )
                for r in rows
            ],
        )
        await db.commit()


async def fetch_analytics_summary(run_id: Optional[str] = None) -> Dict[str, Any]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        where = "WHERE run_id = ?" if run_id else ""
        params: tuple = (run_id,) if run_id else ()

        cur = await db.execute(f"SELECT * FROM eval_results {where} ORDER BY id DESC", params)
        rows = [dict(r) for r in await cur.fetchall()]

        if not rows:
            return {
                "total_evaluations": 0,
                "model_summary": [],
                "glare_curve": [],
                "crinkle_curve": [],
                "bucket_accuracy": [],
                "failure_matrix": [],
                "failure_gallery": [],
            }

        # Aggregate per-model overall stats
        models = sorted(list({r["model_id"] for r in rows}))
        model_names = {r["model_id"]: r["model_name"] for r in rows}

        model_summary = []
        for mid in models:
            mrows = [r for r in rows if r["model_id"] == mid]
            acc = sum(r["passed"] for r in mrows) / max(len(mrows), 1)
            avg_lat = sum(r["latency_ms"] for r in mrows) / max(len(mrows), 1)
            model_summary.append({
                "model_id": mid,
                "model_name": model_names[mid],
                "total": len(mrows),
                "passed": sum(r["passed"] for r in mrows),
                "accuracy_pct": round(acc * 100.0, 1),
                "avg_latency_ms": round(avg_lat, 1),
            })

        # Physics degradation curves (bin 0.0..1.0 into 5 bins: 0.1, 0.3, 0.5, 0.7, 0.9)
        def build_curve(field: str) -> List[Dict[str, Any]]:
            bins = [(0.0, 0.2, "0.1"), (0.2, 0.4, "0.3"), (0.4, 0.6, "0.5"), (0.6, 0.8, "0.7"), (0.8, 1.01, "0.9")]
            curve = []
            for lo, hi, label in bins:
                pt: Dict[str, Any] = {"level": label}
                has_any = False
                for mid in models:
                    brows = [r for r in rows if r["model_id"] == mid and lo <= r[field] < hi]
                    if brows:
                        has_any = True
                        pt[mid] = round((sum(r["passed"] for r in brows) / len(brows)) * 100.0, 1)
                if has_any:
                    curve.append(pt)
            return curve

        # Bucket accuracy
        buckets = ["low_glare", "high_glare", "heavy_crinkle", "extreme_angle"]
        bucket_acc = []
        for bk in buckets:
            pt: Dict[str, Any] = {"bucket": bk}
            for mid in models:
                brows = [r for r in rows if r["model_id"] == mid and r["degradation_bucket"] == bk]
                pt[mid] = round((sum(r["passed"] for r in brows) / len(brows)) * 100.0, 1) if brows else None
            bucket_acc.append(pt)

        # Error breakdown matrix
        failure_cats = ["Glare Hallucination", "Counting Error", "Dosage Misread", "Spatial Grounding Miss"]
        failure_matrix = []
        for fc in failure_cats:
            row_entry: Dict[str, Any] = {"failure_category": fc}
            total_fc = 0
            for mid in models:
                cnt = sum(1 for r in rows if r["model_id"] == mid and not r["passed"] and r["failure_category"] == fc)
                row_entry[mid] = cnt
                total_fc += cnt
            row_entry["total"] = total_fc
            failure_matrix.append(row_entry)

        # Clickable failure gallery (latest 36 failures)
        failures = [r for r in rows if not r["passed"]][:36]

        return {
            "total_evaluations": len(rows),
            "models": [{"id": mid, "name": model_names[mid]} for mid in models],
            "model_summary": model_summary,
            "glare_curve": build_curve("glare_intensity"),
            "crinkle_curve": build_curve("crinkle_depth"),
            "bucket_accuracy": bucket_acc,
            "failure_matrix": failure_matrix,
            "failure_gallery": failures,
        }


async def fetch_recent_batches(limit: int = 10) -> List[Dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM batches ORDER BY created_at DESC LIMIT ?", (limit,))
        return [dict(r) for r in await cur.fetchall()]


async def fetch_all_eval_results(run_id: Optional[str] = None) -> List[Dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        where = "WHERE run_id = ?" if run_id else ""
        params: tuple = (run_id,) if run_id else ()
        cur = await db.execute(f"SELECT * FROM eval_results {where} ORDER BY id ASC", params)
        return [dict(r) for r in await cur.fetchall()]
