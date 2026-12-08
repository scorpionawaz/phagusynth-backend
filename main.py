"""Orchestration API (FastAPI + AsyncIO) for PhaguSynth.

Provides REST & WebSocket endpoints for:
- Live Factory Studio preview & X-Ray normal/glare/bbox inspection
- High-throughput GPU batch generation with live CUDA/VRAM telemetry
- Live Adversarial VLM Benchmark Arena split-screen streaming
- Failure Taxonomy & Physics Degradation Analytics
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import csv
import io
import json
import random
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import (
    AVAILABLE_VLM_MODELS,
    BATCHES_DIR,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    OUTPUT_DIR,
    PREVIEWS_DIR,
    get_cors_origins,
    get_model_registry,
    has_live_api_key,
)
from backend.database import (
    complete_eval_run,
    create_eval_run,
    fetch_all_eval_results,
    fetch_analytics_summary,
    fetch_recent_batches,
    init_db,
    insert_eval_results,
    save_batch_record,
)
from backend.engine.recipe import PhysicsParams, SceneGraphRecipe, generate_recipe
from backend.eval.arena import evaluate_task_across_models, verify_provider_key
from backend.eval.tasks import compile_tasks
from backend.gpu_renderer.renderer import (
    get_gpu_engine,
    tensor_to_jpeg_b64,
    tensor_to_jpeg_bytes,
)
from backend.gpu_renderer.telemetry import GLOBAL_TELEMETRY


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    # Warm up synthesis engine (and pre-warm CUDA kernels when GPU is present; skip render warmup on CPU Cloud Run)
    engine = await asyncio.to_thread(get_gpu_engine)
    if engine.device.type == "cuda":
        await asyncio.to_thread(engine.warmup)
    yield


app = FastAPI(
    title="PhaguSynth Orchestration API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_origin_regex=r"https://.*\.vercel\.app|https://.*\.run\.app|https://.*\.a\.run\.app|http://localhost(:\d+)?|http://127\.0\.0\.1(:\d+)?|http://192\.168\.\d+\.\d+(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/")
@app.get("/healthz")
async def cloud_run_liveness() -> Dict[str, str]:
    """Fast liveness probe for Google Cloud Run and container orchestrators."""
    return {"status": "ok", "service": "phagusynth-api"}


# In-memory pub-sub channels for active batch jobs and arena runs
BATCH_JOBS: Dict[str, Dict[str, Any]] = {}
ARENA_RUNS: Dict[str, Dict[str, Any]] = {}


class PreviewRequest(BaseModel):
    seed: Optional[int] = None
    physics: PhysicsParams = Field(default_factory=PhysicsParams)
    include_aux: bool = True


class BatchStartRequest(BaseModel):
    count: int = Field(100, ge=1, le=10000)
    chunk_size: int = Field(16, ge=1, le=64)
    physics: PhysicsParams = Field(default_factory=PhysicsParams)
    randomize_physics: bool = True
    save_all_images: bool = True


class ArenaStartRequest(BaseModel):
    models: List[str] = Field(
        default_factory=lambda: ["gemini-2.5-flash", "gpt-4o", "claude-3-7-sonnet", "qwen2.5-vl-72b"]
    )
    num_strips: int = Field(8, ge=1, le=40)
    physics_mode: str = "degradation_sweep"  # "degradation_sweep" | "custom"
    custom_physics: Optional[PhysicsParams] = None
    task_categories: Optional[List[str]] = None
    api_keys: Optional[Dict[str, str]] = None


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    engine = get_gpu_engine()
    models = []
    for m in AVAILABLE_VLM_MODELS:
        models.append({
            "id": m.id,
            "name": m.name,
            "provider": m.provider,
            "description": m.description,
            "live_api_configured": has_live_api_key(m.id),
        })
    return {
        "status": "ok",
        "device": str(engine.device),
        "moderngl": engine.gl_info,
        "telemetry": GLOBAL_TELEMETRY.snapshot(),
        "models": models,
    }


@app.get("/api/telemetry")
async def get_telemetry() -> Dict[str, Any]:
    return GLOBAL_TELEMETRY.snapshot()


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(GLOBAL_TELEMETRY.snapshot())
            await asyncio.sleep(0.45)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


def _false_color_glare_rgb(g: np.ndarray) -> np.ndarray:
    g_rgb = np.zeros((g.shape[0], g.shape[1], 3), dtype=np.uint8)
    g_rgb[..., 0] = np.clip(g * 255.0 * 1.4, 0, 255).astype(np.uint8)
    g_rgb[..., 1] = np.clip(g * 210.0, 0, 255).astype(np.uint8)
    g_rgb[..., 2] = np.clip((1.0 - g) * 60.0 + g * 255.0, 0, 255).astype(np.uint8)
    return g_rgb


@app.post("/api/preview")
async def generate_preview(req: PreviewRequest) -> Dict[str, Any]:
    """Synthesize a single frame on GPU with warped bboxes, normal map, and glare heatmap."""
    engine = get_gpu_engine()
    recipe = generate_recipe(
        seed=req.seed,
        physics=req.physics,
        image_width=DEFAULT_WIDTH,
        image_height=DEFAULT_HEIGHT,
    )

    result = await asyncio.to_thread(
        engine.render_batch, [recipe], req.include_aux, True
    )

    img_np = result.images_uint8[0].numpy()
    img_b64 = tensor_to_jpeg_b64(img_np, quality=92)

    normal_b64 = None
    glare_b64 = None
    if req.include_aux and result.normal_maps is not None and result.glare_maps is not None:
        normal_b64 = tensor_to_jpeg_b64(result.normal_maps[0].numpy(), quality=85)
        glare_b64 = tensor_to_jpeg_b64(_false_color_glare_rgb(result.glare_maps[0].numpy()), quality=85)

    tasks = compile_tasks(result.recipes[0])

    return {
        "recipe": result.recipes[0].model_dump(),
        "tasks": [t.model_dump() for t in tasks],
        "image_b64": img_b64,
        "normal_map_b64": normal_b64,
        "glare_map_b64": glare_b64,
        "render_time_ms": round(result.elapsed_sec * 1000.0, 2),
        "throughput_ips": result.throughput_ips,
        "telemetry": GLOBAL_TELEMETRY.snapshot(),
    }


@app.post("/api/preview/download-zip")
async def download_preview_zip(req: PreviewRequest) -> Response:
    """Download a single synthesized strip with normal map, glare map, recipe JSON, and tasks JSON."""
    engine = get_gpu_engine()
    recipe = generate_recipe(
        seed=req.seed,
        physics=req.physics,
        image_width=DEFAULT_WIDTH,
        image_height=DEFAULT_HEIGHT,
    )
    result = await asyncio.to_thread(engine.render_batch, [recipe], True, False)
    rendered_rec = result.recipes[0]
    tasks = [t.model_dump() for t in compile_tasks(rendered_rec)]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{rendered_rec.recipe_id}.jpg", tensor_to_jpeg_bytes(result.images_uint8[0].numpy(), quality=94))
        if result.normal_maps is not None:
            zf.writestr(f"{rendered_rec.recipe_id}_normals.jpg", tensor_to_jpeg_bytes(result.normal_maps[0].numpy(), quality=90))
        if result.glare_maps is not None:
            zf.writestr(
                f"{rendered_rec.recipe_id}_glare_map.jpg",
                tensor_to_jpeg_bytes(_false_color_glare_rgb(result.glare_maps[0].numpy()), quality=90),
            )
        zf.writestr("recipe.json", rendered_rec.model_dump_json(indent=2))
        zf.writestr("tasks.json", json.dumps(tasks, indent=2))

    filename = f"phagusynth_{rendered_rec.recipe_id}.zip"
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _jitter_physics(base: PhysicsParams, rng: random.Random) -> PhysicsParams:
    return base.model_copy(
        update={
            "glare_intensity": round(max(0.0, min(1.0, base.glare_intensity + rng.uniform(-0.22, 0.22))), 3),
            "crinkle_depth": round(max(0.0, min(1.0, base.crinkle_depth + rng.uniform(-0.20, 0.20))), 3),
            "camera_tilt_deg": round(max(0.0, min(42.0, base.camera_tilt_deg + rng.uniform(-8.0, 10.0))), 2),
            "sensor_noise": round(max(0.0, min(1.0, base.sensor_noise + rng.uniform(-0.08, 0.10))), 3),
        }
    )


_IO_POOL = ThreadPoolExecutor(max_workers=8)


def _write_jpeg_file(path: Path, img_hwc: np.ndarray) -> None:
    path.write_bytes(tensor_to_jpeg_bytes(img_hwc, quality=90))


def _build_batch_zip(batch_id: str, batch_dir: Path, zip_path: Path) -> Path:
    images_dir = batch_dir / "images"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if images_dir.exists():
            for img_file in sorted(images_dir.glob("*.jpg")):
                zf.write(img_file, arcname=f"images/{img_file.name}")
        for img_file in sorted(batch_dir.glob("*.jpg")):
            zf.write(img_file, arcname=f"images/{img_file.name}")
        for meta_name in ("dataset.jsonl", "tasks.jsonl", "manifest.json"):
            meta_file = batch_dir / meta_name
            if meta_file.exists():
                zf.write(meta_file, arcname=meta_name)
        zf.writestr(
            "README_DATASET.md",
            (
                f"# PhaguSynth Dataset ({batch_id})\n\n"
                "- `images/*.jpg`: GPU-synthesized pharmaceutical blister packs (768x512 RGB).\n"
                "- `dataset.jsonl`: One JSON record per image containing full `SceneGraphRecipe`, physics parameters, adversarial traps, warped bounding boxes (`[ymin, xmin, ymax, xmax]` in `0..1000`), and compiled tasks.\n"
                "- `tasks.jsonl`: Flat VQA benchmark lines (`glare_micro_ocr`, `spatial_counting`, `dosage_safety`, `spatial_grounding`).\n"
                "- `manifest.json`: Batch generation telemetry and summary metadata.\n"
            ),
        )
    return zip_path


def _safe_batch_dir(batch_id: str) -> Path:
    if not batch_id or Path(batch_id).name != batch_id or ".." in batch_id:
        raise HTTPException(status_code=400, detail="Invalid batch_id")
    batch_dir = BATCHES_DIR / batch_id
    if not batch_dir.exists():
        raise HTTPException(status_code=404, detail="Batch directory not found")
    return batch_dir


async def _run_batch_job(batch_id: str, req: BatchStartRequest) -> None:
    engine = get_gpu_engine()
    batch_dir = BATCHES_DIR / batch_id
    images_dir = batch_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    job = BATCH_JOBS[batch_id]
    rng = random.Random(int(time.time() * 1000) & 0xFFFFFFFF)

    t_start = time.perf_counter()
    gpu_time_accum = 0.0
    saved_samples: List[Dict[str, Any]] = []
    # Persist all JPEGs when save_all_images is enabled (capped at 2,000 JPEGs per zip for disk safety; all recipes/tasks are always exported)
    max_disk_images = min(req.count, 2000) if req.save_all_images else min(req.count, 36)
    max_db_samples = min(req.count, 200)
    saved_image_count = 0
    total_tasks_exported = 0

    dataset_jsonl_path = batch_dir / "dataset.jsonl"
    tasks_jsonl_path = batch_dir / "tasks.jsonl"
    loop = asyncio.get_running_loop()

    with (
        dataset_jsonl_path.open("w", encoding="utf-8") as ds_f,
        tasks_jsonl_path.open("w", encoding="utf-8") as tk_f,
    ):
        done = 0
        # Keep progress responsive in CPU Cloud Run containers while saturating VRAM chunks on GPU hosts
        effective_chunk = req.chunk_size if engine.device.type == "cuda" else min(req.chunk_size, 2)
        while done < req.count:
            cur_b = min(effective_chunk, req.count - done)
            recipes: List[SceneGraphRecipe] = []
            for _ in range(cur_b):
                phys = _jitter_physics(req.physics, rng) if req.randomize_physics else req.physics
                recipes.append(
                    generate_recipe(
                        seed=rng.randint(1, 2**31 - 1),
                        physics=phys,
                        image_width=DEFAULT_WIDTH,
                        image_height=DEFAULT_HEIGHT,
                    )
                )

            res = await asyncio.to_thread(engine.render_batch, recipes, False, True)
            gpu_time_accum += res.elapsed_sec

            imgs_np = res.images_uint8.numpy()
            latest_b64 = tensor_to_jpeg_b64(imgs_np[0], quality=84)

            write_futures = []
            for idx_in_b, rec in enumerate(res.recipes):
                img_filename = f"{rec.recipe_id}.jpg"
                has_img = saved_image_count < max_disk_images
                if has_img:
                    img_path = images_dir / img_filename
                    write_futures.append(loop.run_in_executor(_IO_POOL, _write_jpeg_file, img_path, imgs_np[idx_in_b]))
                    saved_image_count += 1

                compiled = [t.model_dump() for t in compile_tasks(rec)]
                total_tasks_exported += len(compiled)

                rel_img = f"images/{img_filename}" if has_img else None
                ds_record = {
                    "recipe_id": rec.recipe_id,
                    "seed": rec.seed,
                    "image_file": rel_img,
                    "degradation_bucket": rec.degradation_bucket,
                    "recipe": rec.model_dump(),
                    "tasks": compiled,
                }
                ds_f.write(json.dumps(ds_record) + "\n")

                for t_item in compiled:
                    t_item_out = {**t_item, "image_file": rel_img}
                    tk_f.write(json.dumps(t_item_out) + "\n")

                if has_img and len(saved_samples) < max_db_samples:
                    saved_samples.append({
                        "recipe_id": rec.recipe_id,
                        "seed": rec.seed,
                        "image_path": f"/outputs/batches/{batch_id}/images/{img_filename}",
                        "degradation_bucket": rec.degradation_bucket,
                        "glare_intensity": rec.physics.glare_intensity,
                        "crinkle_depth": rec.physics.crinkle_depth,
                        "camera_tilt_deg": rec.physics.camera_tilt_deg,
                        "recipe_json": rec.model_dump_json(),
                    })

            if write_futures:
                await asyncio.gather(*write_futures)

            done += cur_b
            gpu_ips = round(done / max(gpu_time_accum, 1e-6), 2)
            job.update({
                "completed": done,
                "total": req.count,
                "saved_images": saved_image_count,
                "progress_pct": round((done / req.count) * 100.0, 1),
                "gpu_throughput_ips": gpu_ips,
                "latest_chunk_ips": res.throughput_ips,
                "latest_preview_b64": latest_b64,
                "latest_recipe": res.recipes[0].model_dump(),
                "telemetry": GLOBAL_TELEMETRY.snapshot(),
            })
            await asyncio.sleep(0.005)

    total_wall = time.perf_counter() - t_start
    gpu_ips_final = round(req.count / max(gpu_time_accum, 1e-6), 2)

    manifest = {
        "batch_id": batch_id,
        "created_at": time.time(),
        "total_strips": req.count,
        "saved_images": saved_image_count,
        "total_tasks": total_tasks_exported,
        "gpu_throughput_ips": gpu_ips_final,
        "gpu_elapsed_sec": round(gpu_time_accum, 3),
        "wall_elapsed_sec": round(total_wall, 3),
        "base_physics": req.physics.model_dump(),
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    await save_batch_record(
        batch_id=batch_id,
        count=req.count,
        throughput_ips=gpu_ips_final,
        elapsed_sec=round(gpu_time_accum, 3),
        physics_dict=req.physics.model_dump(),
        samples=saved_samples,
    )

    job.update({
        "status": "completed",
        "completed": req.count,
        "saved_images": saved_image_count,
        "total_tasks": total_tasks_exported,
        "progress_pct": 100.0,
        "gpu_throughput_ips": gpu_ips_final,
        "gpu_elapsed_sec": round(gpu_time_accum, 3),
        "wall_elapsed_sec": round(total_wall, 3),
        "download_zip_url": f"/api/batches/{batch_id}/download",
        "download_jsonl_url": f"/api/batches/{batch_id}/tasks.jsonl",
        "sample_gallery": [
            {
                "recipe_id": s["recipe_id"],
                "image_url": s["image_path"],
                "degradation_bucket": s["degradation_bucket"],
                "glare_intensity": s["glare_intensity"],
                "crinkle_depth": s["crinkle_depth"],
                "recipe": json.loads(s["recipe_json"]),
            }
            for s in saved_samples[:16]
        ],
    })


@app.post("/api/batches/start")
async def start_batch(req: BatchStartRequest) -> Dict[str, Any]:
    batch_id = f"batch_{uuid.uuid4().hex[:8]}"
    BATCH_JOBS[batch_id] = {
        "batch_id": batch_id,
        "status": "running",
        "completed": 0,
        "saved_images": 0,
        "total": req.count,
        "progress_pct": 0.0,
        "gpu_throughput_ips": 0.0,
        "sample_gallery": [],
    }
    asyncio.create_task(_run_batch_job(batch_id, req))
    return {"batch_id": batch_id, "status": "running", "total": req.count}


@app.get("/api/batches/{batch_id}")
async def get_batch_status(batch_id: str) -> Dict[str, Any]:
    job = BATCH_JOBS.get(batch_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found")
    return job


@app.get("/api/batches/{batch_id}/download")
async def download_batch_zip(batch_id: str) -> FileResponse:
    batch_dir = _safe_batch_dir(batch_id)
    job = BATCH_JOBS.get(batch_id)
    if job and job.get("status") == "running":
        raise HTTPException(status_code=409, detail="Batch is still rendering")

    zip_path = batch_dir / f"phagusynth_{batch_id}.zip"
    if not zip_path.exists():
        await asyncio.to_thread(_build_batch_zip, batch_id, batch_dir, zip_path)

    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename=f"phagusynth_{batch_id}.zip",
    )


@app.get("/api/batches/{batch_id}/tasks.jsonl")
async def download_batch_tasks_jsonl(batch_id: str) -> FileResponse:
    batch_dir = _safe_batch_dir(batch_id)
    tasks_path = batch_dir / "tasks.jsonl"
    if not tasks_path.exists():
        raise HTTPException(status_code=404, detail="tasks.jsonl not found for this batch")
    return FileResponse(
        path=tasks_path,
        media_type="application/x-ndjson",
        filename=f"phagusynth_{batch_id}_tasks.jsonl",
    )


@app.get("/api/batches")
async def list_batches() -> Dict[str, Any]:
    rows = await fetch_recent_batches(limit=12)
    enriched = []
    for r in rows:
        bid = r["batch_id"]
        bdir = BATCHES_DIR / bid
        manifest_p = bdir / "manifest.json"
        saved_imgs = r["count"]
        if manifest_p.exists():
            try:
                saved_imgs = json.loads(manifest_p.read_text(encoding="utf-8")).get("saved_images", r["count"])
            except Exception:
                pass
        enriched.append({
            **r,
            "saved_images": saved_imgs,
            "dataset_ready": bdir.exists(),
            "download_zip_url": f"/api/batches/{bid}/download",
            "download_jsonl_url": f"/api/batches/{bid}/tasks.jsonl",
        })
    return {"batches": enriched}


@app.websocket("/ws/batches/{batch_id}")
async def ws_batch_progress(websocket: WebSocket, batch_id: str) -> None:
    await websocket.accept()
    try:
        while True:
            job = BATCH_JOBS.get(batch_id)
            if not job:
                await websocket.send_json({"error": "Batch not found"})
                break
            await websocket.send_json(job)
            if job.get("status") in ("completed", "failed"):
                break
            await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        pass


async def _run_arena_job(run_id: str, req: ArenaStartRequest) -> None:
    engine = get_gpu_engine()
    arena_dir = OUTPUT_DIR / "arena" / run_id
    arena_dir.mkdir(parents=True, exist_ok=True)
    run_state = ARENA_RUNS[run_id]

    rng = random.Random(int(time.time() * 1000) & 0xFFFFFFFF)
    recipes: List[SceneGraphRecipe] = []
    for i in range(req.num_strips):
        if req.physics_mode == "degradation_sweep":
            t = i / max(req.num_strips - 1, 1)
            # Sweep glare, crinkle, and camera tilt systematically from easy to extreme
            phys = PhysicsParams(
                glare_intensity=round(0.10 + 0.85 * t, 3),
                crinkle_depth=round(0.10 + 0.80 * t, 3),
                camera_tilt_deg=round(4.0 + 32.0 * t, 2),
                popped_ratio=0.32,
                crushed_ratio=0.10,
                sensor_noise=round(0.05 + 0.35 * t, 3),
                motion_blur=round(0.04 + 0.25 * t, 3),
                enable_lookalike_trap=True,
                enable_orientation_trap=(i % 2 == 1),
            )
        else:
            phys = req.custom_physics or PhysicsParams()

        recipes.append(
            generate_recipe(
                seed=rng.randint(1, 2**31 - 1),
                physics=phys,
                image_width=DEFAULT_WIDTH,
                image_height=DEFAULT_HEIGHT,
            )
        )

    # Render entire Arena dataset in VRAM in one GPU pass!
    render_res = await asyncio.to_thread(engine.render_batch, recipes, False, True)
    imgs_np = render_res.images_uint8.numpy()

    all_items = []
    allowed_cats = set(req.task_categories) if req.task_categories else None
    for idx, rec in enumerate(render_res.recipes):
        img_name = f"{rec.recipe_id}.jpg"
        img_path = arena_dir / img_name
        jpg_bytes = tensor_to_jpeg_bytes(imgs_np[idx], quality=90)
        await asyncio.to_thread(img_path.write_bytes, jpg_bytes)
        img_url = f"/outputs/arena/{run_id}/{img_name}"
        img_b64 = tensor_to_jpeg_b64(imgs_np[idx], quality=88)

        tasks = compile_tasks(rec)
        if allowed_cats:
            tasks = [t for t in tasks if t.category in allowed_cats]
        for t in tasks:
            all_items.append((rec, t, img_url, img_b64))

    run_state["total_tasks"] = len(all_items)
    await create_eval_run(run_id, req.models, len(all_items))

    async with httpx.AsyncClient() as client:
        for step_idx, (rec, task, img_url, img_b64) in enumerate(all_items):
            preds = await evaluate_task_across_models(
                client=client,
                model_ids=req.models,
                recipe=rec,
                task=task,
                image_jpeg_b64=img_b64,
                api_keys=req.api_keys,
            )

            # Persist in SQLite
            db_rows = []
            for p in preds:
                db_rows.append({
                    "run_id": run_id,
                    "task_id": task.task_id,
                    "recipe_id": rec.recipe_id,
                    "model_id": p.model_id,
                    "model_name": p.model_name,
                    "mode": p.mode,
                    "category": task.category,
                    "degradation_bucket": task.degradation_bucket,
                    "glare_intensity": rec.physics.glare_intensity,
                    "crinkle_depth": rec.physics.crinkle_depth,
                    "camera_tilt_deg": rec.physics.camera_tilt_deg,
                    "passed": p.passed,
                    "score": p.score,
                    "iou": p.iou,
                    "latency_ms": p.latency_ms,
                    "tokens_used": p.tokens_used,
                    "failure_category": p.failure_category,
                    "question": task.question,
                    "ground_truth": task.ground_truth_display,
                    "raw_response": p.raw_response,
                    "normalized_prediction": p.normalized_prediction,
                    "image_url": img_url,
                })
            await insert_eval_results(db_rows)

            # Update running scoreboard
            sb = run_state["scoreboard"]
            for p in preds:
                entry = sb.setdefault(
                    p.model_id,
                    {"model_id": p.model_id, "model_name": p.model_name, "passed": 0, "total": 0, "mode": p.mode},
                )
                entry["total"] += 1
                if p.passed:
                    entry["passed"] += 1
                entry["accuracy_pct"] = round((entry["passed"] / entry["total"]) * 100.0, 1)

            event_payload = {
                "step": step_idx + 1,
                "total_tasks": len(all_items),
                "recipe": rec.model_dump(),
                "task": task.model_dump(),
                "image_url": img_url,
                "image_b64": img_b64,
                "predictions": [p.model_dump() for p in preds],
            }
            run_state["current_event"] = event_payload
            run_state["history"].append({
                "step": step_idx + 1,
                "task_id": task.task_id,
                "category_label": task.category_label,
                "degradation_bucket": task.degradation_bucket,
                "ground_truth": task.ground_truth_display,
                "image_url": img_url,
                "predictions": [p.model_dump() for p in preds],
            })
            run_state["completed_tasks"] = step_idx + 1

    await complete_eval_run(run_id, "completed")
    run_state["status"] = "completed"


@app.post("/api/arena/verify-key")
async def verify_arena_key(payload: Dict[str, str]) -> Dict[str, Any]:
    """Validate a pasted VLM provider key before starting a live benchmark run."""
    provider = (payload.get("provider") or "").strip().lower()
    api_key = payload.get("api_key") or ""
    return await verify_provider_key(provider, api_key)


@app.post("/api/arena/start")
async def start_arena(req: ArenaStartRequest) -> Dict[str, Any]:
    registry = get_model_registry()
    valid_models = [m for m in req.models if m in registry]
    if len(valid_models) < 1:
        raise HTTPException(status_code=400, detail="Select at least 1 valid model")
    req.models = valid_models[:4]

    run_id = f"arena_{uuid.uuid4().hex[:8]}"
    ARENA_RUNS[run_id] = {
        "run_id": run_id,
        "status": "running",
        "models": req.models,
        "completed_tasks": 0,
        "total_tasks": req.num_strips * (len(req.task_categories) if req.task_categories else 4),
        "scoreboard": {},
        "current_event": None,
        "history": [],
    }
    asyncio.create_task(_run_arena_job(run_id, req))
    return {"run_id": run_id, "status": "running", "models": req.models}


@app.get("/api/arena/{run_id}")
async def get_arena_status(run_id: str) -> Dict[str, Any]:
    run_state = ARENA_RUNS.get(run_id)
    if not run_state:
        raise HTTPException(status_code=404, detail="Arena run not found")
    return run_state


@app.websocket("/ws/arena/{run_id}")
async def ws_arena_stream(websocket: WebSocket, run_id: str) -> None:
    await websocket.accept()
    last_step = -1
    try:
        while True:
            run_state = ARENA_RUNS.get(run_id)
            if not run_state:
                await websocket.send_json({"error": "Arena run not found"})
                break
            cur_step = run_state.get("completed_tasks", 0)
            if cur_step != last_step or run_state.get("status") == "completed":
                last_step = cur_step
                await websocket.send_json({
                    "run_id": run_id,
                    "status": run_state["status"],
                    "completed_tasks": run_state["completed_tasks"],
                    "total_tasks": run_state["total_tasks"],
                    "scoreboard": list(run_state["scoreboard"].values()),
                    "current_event": run_state["current_event"],
                    "recent_history": run_state["history"][-12:],
                })
            if run_state.get("status") in ("completed", "failed"):
                break
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass


@app.get("/api/analytics")
async def get_analytics(run_id: Optional[str] = None) -> Dict[str, Any]:
    return await fetch_analytics_summary(run_id=run_id)


@app.get("/api/analytics/export")
async def export_analytics(format: str = "csv", run_id: Optional[str] = None) -> Response:
    """Export all VLM evaluation results and failure taxonomy logs as CSV or JSON."""
    rows = await fetch_all_eval_results(run_id=run_id)
    fmt = format.lower().strip()
    if fmt == "json":
        summary = await fetch_analytics_summary(run_id=run_id)
        payload = {"summary": summary, "records": rows}
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="phagusynth_eval_results.json"'},
        )

    output = io.StringIO()
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    else:
        output.write("id,run_id,task_id,recipe_id,model_id,passed,failure_category\n")
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="phagusynth_eval_results.csv"'},
    )
