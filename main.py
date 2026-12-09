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
from typing import Any, Dict, List, Literal, Optional

import httpx
import numpy as np
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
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
    resolve_model_id,
    resolve_vlm_spec,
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
from backend.eval.arena import (
    evaluate_multi_image_bundle_across_models,
    evaluate_strip_bundle_across_models,
    evaluate_task_across_models,
    list_gemini_vision_models,
    verify_provider_key,
)
from backend.eval.pdf_report import generate_arena_pdf_report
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
    allow_origins=["*"],
    allow_credentials=False,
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
        default_factory=lambda: ["gemini-3.5-flash-lite", "gpt-4o", "claude-3-7-sonnet", "qwen2.5-vl-72b"]
    )
    num_strips: int = Field(15, ge=1, le=25)
    images_per_call: int = Field(5, ge=1, le=5)
    benchmark_mode: Literal["cost_saving", "express"] = "express"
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
            "fold_count": max(0, min(4, base.fold_count + rng.choice([-1, 0, 0, 1]))),
            "fold_angle_deg": round(max(0.0, min(55.0, base.fold_angle_deg + rng.uniform(-10.0, 12.0))), 1),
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
                fold_count=0 if t < 0.15 else (1 if t < 0.50 else (2 if t < 0.82 else 3)),
                fold_angle_deg=round(10.0 + 38.0 * t, 1),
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

    strip_batches = []
    allowed_cats = set(req.task_categories) if req.task_categories else None
    is_cost_saving = req.benchmark_mode == "cost_saving"
    chunk_n = max(1, min(req.images_per_call, 5))
    jpg_quality = 76 if is_cost_saving and chunk_n > 1 else (80 if is_cost_saving else 86)
    total_tasks = 0

    for idx, rec in enumerate(render_res.recipes):
        img_name = f"{rec.recipe_id}.jpg"
        img_path = arena_dir / img_name
        jpg_bytes = tensor_to_jpeg_bytes(imgs_np[idx], quality=90)
        await asyncio.to_thread(img_path.write_bytes, jpg_bytes)
        img_url = f"/outputs/arena/{run_id}/{img_name}"
        img_b64 = tensor_to_jpeg_b64(imgs_np[idx], quality=jpg_quality)

        tasks = compile_tasks(rec)
        if allowed_cats:
            tasks = [t for t in tasks if t.category in allowed_cats]
        if tasks:
            strip_batches.append((rec, tasks, img_url, img_b64))
            total_tasks += len(tasks)

    run_state["total_tasks"] = total_tasks
    await create_eval_run(run_id, req.models, total_tasks)

    scans_report: List[Dict[str, Any]] = []
    step_counter = 0
    global_img_idx = 0
    call_counter = 0

    async with httpx.AsyncClient() as client:
        for chunk_start in range(0, len(strip_batches), chunk_n):
            chunk_items = strip_batches[chunk_start : chunk_start + chunk_n]
            eval_input = [(r, t_list, b64) for (r, t_list, _, b64) in chunk_items]

            # Attach up to 5 images per single API call (e.g., 5 x 3 = 15 images in 3 Gemini calls!)
            preds_by_task = await evaluate_multi_image_bundle_across_models(
                client=client,
                model_ids=req.models,
                strip_items=eval_input,
                api_keys=req.api_keys,
                rate_limit_free_tier=is_cost_saving,
            )
            call_counter += 1
            run_state["api_calls_per_model"] = call_counter

            for rec, strip_tasks, img_url, img_b64 in chunk_items:
                global_img_idx += 1
                first_preds = preds_by_task[strip_tasks[0].task_id]
                bundle_tool_calls = [
                    {
                        "model_id": p.model_id,
                        "model_name": p.model_name,
                        "mode": p.mode,
                        "tool_call_name": p.tool_call_name,
                        "tool_call_args": p.tool_call_args or {},
                        "latency_ms": p.latency_ms,
                        "tokens_used": p.tokens_used,
                    }
                    for p in first_preds
                ]

                strip_task_reports: List[Dict[str, Any]] = []
                for task in strip_tasks:
                    step_counter += 1
                    preds = preds_by_task[task.task_id]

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

                    strip_task_reports.append({
                        "task_id": task.task_id,
                        "category": task.category,
                        "question": task.question,
                        "ground_truth": task.ground_truth_display,
                        "predictions": [p.model_dump() for p in preds],
                    })

                    event_payload = {
                        "step": step_counter,
                        "image_index": global_img_idx,
                        "images_tested": len(strip_batches),
                        "images_per_call": chunk_n,
                        "api_calls_per_model": call_counter,
                        "total_tasks": total_tasks,
                        "recipe": rec.model_dump(),
                        "task": task.model_dump(),
                        "image_url": img_url,
                        "image_b64": img_b64,
                        "predictions": [p.model_dump() for p in preds],
                        "tool_calls": bundle_tool_calls,
                    }
                    run_state["current_event"] = event_payload
                    run_state["history"].append({
                        "step": step_counter,
                        "task_id": task.task_id,
                        "category_label": task.category_label,
                        "degradation_bucket": task.degradation_bucket,
                        "ground_truth": task.ground_truth_display,
                        "image_url": img_url,
                        "predictions": [p.model_dump() for p in preds],
                    })
                    run_state["completed_tasks"] = step_counter

                scan_entry = {
                    "image_index": global_img_idx,
                    "batch_call_index": call_counter,
                    "recipe_id": rec.recipe_id,
                    "brand_name": rec.metadata.brand_name,
                    "dosage_str": rec.metadata.dosage_str,
                    "exp_date": rec.metadata.exp_date,
                    "intact_count": rec.intact_count,
                    "popped_count": rec.popped_count,
                    "crushed_count": rec.crushed_count,
                    "degradation_bucket": rec.degradation_bucket,
                    "image_url": img_url,
                    "physics": rec.physics.model_dump(),
                    "extracted_tool_calls": bundle_tool_calls,
                    "tasks": strip_task_reports,
                }
                scans_report.append(scan_entry)

                # Compact live summary entry for instant UI Red/Green Per-Image Audit Matrix
                img_all_ok = all(
                    bool(p.get("passed"))
                    for t_rep in strip_task_reports
                    for p in t_rep.get("predictions", [])
                )
                img_passed_cnt = sum(
                    1
                    for t_rep in strip_task_reports
                    for p in t_rep.get("predictions", [])
                    if p.get("passed")
                )
                img_total_cnt = sum(len(t_rep.get("predictions", [])) for t_rep in strip_task_reports)
                if img_all_ok and img_total_cnt > 0:
                    run_state["images_passed"] = run_state.get("images_passed", 0) + 1
                run_state["scans_summary"].append({
                    "image_index": global_img_idx,
                    "brand_name": rec.metadata.brand_name,
                    "dosage_str": rec.metadata.dosage_str,
                    "image_url": img_url,
                    "degradation_bucket": rec.degradation_bucket,
                    "all_passed": img_all_ok,
                    "passed_checks": img_passed_cnt,
                    "total_checks": img_total_cnt,
                    "rows": [
                        {
                            "category": tr["category"],
                            "ground_truth": tr["ground_truth"],
                            "predictions": [
                                {
                                    "model_id": pr["model_id"],
                                    "model_name": pr["model_name"],
                                    "recognized": pr["normalized_prediction"],
                                    "raw_response": pr["raw_response"],
                                    "passed": pr["passed"],
                                    "iou": pr.get("iou"),
                                    "failure_category": pr.get("failure_category"),
                                    "reason": pr.get("reason"),
                                }
                                for pr in tr["predictions"]
                            ],
                        }
                        for tr in strip_task_reports
                    ],
                })

    report_obj = {
        "run_id": run_id,
        "generated_at_unix": time.time(),
        "benchmark_mode": req.benchmark_mode,
        "models": req.models,
        "images_scanned": len(strip_batches),
        "images_passed": run_state.get("images_passed", 0),
        "images_per_call": chunk_n,
        "api_calls_per_model": call_counter,
        "total_tasks_evaluated": step_counter,
        "scoreboard": list(run_state["scoreboard"].values()),
        "scans": scans_report,
    }
    report_path = arena_dir / "report.json"
    await asyncio.to_thread(report_path.write_text, json.dumps(report_obj, indent=2), "utf-8")
    pdf_path = arena_dir / "report.pdf"
    await asyncio.to_thread(generate_arena_pdf_report, report_obj, arena_dir, pdf_path)

    run_state["report_url"] = f"/api/arena/{run_id}/report"
    run_state["report_pdf_url"] = f"/api/arena/{run_id}/report.pdf"
    run_state["report_file"] = str(report_path)
    run_state["report_pdf_file"] = str(pdf_path)

    await complete_eval_run(run_id, "completed")
    run_state["status"] = "completed"


@app.get("/api/arena/{run_id}/report")
async def download_arena_report_json(run_id: str) -> Response:
    """Download the complete saved multi-image JSON extraction & verification report."""
    report_path = OUTPUT_DIR / "arena" / Path(run_id).name / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Arena JSON report not found")
    return Response(
        content=report_path.read_bytes(),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="phagusynth_{Path(run_id).name}_report.json"'},
    )


@app.get("/api/arena/{run_id}/report.pdf")
async def download_arena_report_pdf(run_id: str) -> Response:
    """Download the visual A4 PDF benchmark report containing per-image thumbnails and green/red diff tables."""
    safe_id = Path(run_id).name
    arena_dir = OUTPUT_DIR / "arena" / safe_id
    pdf_path = arena_dir / "report.pdf"
    if not pdf_path.exists():
        json_path = arena_dir / "report.json"
        if not json_path.exists():
            raise HTTPException(status_code=404, detail="Arena PDF report not found")
        report_obj = json.loads(json_path.read_text(encoding="utf-8"))
        await asyncio.to_thread(generate_arena_pdf_report, report_obj, arena_dir, pdf_path)
    return Response(
        content=pdf_path.read_bytes(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="phagusynth_{safe_id}_report.pdf"'},
    )


@app.post("/api/arena/gemini-models")
async def discover_gemini_models(
    payload: Optional[Dict[str, Any]] = Body(default=None),
) -> Dict[str, Any]:
    """Return available Vision+Text (non-Live API) Gemini models for the active key without disclosing the key."""
    body = payload or {}
    raw_key = body.get("api_key")
    use_env = bool(body.get("use_server_env", True))
    return await list_gemini_vision_models(
        raw_key=str(raw_key) if raw_key is not None else None,
        use_server_env=use_env,
    )


@app.post("/api/arena/verify-key")
async def verify_arena_key(payload: Dict[str, str]) -> Dict[str, Any]:
    """Validate a pasted VLM provider key before starting a live benchmark run."""
    provider = (payload.get("provider") or "").strip().lower()
    api_key = payload.get("api_key") or ""
    return await verify_provider_key(provider, api_key)


@app.post("/api/arena/start")
async def start_arena(req: ArenaStartRequest) -> Dict[str, Any]:
    if req.benchmark_mode == "cost_saving":
        # Strict free-tier guard: single Vision+Text Gemini model, max 5x3=15 images, API keys disabled
        selected_gemini = next(
            (
                resolve_model_id(m)
                for m in (req.models or [])
                if (spec := resolve_vlm_spec(m)) is not None and spec.provider == "gemini"
            ),
            "gemini-3.5-flash-lite",
        )
        req.models = [selected_gemini]
        req.images_per_call = max(1, min(req.images_per_call, 5))
        req.num_strips = max(1, min(req.num_strips, req.images_per_call * 3))
        req.api_keys = None
    else:
        resolved: List[str] = []
        for m in req.models:
            if resolve_vlm_spec(m) is not None:
                rm = resolve_model_id(m)
                if rm not in resolved:
                    resolved.append(rm)
        if len(resolved) < 1:
            raise HTTPException(status_code=400, detail="Select at least 1 valid Vision+Text model")
        req.models = resolved[:4]

    run_id = f"arena_{uuid.uuid4().hex[:8]}"
    ARENA_RUNS[run_id] = {
        "run_id": run_id,
        "status": "running",
        "benchmark_mode": req.benchmark_mode,
        "started_at_unix": time.time(),
        "models": req.models,
        "images_tested": req.num_strips,
        "images_passed": 0,
        "images_per_call": req.images_per_call,
        "api_calls_per_model": 0,
        "completed_tasks": 0,
        "total_tasks": req.num_strips * (len(req.task_categories) if req.task_categories else 4),
        "scoreboard": {},
        "current_event": None,
        "history": [],
        "scans_summary": [],
        "report_url": None,
        "report_pdf_url": None,
    }
    asyncio.create_task(_run_arena_job(run_id, req))
    return {
        "run_id": run_id,
        "status": "running",
        "models": req.models,
        "benchmark_mode": req.benchmark_mode,
        "num_strips": req.num_strips,
        "images_per_call": req.images_per_call,
    }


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
                    "benchmark_mode": run_state.get("benchmark_mode", "express"),
                    "started_at_unix": run_state.get("started_at_unix"),
                    "images_tested": run_state.get("images_tested", 0),
                    "images_passed": run_state.get("images_passed", 0),
                    "images_per_call": run_state.get("images_per_call", 5),
                    "api_calls_per_model": run_state.get("api_calls_per_model", 0),
                    "completed_tasks": run_state["completed_tasks"],
                    "total_tasks": run_state["total_tasks"],
                    "scoreboard": list(run_state["scoreboard"].values()),
                    "current_event": run_state["current_event"],
                    "recent_history": run_state["history"][-12:],
                    "scans_summary": run_state.get("scans_summary", []),
                    "report_url": run_state.get("report_url"),
                    "report_pdf_url": run_state.get("report_pdf_url"),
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
