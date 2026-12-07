"""
One folder per run.

Every run gets its own output folder and its own scratch folder, named
<video>-<timestamp>-<random>. Running the same file twice, or two files with
the same name from different folders, can then never overwrite earlier
results, and cleaning up scratch files only ever touches this run's folder.
"""

from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass

from .config import OUTPUT_DIR, TEMP_DIR


@dataclass(frozen=True)
class Job:
    id: str
    video_name: str
    output_dir: str
    temp_dir: str


def _safe_name(name: str) -> str:
    """Keep folder names portable across Windows, macOS and Linux."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return cleaned[:60] or "video"


def new_job(video_path: str, output_root: str = OUTPUT_DIR, temp_root: str = TEMP_DIR) -> Job:
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    job_id = f"{_safe_name(video_name)}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    job = Job(
        id=job_id,
        video_name=video_name,
        output_dir=os.path.join(output_root, job_id),
        temp_dir=os.path.join(temp_root, job_id),
    )
    os.makedirs(job.output_dir, exist_ok=True)
    os.makedirs(job.temp_dir, exist_ok=True)
    return job


def cleanup_temp(job: Job) -> None:
    """Delete this run's scratch folder (extracted audio). Never touches others."""
    shutil.rmtree(job.temp_dir, ignore_errors=True)
