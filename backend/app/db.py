"""MongoDB persistence layer (with optional explicit local JSON fallback if mongod is down)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from backend.app.config import settings


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobRepository:
    """Stores jobs, transcripts, timeline segments, and generated clips in MongoDB."""

    def __init__(self, mongo_uri: str | None = None, db_name: str | None = None, force_memory: bool = False) -> None:
        self.using_mongodb = False
        self._mem_jobs: dict[str, dict[str, Any]] = {}
        self._mem_results: dict[str, dict[str, Any]] = {}

        if not force_memory:
            try:
                client = MongoClient(mongo_uri or settings.mongo_uri, serverSelectionTimeoutMS=1500)
                client.admin.command("ping")
                self.client = client
                self.db = client[db_name or settings.mongo_db]
                self.using_mongodb = True
            except PyMongoError:
                if not settings.allow_memory_fallback:
                    raise

    def create_job(self, job_id: str, filename: str, source_path: str, options: dict[str, Any]) -> dict[str, Any]:
        doc = {
            "job_id": job_id,
            "filename": filename,
            "source_path": source_path,
            "options": options,
            "status": "queued",
            "progress_pct": 0,
            "stage_message": "Queued for processing",
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "media": None,
            "detected_language": None,
            "num_speakers": None,
            "speaker_counts": {},
            "processing_seconds": None,
            "error": None,
        }
        if self.using_mongodb:
            self.db.jobs.insert_one(dict(doc))
        else:
            self._mem_jobs[job_id] = dict(doc)
            self._mem_results[job_id] = {"transcript": [], "segments": [], "clips": []}
        return doc

    def update_progress(self, job_id: str, status: str, progress_pct: int, stage_message: str) -> None:
        patch = {
            "status": status,
            "progress_pct": int(progress_pct),
            "stage_message": stage_message,
            "updated_at": utc_now_iso(),
        }
        if self.using_mongodb:
            self.db.jobs.update_one({"job_id": job_id}, {"$set": patch})
        elif job_id in self._mem_jobs:
            self._mem_jobs[job_id].update(patch)

    def save_completed_result(self, job_id: str, result: dict[str, Any]) -> None:
        patch = {
            "status": "completed",
            "progress_pct": 100,
            "stage_message": "Completed",
            "updated_at": utc_now_iso(),
            "media": result["media"],
            "detected_language": result["detected_language"],
            "language_probability": result["language_probability"],
            "num_speakers": result["num_speakers"],
            "speaker_counts": result["speaker_counts"],
            "llm_status": result.get("llm_status"),
            "processing_seconds": result["processing_seconds"],
        }
        if self.using_mongodb:
            self.db.jobs.update_one({"job_id": job_id}, {"$set": patch})
            self.db.transcripts.replace_one(
                {"job_id": job_id},
                {"job_id": job_id, "items": result["transcript"]},
                upsert=True,
            )
            self.db.segments.replace_one(
                {"job_id": job_id},
                {"job_id": job_id, "items": result["segments"]},
                upsert=True,
            )
            self.db.clips.replace_one(
                {"job_id": job_id},
                {"job_id": job_id, "items": result["clips"]},
                upsert=True,
            )
        else:
            self._mem_jobs[job_id].update(patch)
            self._mem_results[job_id] = {
                "transcript": result["transcript"],
                "segments": result["segments"],
                "clips": result["clips"],
            }

    def mark_failed(self, job_id: str, error: str) -> None:
        patch = {
            "status": "failed",
            "stage_message": "Failed",
            "error": error,
            "updated_at": utc_now_iso(),
        }
        if self.using_mongodb:
            self.db.jobs.update_one({"job_id": job_id}, {"$set": patch})
        elif job_id in self._mem_jobs:
            self._mem_jobs[job_id].update(patch)

    def list_jobs(self) -> list[dict[str, Any]]:
        if self.using_mongodb:
            return list(self.db.jobs.find({}, {"_id": 0}).sort("created_at", -1).limit(50))
        return sorted(self._mem_jobs.values(), key=lambda x: x["created_at"], reverse=True)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        if self.using_mongodb:
            return self.db.jobs.find_one({"job_id": job_id}, {"_id": 0})
        return self._mem_jobs.get(job_id)

    def get_transcript(self, job_id: str) -> list[dict[str, Any]]:
        if self.using_mongodb:
            doc = self.db.transcripts.find_one({"job_id": job_id}, {"_id": 0})
            return doc.get("items", []) if doc else []
        return self._mem_results.get(job_id, {}).get("transcript", [])

    def get_segments(self, job_id: str) -> list[dict[str, Any]]:
        if self.using_mongodb:
            doc = self.db.segments.find_one({"job_id": job_id}, {"_id": 0})
            return doc.get("items", []) if doc else []
        return self._mem_results.get(job_id, {}).get("segments", [])

    def get_clips(self, job_id: str) -> list[dict[str, Any]]:
        if self.using_mongodb:
            doc = self.db.clips.find_one({"job_id": job_id}, {"_id": 0})
            return doc.get("items", []) if doc else []
        return self._mem_results.get(job_id, {}).get("clips", [])

    def update_clip(self, job_id: str, rank: int, updated_clip: dict[str, Any]) -> dict[str, Any] | None:
        clips = self.get_clips(job_id)
        found = None
        new_clips = []
        for c in clips:
            if int(c["rank"]) == int(rank):
                merged = dict(c)
                merged.update(updated_clip)
                found = merged
                new_clips.append(merged)
            else:
                new_clips.append(c)
        if found is None:
            return None
        if self.using_mongodb:
            self.db.clips.replace_one({"job_id": job_id}, {"job_id": job_id, "items": new_clips}, upsert=True)
        else:
            self._mem_results[job_id]["clips"] = new_clips
        return found

    def clear_job_outputs(self, job_id: str) -> None:
        if self.using_mongodb:
            self.db.transcripts.delete_many({"job_id": job_id})
            self.db.segments.delete_many({"job_id": job_id})
            self.db.clips.delete_many({"job_id": job_id})
        elif job_id in self._mem_results:
            self._mem_results[job_id] = {"transcript": [], "segments": [], "clips": []}

    def close(self) -> None:
        if hasattr(self, "client") and self.client is not None:
            self.client.close()
