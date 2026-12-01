#!/usr/bin/env python3
"""Local, writable browser for the original EXPRESS-Bench QA records."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).with_name("qa_browser")
MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".mp4"}


class AnnotationStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        if not isinstance(self.data, dict):
            raise ValueError(f"Annotation file must contain a JSON object: {self.path}")

    def all(self) -> dict:
        with self.lock:
            return dict(self.data)

    def put(self, key: str, value: dict) -> dict:
        note = value.get("note")
        tags = value.get("tags")
        if not isinstance(note, str) or len(note) > 20000:
            raise ValueError("note must be a string of at most 20,000 characters")
        if not isinstance(tags, list) or len(tags) > 30 or any(
            not isinstance(tag, str) or not tag.strip() or len(tag) > 64 or
            any(char in tag for char in "/\\\r\n\x00") for tag in tags
        ):
            raise ValueError("tags must be up to 30 short, nonempty strings")
        cleaned = {"note": note, "tags": list(dict.fromkeys(tag.strip() for tag in tags))}
        with self.lock:
            updated = dict(self.data)
            if cleaned["note"].strip() or cleaned["tags"]:
                updated[key] = cleaned
            else:
                updated.pop(key, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent,
                                             prefix=".qa_browser_notes_", delete=False) as stream:
                temp_path = Path(stream.name)
                json.dump(updated, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            try:
                os.replace(temp_path, self.path)
            finally:
                temp_path.unlink(missing_ok=True)
            self.data = updated
        return cleaned


def create_server(host: str, port: int, dataset_path: Path, episode_root: Path,
                  notes_path: Path) -> ThreadingHTTPServer:
    dataset_path = Path(dataset_path)
    episode_root = Path(episode_root).resolve()
    raw_records = dataset_path.read_bytes()
    records = json.loads(raw_records)
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("Dataset must be a JSON list of records")
    ids = {str(record["episode_id"]) for record in records}
    episodes = {record["episode_path"] for record in records}
    if len(ids) != len(records):
        raise ValueError("Dataset episode_id values must be unique")
    notes = AnnotationStore(notes_path)

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status: int, data: bytes, content_type: str,
                       *, download: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="qa_browser_notes.json"')
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status: int, value: object, *, download: bool = False) -> None:
            self.send_bytes(status, json.dumps(value, ensure_ascii=False).encode("utf-8"),
                            "application/json; charset=utf-8", download=download)

        def do_GET(self) -> None:
            route = urlsplit(self.path).path
            if route == "/api/records":
                self.send_bytes(200, raw_records, "application/json; charset=utf-8")
                return
            if route in ("/api/notes", "/api/notes/export"):
                self.send_json(200, notes.all(), download=route.endswith("/export"))
                return
            if route.startswith("/api/episodes/"):
                episode = unquote(route[len("/api/episodes/"):])
                if episode not in episodes or not self.safe_name(episode):
                    self.send_error(404)
                    return
                directory = episode_root / episode
                if not directory.is_dir():
                    self.send_error(404)
                    return
                names = sorted(path.name for path in directory.iterdir()
                               if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES)
                self.send_json(200, {
                    "rgb": [name for name in names if "_rgb." in name],
                    "depth": [name for name in names if "_depth." in name],
                    "video": next((name for name in names if name.lower().endswith(".mp4")), None),
                    "other": [name for name in names if "_rgb." not in name and
                              "_depth." not in name and not name.lower().endswith(".mp4")],
                })
                return
            if route.startswith("/media/"):
                parts = [unquote(part) for part in route[len("/media/"):].split("/")]
                if len(parts) != 2 or parts[0] not in episodes or not all(map(self.safe_name, parts)):
                    self.send_error(404)
                    return
                file = (episode_root / parts[0] / parts[1]).resolve()
                if (not file.is_relative_to(episode_root) or not file.is_file() or
                        file.suffix.lower() not in MEDIA_SUFFIXES):
                    self.send_error(404)
                    return
                self.send_bytes(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or
                                "application/octet-stream")
                return
            static_name = "index.html" if route == "/" else route.lstrip("/")
            if static_name not in {"index.html", "app.mjs", "logic.mjs", "style.css"}:
                self.send_error(404)
                return
            file = WEB_ROOT / static_name
            if not file.is_file():
                self.send_error(404)
                return
            self.send_bytes(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or
                            "application/octet-stream")

        def do_PUT(self) -> None:
            route = urlsplit(self.path).path
            if not route.startswith("/api/notes/"):
                self.send_error(404)
                return
            key = unquote(route[len("/api/notes/"):])
            if key not in ids:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 65536:
                    raise ValueError("request body must be 1–65,536 bytes")
                value = json.loads(self.rfile.read(length))
                if not isinstance(value, dict):
                    raise ValueError("body must be a JSON object")
                result = notes.put(key, value)
            except (ValueError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": str(error)})
                return
            self.send_json(200, result)

        @staticmethod
        def safe_name(name: str) -> bool:
            return bool(name) and name not in {".", ".."} and not any(
                char in name for char in "/\\\x00"
            )

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/express-bench.json")
    parser.add_argument("--episodes", type=Path, default=ROOT / "data/episode")
    parser.add_argument("--notes", type=Path, default=ROOT / "data/qa_browser_notes.json")
    args = parser.parse_args()
    server = create_server(args.host, args.port, args.dataset, args.episodes, args.notes)
    print(f"EXPRESS-Bench QA browser: http://{args.host}:{server.server_port}")
    print(f"Notes: {args.notes}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
