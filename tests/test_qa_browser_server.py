"""Contract tests for the local EXPRESS-Bench QA browser."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from tools.qa_browser_server import create_server


class QABrowserServerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.dataset = root / "express-bench.json"
        self.episodes = root / "episode"
        (self.episodes / "ep-a").mkdir(parents=True)
        (self.episodes / "ep-a" / "000_rgb.png").write_bytes(b"rgb-image")
        (self.episodes / "ep-a" / "000_depth.png").write_bytes(b"depth-image")
        (self.episodes / "ep-a" / "video.mp4").write_bytes(b"video")
        self.dataset.write_text(json.dumps([
            {"episode_id": 1, "episode_path": "ep-a", "type": "state",
             "question": "Is it open?", "answer": "No", "actions": {"step_0": {"action": "stop"}}},
            {"episode_id": 2, "episode_path": "ep-a", "type": "object",
             "question": "What is it?", "answer": "A sink", "actions": {}},
        ]), encoding="utf-8")
        self.notes = root / "qa_browser_notes.json"
        self.server = create_server("127.0.0.1", 0, self.dataset, self.episodes, self.notes)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.opener = build_opener(ProxyHandler({}))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def get_json(self, path):
        with self.opener.open(self.base + path) as response:
            return json.load(response)

    def put_json(self, path, value):
        request = Request(self.base + path, data=json.dumps(value).encode(),
                          headers={"Content-Type": "application/json"}, method="PUT")
        with self.opener.open(request) as response:
            return json.load(response)

    def test_records_preserve_all_original_fields_and_episode_media(self):
        rows = self.get_json("/api/records")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["actions"]["step_0"]["action"], "stop")
        self.assertEqual(rows[1]["question"], "What is it?")
        media = self.get_json("/api/episodes/ep-a")
        self.assertEqual(media["rgb"], ["000_rgb.png"])
        self.assertEqual(media["depth"], ["000_depth.png"])
        self.assertEqual(media["video"], "video.mp4")
        with self.opener.open(self.base + "/media/ep-a/000_rgb.png") as response:
            self.assertEqual(response.read(), b"rgb-image")

    def test_notes_are_persistent_and_exportable(self):
        saved = self.put_json("/api/notes/1", {"note": "需要复核厨房", "tags": ["待复核", "厨房"]})
        self.assertEqual(saved, {"note": "需要复核厨房", "tags": ["待复核", "厨房"]})
        self.assertEqual(self.get_json("/api/notes")["1"], saved)
        self.assertEqual(json.loads(self.notes.read_text())["1"], saved)
        cleared = self.put_json("/api/notes/1", {"note": "", "tags": []})
        self.assertEqual(cleared, {"note": "", "tags": []})
        self.assertNotIn("1", self.get_json("/api/notes"))

    def test_unknown_ids_and_unlisted_files_are_rejected(self):
        with self.assertRaises(HTTPError) as error:
            self.put_json("/api/notes/999", {"note": "bad", "tags": []})
        self.assertEqual(error.exception.code, 404)
        with self.assertRaises(HTTPError) as error:
            self.put_json("/api/notes/1", {"note": "ok", "tags": ["bad/tag"]})
        self.assertEqual(error.exception.code, 400)
        for path in ("/media/ep-a/../secret.txt", "/media/other/000_rgb.png",
                     "/media/ep-a/record.pkl"):
            with self.subTest(path=path), self.assertRaises(HTTPError):
                self.opener.open(self.base + path)


if __name__ == "__main__":
    unittest.main()
