"""Read-only scalar event prefixes preserve recorded data and seek boundaries."""

# Fixtures exercise persisted recording and HTTP boundaries directly.
# pylint: disable=missing-class-docstring,missing-function-docstring
import json
from pathlib import Path
import tempfile
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen
import unittest
from unittest.mock import patch

from tests import test_movement_prefix as fixture
from wtf.server import State, make_handler
from wtf.storage.recording import RecordingStore


def save(root):
    frames = fixture.moving_frames()
    for index in (1, 3, 5):
        frames[index]["events"].extend(
            [
                {"kind": "contest_won", "actor": 1, "target": 2},
                {"kind": "contest_lost", "actor": 2, "target": 1},
            ]
        )
    fixture.MovementPrefixTests().save(root, frames)
    return frames


class EventCountTests(unittest.TestCase):
    def test_prefixes_count_winners_once_and_do_not_read_future_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root)
            store = RecordingStore(root)
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            with patch(
                "wtf.storage.recording.load_chunk", wraps=fixture.load_chunk
            ) as read:
                self.assertEqual(
                    store.event_counts("example", 1, 1),
                    {"frame_index": 1, "competitions": 1, "gaps": 0, "tick": 1},
                )
                self.assertEqual(read.call_count, 1)
            self.assertEqual(store.event_counts("example", 1, 5)["competitions"], 3)
            self.assertEqual(store.event_counts("example", 1, 5)["gaps"], 1)
            self.assertEqual(store.event_counts("example", 1, 0)["competitions"], 0)
            self.assertEqual(
                before, {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            )
            for run, index in ((True, 0), (1, True), (1, -1), (1, 1.5)):
                with self.assertRaises(ValueError):
                    store.event_counts("example", run, index)
            for run, index in ((2, 0), (1, 6)):
                with self.assertRaises(FileNotFoundError):
                    store.event_counts("example", run, index)
            with self.assertRaises(ValueError):
                store.event_counts("../example", 1, 0)

    def test_read_only_http_prefix_and_invalid_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(State(root)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = (
                    f"http://127.0.0.1:{server.server_port}"
                    "/api/recordings/example/runs/1/event-counts/5"
                )
                with urlopen(url) as response:
                    self.assertEqual(json.load(response)["competitions"], 3)
                for suffix, code in (("?wrong=1", 400), ("?species=prey", 400)):
                    with self.assertRaises(HTTPError) as error:
                        with urlopen(url + suffix):
                            self.fail("Invalid prefix request accepted")
                    self.assertEqual(error.exception.code, code)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
