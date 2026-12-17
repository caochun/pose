"""Local tracking and snapshot retention without camera or network access."""
import contextlib
import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person_events import PersonEventManager

class LocalEventTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for target in ['subprocess.Popen', 'socket.socket.connect', 'threading.Thread.start']:
            blocker = patch(target, side_effect=AssertionError('unexpected external operation'))
            blocker.start()
            self.addCleanup(blocker.stop)
        env = patch.dict(os.environ, {'POSE_REID_MODE': 'off'})
        env.start()
        self.addCleanup(env.stop)
        self.manager = PersonEventManager(self.root/'profiles.sqlite3', self.root/'images')
        self.addCleanup(self.manager.close)
        self.frame = np.full((100, 100, 3), 100, dtype=np.uint8)

    def test_tracking_records_appearance_and_unobserved_locally(self):
        detection = (10, 10, 60, 90, 0.9, np.zeros((17, 2)), np.ones(17))
        with patch.object(self.manager, '_publish_skeletons'), patch('person_events.time.time', return_value=1000):
            events = self.manager.process(self.frame, [detection], 'standing')
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], 'new_profile')
        with contextlib.redirect_stdout(io.StringIO()):
            self.manager.emit(events, self.frame)
        self.assertEqual(len(list((self.root/'images').glob('*.jpg'))), 1)
        with patch.object(self.manager, '_publish_skeletons'), patch('person_events.time.time', return_value=1040):
            for _ in range(self.manager.MIN_MISSED_RESULTS):
                events = self.manager.process(self.frame, [], 'unknown')
        self.assertEqual(events[0][0], 'person_unobserved')
        rows = self.manager.store.db.execute('SELECT event FROM events ORDER BY id').fetchall()
        self.assertEqual([r[0] for r in rows], ['new_profile', 'person_unobserved'])

    def test_snapshots_are_bounded_and_unrelated_files_preserved(self):
        sentinel = self.root/'images'/'keep.jpg'
        sentinel.write_bytes(b'keep')
        event = [('person_appeared', 1, 1, 'standing', 0.9, None)]
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(12):
                self.manager.emit(event, self.frame)
        self.assertEqual(len(list((self.root/'images').glob('*_multi_person.jpg'))), 8)
        self.assertEqual(sentinel.read_bytes(), b'keep')

    def test_empty_event_does_not_create_snapshot(self):
        self.manager.emit([], self.frame)
        self.assertEqual(list((self.root/'images').iterdir()), [])

if __name__ == '__main__':
    unittest.main()
