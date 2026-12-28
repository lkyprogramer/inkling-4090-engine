# SPDX-License-Identifier: Apache-2.0
from io import BytesIO
import struct
import unittest

from q4_kept_replay import FIRST_SPARSE, KEEP, read_rows, replay


def row(ids):
    return struct.pack(f"<{len(ids) + 1}I", len(ids), *ids)


def prefix(tokens=FIRST_SPARSE):
    return b"".join(row(range(min(KEEP, (p + 1) // 4))) for p in range(tokens))


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = prefix()

    def test_exact_union_and_final_partial(self):
        # Shift by one on the first sparse row, then switch back. IDs need not be sorted.
        a, b = row(range(1, 513)), row(range(511, -1, -1))
        report = replay(BytesIO(self.full + a + b + b), FIRST_SPARSE + 3)
        self.assertEqual(report["sparse_rows"], 3)
        self.assertEqual(report["requested"], 1536)
        self.assertEqual(report["groups"][2], dict(groups=1, requested=1024, unique=513, dropped_rows=1))
        self.assertEqual(report["groups"][4]["requested"], 0)
        self.assertEqual(report["forecasts"][1], dict(refreshes=3, hits=1534, missed_new=1, missed_old=1, unused=2))
        self.assertEqual(report["forecasts"][8], dict(refreshes=1, hits=1535, missed_new=1, missed_old=0, unused=1))

    def test_refresh_uses_last_completed_row(self):
        # Block 512 is invisible at the initial snapshot, but present at the next refresh.
        report = replay(BytesIO(self.full + row(range(1, 513)) * 9), FIRST_SPARSE + 9)
        self.assertEqual(report["forecasts"][8]["missed_new"], 8)
        self.assertEqual(report["forecasts"][32]["missed_new"], 9)
        self.assertEqual(report["forecasts"][1]["missed_new"], 1)
        self.assertEqual(report["groups"][4]["unique"], 1024)

    def test_hot_window_only_affects_forecast(self):
        report = replay(BytesIO(prefix(8)), 8, start=3, hot_blocks=1)
        self.assertEqual(report["cold_requested"], 1)
        self.assertEqual(report["requested"], 6)
        self.assertEqual(report["groups"][2]["unique"], 2)
        self.assertEqual(report["forecasts"][1]["hits"], 1)
        self.assertEqual(report["forecasts"][8]["missed_new"], 1)
        self.assertEqual(report["forecasts"][1]["unused"], 0)

    def test_malformed_inputs_including_unmeasured_prefix(self):
        good = prefix(8)
        for data in (good[:-1], good[:-12], good + b"x", good + row([]),
                     good[:-12] + row([0, 0]), good[:-12] + row([0, 2]),
                     b"\xff" * 4 + good[4:], good[:12] + row([1]) + good[20:]):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                replay(BytesIO(data), 8, start=7)

    def test_parameters_and_empty_kept(self):
        self.assertEqual(list(read_rows(BytesIO(prefix(3)), 3)), [frozenset()] * 3)
        for start, hot in ((0, 0), (8, 0), (1, -1)):
            with self.assertRaises(ValueError):
                replay(BytesIO(prefix(8)), 8, start, hot)


if __name__ == "__main__":
    unittest.main()
