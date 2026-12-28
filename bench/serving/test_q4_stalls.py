# SPDX-License-Identifier: Apache-2.0
import copy
import json
from pathlib import Path
import tempfile
import unittest

from q4_stalls import clock_windows, read_clients, report


def stamp(ms):
    return 1_800_000_000_000_000 + ms * 1000


def client(usage, start, first, gap, finish):
    return dict(usage=usage, origin_us=stamp(start), first_us=stamp(first), second_us=stamp(first + gap),
                ttft_ms=first - start, finish_ms=finish - start, gaps=[gap, 20, 10])


class MixedProbeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.mix = root / "T1_mix.txt"
        self.server = root / "T1_server.log"
        self.requests = root / "T1_mix_requests.jsonl"
        self.trial = dict(trial=0, skew=0, elapsed_s=1.3, roles=[
            client(520, 50, 160, 15, 1200), client(480, 60, 220, 10, 1300),
            client(64, 320, 950, 10, 1150), client(96, 400, 600, 328, 1100),
        ])
        self.events = []
        for label, priority, prompt, budget, first, total in [
            ("warm", "interactive", 122, 64, 15, 35),
            ("main", "interactive", 102, 520, 80, 1145),
            ("background", "background", 141, 480, 125, 1235),
            ("long", "background", 5187, 64, 600, 825),
            ("short", "interactive", 120, 96, 150, 695),
        ]:
            row = dict(version=1, boot="private-boot", request_id="private-id-" + label)
            data = {"class": priority, "prompt_tokens": prompt}
            self.events.append(dict(row, event="request_queued", elapsed_us=7,
                                    data=dict(data, max_tokens=budget)))
            self.events.append(dict(row, event="request_end", elapsed_us=7 + total * 1000,
                                    data=dict(data, phase="worker", finish="length", reused_tokens=0,
                                              worker_enqueued_tokens=budget, first_ms=first,
                                              first_ms_scope="worker_start_to_first_send",
                                              committed_end=prompt + budget - 1, tokens=[87431657])))
        # The last admitted client finishes first. IDs differ from scheduler IDs.
        self.events = [self.events[i] for i in (0, 1, 2, 4, 6, 8, 9, 7, 3, 5)]
        self.trace = [
            "irrelevant private server text",
            f"EMIT {stamp(20)} 122",
            f"TRACE {stamp(10)} {stamp(25)} 1 I 122 122 0 1 0.000 0.000 1",
            f"EMIT {stamp(148)} 102",
            f"TRACE {stamp(100)} {stamp(150)} 3 I 102 102 0 2 0.000 0.000 1",
            f"EMIT {stamp(195)} 141",
            f"TRACE {stamp(151)} {stamp(200)} 2 B 141 141 0 1 0.000 0.000 1",
            f"TRACE {stamp(210)} {stamp(218)} 2 B 141 0 0 0 0.000 0.000 4",
            f"TRACE {stamp(340)} {stamp(530)} 4 B 5187 5187 1091 1 0.000 0.000 0",
            f"EMIT {stamp(580)} 120",
            f"TRACE {stamp(531)} {stamp(588)} 5 I 120 120 0 2 0.000 0.000 1",
            f"EMIT {stamp(930)} 5187",
            f"TRACE {stamp(590)} {stamp(940)} 4 B 5187 1091 0 1 0.000 0.000 1",
        ]

    def write_capture(self):
        # One warmup, then the probe's four legacy or twelve diagnostic trials.
        trials, events, trace = [], self.events[:2], self.trace[:3]
        for i in range(12 if "skew" in self.trial else 4):
            offset = i * 2_000_000
            trial = copy.deepcopy(self.trial)
            trial["trial"] = i
            if "skew" in trial:
                trial["skew"] = (0, -.02, .02)[i // 4]
                for role in trial["roles"]:
                    for key in ("origin_us", "first_us", "second_us"):
                        role[key] += offset
            trials.append(json.dumps(trial))
            events.extend(dict(row, request_id=row["request_id"] + str(i)) for row in self.events[2:])
            for line in self.trace[3:]:
                parts = line.split()
                parts[1] = str(int(parts[1]) + offset)
                if parts[0] == "TRACE":
                    parts[2] = str(int(parts[2]) + offset)
                    parts[3] = str(int(parts[3]) + 4 * i)
                trace.append(" ".join(parts))
        self.mix.write_text("\n".join([*trials, "MIX_OK"]))
        self.requests.write_text("".join(json.dumps(row) + "\n" for row in events))
        self.server.write_text("\n".join(trace))

    def run_probe(self, same_clock=True):
        self.write_capture()
        return report(self.mix, same_clock)

    def assert_unknown(self, result):
        late = result["late_interactive"][0]
        self.assertNotEqual(late["trace"], "matched")
        self.assertIsNone(late["emit_to_first_text_us"])
        self.assertIsNone(late["prefill_turns"])
        for window in late["windows"]:
            self.assertIsNone(window["prefill_us"])
            self.assertEqual(window["unknown_us"], window["duration_us"])

    def test_late_arrival_and_gap_clip_turns_and_keep_clocks_separate(self):
        result = self.run_probe()
        late = result["late_interactive"][0]
        self.assertEqual(result["worker"], "matched")
        self.assertEqual(len(result["late_interactive"]), 12)
        self.assertEqual([group["skew_ms"] for group in result["by_skew"]], [0, -20, 20])
        self.assertEqual(late["trace"], "matched")
        self.assertEqual(late["queued_to_worker_end_us"], 695000)
        self.assertEqual(late["worker_start_to_first_send_us"], 150000)
        self.assertEqual(late["emit_to_first_text_us"], 20000)
        initial, gap = late["windows"]
        self.assertEqual(initial["prefill_us"], {"long": 140000, "short": 57000})
        self.assertEqual(initial["unknown_us"], 3000)
        self.assertEqual(gap, dict(after_text=1, duration_us=328000, prefill_us={"long": 328000}, unknown_us=0))
        self.assertEqual([turn["rows"] for turn in late["prefill_turns"]], [4096, 120, 1091])
        for secret in ("private", "87431657", str(stamp(580))):
            self.assertNotIn(secret, json.dumps(result))

    def test_worst_later_gap_is_separate_and_one_turn_is_listed_once(self):
        short = self.trial["roles"][-1]
        short.update(second_us=stamp(625), gaps=[25, 310, 10])
        result = self.run_probe()
        late = result["late_interactive"][0]
        self.assertEqual(late["worst_after_text"], 2)
        self.assertEqual([w["after_text"] for w in late["windows"]], [0, 1, 2])
        self.assertEqual(late["windows"][-1]["prefill_us"], {"long": 310000})
        self.assertEqual(len(late["prefill_turns"]), 3)
        self.assertEqual(result["summary"]["short"]["worst_gap_p95_ms"], 310)

    def test_restored_suffix_before_or_inside_prepare(self):
        self.events[7]["data"]["reused_tokens"] = 5179
        self.trace.pop(8)
        for before in (5187, 8):
            with self.subTest(before=before):
                self.trace[-1] = f"TRACE {stamp(590)} {stamp(940)} 4 B 5187 {before} 0 1 0.000 0.000 1"
                late = self.run_probe()["late_interactive"][0]
                self.assertEqual([turn["rows"] for turn in late["prefill_turns"]], [120, 8])
        self.events[7]["data"]["reused_tokens"] = 5180
        self.assert_unknown(self.run_probe())

    def test_legacy_clients_keep_per_request_metrics_without_server_time(self):
        self.trial.pop("skew")
        for role in self.trial["roles"]:
            for key in ("origin_us", "first_us", "second_us"):
                role.pop(key)
        self.events[6]["data"].pop("first_ms_scope")
        self.assert_unknown(self.run_probe())
        self.trace = []
        result = self.run_probe()
        self.assert_unknown(result)
        self.assertIsNone(result["late_interactive"][0]["worker_start_to_first_send_us"])
        self.assertEqual(result["summary"]["short"]["silence_max_ms"], 328)
        self.assertEqual(result["summary"]["long"]["silence_max_ms"], 630)

    def test_clock_confirmation_and_consistency_are_required(self):
        self.assert_unknown(self.run_probe(same_clock=False))
        self.trial["roles"][-1]["second_us"] += 1000
        self.assert_unknown(self.run_probe())
        self.trial["roles"][-1] = client(96, 370, 570, 328, 1070)
        self.assert_unknown(self.run_probe())

    def test_duplicate_partial_overlapping_or_out_of_order_trace_is_not_counted(self):
        valid = self.trace
        for trace in [valid[:9] + valid[8:], valid[:10] + valid[9:], valid[:-1], valid[:8] + valid[9:],
                      valid[:-1] + [valid[-1].replace(str(stamp(590)), str(stamp(587)))],
                      valid[:3] + valid[5:7] + valid[3:5] + valid[7:]]:
            self.trace = trace
            self.assert_unknown(self.run_probe())
        self.trace = valid
        self.write_capture()
        capture = self.server.read_text()
        for dangling in ("TRACE", "EMIT", "EMIT 1 120"):
            self.server.write_text(capture + "\n" + dangling)
            self.assertEqual(report(self.mix, True)["late_interactive"][0]["trace"], "invalid")

    def test_ambiguous_prompt_and_corrupt_worker_ids_do_not_match(self):
        valid = copy.deepcopy(self.events)
        for index in (2, 8):
            self.events[index]["data"]["prompt_tokens"] = 120
        self.trace = [line.replace(" 102", " 120") for line in self.trace]
        self.assert_unknown(self.run_probe())
        for rows in [valid[:-1], valid + [valid[-1]], valid[:-1] + [dict(valid[-1], boot="other")]]:
            self.events = rows
            self.assertEqual(self.run_probe()["worker"], "invalid")

    def test_invalid_clients_are_rejected_and_overlapping_trials_cannot_align(self):
        self.write_capture()
        lines = self.mix.read_text().splitlines()
        trials = read_clients(self.mix)
        for rows in ([lines[0], lines[0], *lines[2:]], [lines[1], lines[0], *lines[2:]],
                     lines[:-1], lines[:4] + ["MIX_OK"], lines[:-2] + ["MIX_OK"], ["MIX_OK"]):
            self.mix.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                report(self.mix)
        with self.assertRaises(ValueError):
            clock_windows([trials[0], trials[0]])
        for bad in (-1, float("nan"), float("inf")):
            self.trial["roles"][3]["gaps"][1] = bad
            with self.assertRaises(ValueError):
                self.run_probe()
