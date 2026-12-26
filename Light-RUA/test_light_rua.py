import json
import tempfile
import unittest
from pathlib import Path

from light_rua import Action, Assessment, Observation, Supervisor, local_assess, run


class TestLightRUA(unittest.TestCase):
    def test_grasp_delegates_to_vla(self):
        obs = Observation("grasp")
        self.assertEqual(Supervisor().decide(obs, local_assess(obs)), Action.CONTINUE)

    def test_glare_triggers_reobserve(self):
        obs = Observation("align", glare=True)
        self.assertEqual(Supervisor().decide(obs, local_assess(obs)), Action.REOBSERVE)

    def test_misalignment_triggers_realign(self):
        self.assertEqual(
            Supervisor().decide(Observation("align"), Assessment(False, True, 0.90, "offset")),
            Action.REALIGN,
        )

    def test_aligned_insert_continues_vla(self):
        self.assertEqual(
            Supervisor().decide(Observation("insert"), Assessment(True, True, 0.92, "ok")),
            Action.CONTINUE,
        )

    def test_exceeding_recheck_budget_pauses(self):
        sup = Supervisor(max_rechecks=1)
        obs = Observation("insert", visible=False)
        assess = local_assess(obs)
        self.assertEqual(sup.decide(obs, assess), Action.REOBSERVE)
        self.assertEqual(sup.decide(obs, assess), Action.PAUSE)

    def test_nonfinite_confidence_pauses(self):
        self.assertEqual(
            Supervisor().decide(Observation("align"), Assessment(True, True, float("nan"), "")),
            Action.PAUSE,
        )

    def test_run_writes_decision_trace(self):
        events = [
            Observation("grasp"),
            Observation("align", glare=True, aligned=False, visible=True),
            Observation("align", glare=False, aligned=False, visible=True),
            Observation("align", glare=False, aligned=True, visible=True),
            Observation("insert", glare=False, aligned=True, visible=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "trace.json"
            records = run(events, backend="demo", seed=42, output=out)
            self.assertEqual([r["decision"] for r in records], [
                "continue_vla", "reobserve", "realign_vla", "continue_vla", "continue_vla"
            ])
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["records"]), 5)


if __name__ == "__main__":
    unittest.main()
