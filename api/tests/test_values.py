"""Card readings become the flat JSON from the autofill spec."""

from __future__ import annotations

import unittest

from tccc_queue.values import values_from_readings


class ValueTests(unittest.TestCase):
    def test_every_reading_is_kept_and_formats_are_rewritten(self) -> None:
        values, score, components = values_from_readings(
            [
                {"address": "front/name", "value": "DOE, JOHN A", "score": 0.97},
                {"address": "front/allergies", "value": "N/A", "score": 0.2},
                {"address": "front/male", "value": True, "score": 0.99},
                {"address": "front/female", "value": False, "score": 0.99},
                {"address": "front/service", "value": "USA", "score": 0.9},
                {"address": "front/avpu_1", "value": "Pain", "score": 0.8},
                {"address": "front/pulse_rate_1", "value": "128 radial", "score": 0.7},
                {"address": "front/blood_1", "value": "90 / 60", "score": 0.7},
                {"address": "front/time_1", "value": "1350L", "score": 0.6},
                {"address": "front/blood_2", "value": "palp", "score": 0.4},
                {"address": "back/eye_shield_left", "value": True, "score": 0.95},
            ]
        )
        self.assertEqual(values["NAME"], "DOE, JOHN A")
        self.assertEqual(values["ALLERGIES"], "N/A")
        self.assertIs(values["CB_GENDER_MALE"], True)
        self.assertIs(values["CB_GENDER_FEMALE"], False)
        self.assertEqual(values["SERVICE"], "A")
        self.assertEqual(values["SS_AVPU_1"], "Pain")
        self.assertEqual(values["SS_PULSE_1"], "128")
        self.assertEqual(values["SS_BP_1"], "90/60")
        self.assertEqual(values["SS_BP_2"], "palp")
        self.assertEqual(values["SS_TIME_1"], "13:50")
        self.assertIs(values["CB_EYE_SHIELD"], True)
        self.assertIs(values["CB_EYE_SHIELD_LEFT"], True)
        self.assertEqual(score, "0.75")
        self.assertIn("signs_and_symptoms", components)
        self.assertEqual(components["gender"], "0.99")

    def test_marked_body_region(self) -> None:
        values, _score, components = values_from_readings(
            [
                {"address": "front/body_front/upper_left_leg", "value": True, "score": 0.8},
                {"address": "front/body_back/head", "value": False, "score": 0.9},
            ]
        )
        self.assertIs(values["INJURY_UPPER_LEFT_LEG"], True)
        self.assertIs(values["INJURY_HEAD_BACK"], False)
        self.assertEqual(components["injuries"], "0.85")


if __name__ == "__main__":
    unittest.main()
