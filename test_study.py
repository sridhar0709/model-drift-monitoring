import unittest
from study import monitor


class TestStudy(unittest.TestCase):
    def test_monitor(self):
        a = monitor()
        self.assertTrue(a['drift_alert'])
        self.assertEqual(a['decision'], 'Pause and investigate')
        self.assertGreater(a['current']['brier'], a['reference']['brier'])

    def test_reproducibility(self):
        self.assertEqual(monitor(), monitor())
        self.assertNotEqual(monitor(), monitor(1701))
