import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


class TileGeneration(unittest.TestCase):
    def test_generation_only(self):
        workers = Path(__file__).resolve().parents[1]
        for name in ('moss', 'krea', 'zimage', 'qwen', 'flux3', 'h3image'):
            with self.subTest(name=name):
                script = workers / name / (name + '_worker.py')
                env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(workers / d) for d in ('sdk', 'comfy')))
                manifest = json.loads(subprocess.check_output([sys.executable, script, 'manifest'], env=env))
                controls = [k['id'] for k in manifest['kinds'] if 'tileable' in k['params']['properties']]
                self.assertEqual(controls, [name + '.t2i'])
