import os
import signal
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import labworker
from supervisor import supervise


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.job = labworker.Job(1, 'moss.train', {}, {}, self.root / 'out')

    def run_child(self, code, progress=lambda event: None, grace=1):
        return supervise([sys.executable, '-c', code], self.root, self.job, progress,
                         self.root / 'train.log', grace=grace, poll=0.01)

    def test_structured_events_and_logs_are_separate(self):
        events = []
        result = self.run_child('import os,json; print("human log"); '
            'os.write(int(os.environ["LAB_EVENT_FD"]), b\'{"type":"progress","step":1,"total":2}\\n\')',
            events.append)
        self.assertEqual(0, result)
        self.assertEqual([{'type': 'progress', 'step': 1, 'total': 2}], events)
        self.assertIn('human log', (self.root / 'train.log').read_text())

    def test_cancel_signals_then_allows_safe_checkpoint_and_reaps(self):
        events = []
        def event(value):
            events.append(value)
            if value['type'] == 'ready':
                self.job.cancelled.set()
        self.run_child('''import os,signal,time
stop=False
def flag(*_):
    global stop
    stop=True
signal.signal(signal.SIGUSR1, flag)
fd=int(os.environ['LAB_EVENT_FD'])
os.write(fd,b'{"type":"ready"}\\n')
while not stop: time.sleep(.01)
open('saved','w').write('checkpoint')
os.write(fd,b'{"type":"cancelled"}\\n')
''', event)
        self.assertTrue((self.root / 'saved').is_file())
        self.assertEqual('cancelled', events[-1]['type'])

    def test_unresponsive_cancel_is_bounded_and_kills_process_group(self):
        def event(value):
            self.pid = value['pid']
            self.job.cancelled.set()
        result = self.run_child('''import os,signal,time,json
signal.signal(signal.SIGUSR1,signal.SIG_IGN)
os.write(int(os.environ['LAB_EVENT_FD']), (json.dumps({'type':'ready','pid':os.getpid()})+'\\n').encode())
while True: time.sleep(.1)
''', event, grace=.05)
        self.assertLess(result, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(self.pid, 0)

    def test_bad_event_and_event_handler_error_reap_child(self):
        with self.assertRaises(labworker.JobError):
            self.run_child('import os,time; os.write(int(os.environ["LAB_EVENT_FD"]),b"not json\\n"); time.sleep(10)')
        with self.assertRaisesRegex(RuntimeError, 'callback'):
            self.run_child('import os,time; os.write(int(os.environ["LAB_EVENT_FD"]),b\'{"type":"ready"}\\n\'); time.sleep(10)',
                           lambda event: (_ for _ in ()).throw(RuntimeError('callback')))

    def test_nonzero_exit_propagated(self):
        self.assertEqual(7, self.run_child('raise SystemExit(7)'))

    def test_graceful_request_only_signals_trainer_not_helper_processes(self):
        def event(value):
            self.job.cancelled.set()
        self.run_child('''import os,signal,time
stop=False
def flag(*_):
    global stop
    stop=True
signal.signal(signal.SIGUSR1,flag)
helper=os.fork()
if helper == 0:
    signal.signal(signal.SIGUSR1,lambda *_: open('helper-signalled','w').write('bad'))
    open('helper-ready','w').close()
    while True: time.sleep(.01)
while not os.path.exists('helper-ready'): time.sleep(.01)
os.write(int(os.environ['LAB_EVENT_FD']),b'{"type":"ready"}\\n')
while not stop: time.sleep(.01)
time.sleep(.05)
''', event)
        self.assertFalse((self.root / 'helper-signalled').exists())

    def test_default_grace_fits_backend_thirty_second_cancel_budget(self):
        import inspect
        self.assertEqual(25.0, inspect.signature(supervise).parameters['grace'].default)
