"""Execute the real Bash dependencies using CPU-only stand-in stages."""
from pathlib import Path
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh"
OLD_SCRIPT = ROOT / "ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_32gpu.sh"

FAKE_STAGE = r'''
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

argv = sys.argv[1:]
if argv and argv[0] == '-u':
    argv = argv[1:]
argv = argv[1:]
parser = argparse.ArgumentParser()
parser.add_argument('--stage', default='all')
parser.add_argument('--signals', nargs='+', default=['text', 'hidden_states'])
parser.add_argument('--gpus', default=','.join(map(str, range(38))))
parser.add_argument('--pipeline_dir', default='')
parser.add_argument('--reserved_training_gpus', default='')
parser.add_argument('--pipeline_plan', action='store_true')
parser.add_argument('--dry_run', action='store_true')
parser.add_argument('--mark_pipeline')
args, _ = parser.parse_known_args(argv)
gpus = args.gpus.split(',')
if args.pipeline_plan:
    print('\n'.join([
        args.stage, ','.join(args.signals), args.gpus,
        ','.join(gpus[:5]), ','.join(gpus[5:]), ','.join(gpus[5:10]),
        str(int(args.dry_run)), args.pipeline_dir, str(len(gpus)),
    ]))
    sys.exit()

events = Path(os.environ['ABLATION_TEST_EVENTS'])
events.mkdir(parents=True, exist_ok=True)
role = args.signals[0] + '_' + args.stage

def event(kind):
    path = events / (kind + '_' + role + '_' + str(os.getpid()) + '.json')
    path.write_text(json.dumps(dict(kind=kind, role=role, time=time.monotonic(), gpus=args.gpus)))

if args.mark_pipeline:
    event('mark')
    sys.exit()

def cancelled(signum, frame):
    event('cancelled')
    sys.exit(143)

signal.signal(signal.SIGTERM, cancelled)
event('start')
if os.environ.get('ABLATION_TEST_FAIL') == role:
    time.sleep(.3)
    event('failed')
    sys.exit(19)
duration = {
    'text_train': .2, 'hidden_states_forward': 1., 'text_eval': 3.,
    'hidden_states_train': .2, 'hidden_states_eval': .2,
}.get(role, 0.)
if os.environ.get('ABLATION_TEST_FAIL') and role == 'hidden_states_forward':
    duration = 10.
time.sleep(duration)
event('end')
'''


class BashPipelineTests(unittest.TestCase):
    def run_pipeline(self, folder, fail=False, script=SCRIPT):
        bash = os.environ.get("ABLATION_TEST_BASH")
        if not bash and os.name != "nt":
            bash = shutil.which("bash")
        if not bash:
            self.skipTest("Select a native Bash with ABLATION_TEST_BASH on Windows")
        fake = folder / "stage.py"
        fake.write_text(FAKE_STAGE, encoding="utf-8")
        python = folder / "python.sh"
        python.write_text(f'#!/usr/bin/env bash\nexec {shlex.quote(Path(sys.executable).as_posix())} {shlex.quote(fake.as_posix())} "$@"\n', encoding="utf-8")
        python.chmod(0o755)
        env = dict(os.environ, PYTHON_BIN=python.as_posix(), ABLATION_TEST_EVENTS=str(folder / "events"))
        (folder / "run").mkdir()
        (folder / "run/hidden_trained.ready").write_text("{}")
        if fail:
            env["ABLATION_TEST_FAIL"] = "text_train"
        result = subprocess.run([bash, script.as_posix(), "--pipeline_dir", (folder / "run").as_posix()],
                                cwd=ROOT.parent, env=env, capture_output=True, text=True, timeout=20)
        events = [json.loads(path.read_text()) for path in (folder / "events").glob("*.json")]
        self.assertFalse((folder / "run/hidden_trained.ready").exists())
        return result, {(event["kind"], event["role"]): event for event in events}

    def test_overlap_and_stage_dependency_order(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="bash_pipeline_") as directory:
            result, events = self.run_pipeline(Path(directory))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(("start", "text_train"), events, result.stdout + result.stderr + repr(events))
            self.assertEqual(events["start", "text_train"]["gpus"], "0,1,2,3,4")
            self.assertEqual(events["start", "hidden_states_forward"]["gpus"], ",".join(map(str, range(5, 38))))
            self.assertEqual(events["start", "hidden_states_train"]["gpus"], "5,6,7,8,9")
            for role in ("text_eval", "hidden_states_eval"):
                self.assertEqual(events["start", role]["gpus"], ",".join(map(str, range(38))))
            self.assertLess(events["start", "text_eval"]["time"], events["end", "hidden_states_forward"]["time"])
            self.assertGreater(events["start", "hidden_states_train"]["time"], events["end", "hidden_states_forward"]["time"])
            self.assertGreater(events["start", "hidden_states_eval"]["time"], events["end", "hidden_states_train"]["time"])
            self.assertLess(events["start", "hidden_states_eval"]["time"], events["end", "text_eval"]["time"])

    def test_old_entry_forwards_to_38_gpu_pipeline(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="bash_pipeline_") as directory:
            result, events = self.run_pipeline(Path(directory), script=OLD_SCRIPT)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(events["start", "hidden_states_forward"]["gpus"], ",".join(map(str, range(5, 38))))

    def test_failed_stage_stops_the_other_pipeline(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="bash_pipeline_") as directory:
            result, events = self.run_pipeline(Path(directory), fail=True)
            self.assertEqual(result.returncode, 19, result.stdout + result.stderr + repr(events))
            self.assertNotIn(("end", "hidden_states_forward"), events)
            if os.name != "nt":
                self.assertIn(("cancelled", "hidden_states_forward"), events)
            self.assertNotIn(("start", "hidden_states_train"), events)


if __name__ == "__main__":
    unittest.main()
