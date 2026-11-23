"""Offline regression tests; no provider access or downloads."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import delegate


FAKE_OPENCODE = """import json, os, sys
from pathlib import Path
if '--version' in sys.argv:
    print('opencode v2.2.5'); sys.exit(0)
if 'models' in sys.argv:
    print('opencode-go/deepseek-v4.1-flash'); sys.exit(0)
task = sys.stdin.read()
env = os.environ
if env.get('FAKE_EXPECT_WORKTREE'):
    assert 'isolated git worktree' in task
    assert Path('tracked.txt').read_text() == 'v2 uncommitted\\n'
    assert Path('untracked.txt').read_text() == 'mine\\n'
    assert Path('node_modules').is_symlink()
if env.get('FAKE_SLEEP'):
    import time; time.sleep(float(env['FAKE_SLEEP']))
if env.get('FAKE_EDIT'):
    Path(env['FAKE_EDIT']).write_text('worker\\n')
if env.get('FAKE_CACHE'):
    assert env.get('PYTHONDONTWRITEBYTECODE') == '1'
    Path('worker.pyc').write_text('cache')
if env.get('FAKE_MAIN_EDIT'):
    Path(env['FAKE_MAIN_EDIT']).write_text('raced\\n')
status = env.get('FAKE_STATUS', 'done')
print(json.dumps({'type': 'text', 'part': {'text': f'Status: {status}'}}))
print(json.dumps({'type': 'step_finish', 'part': {'reason': 'stop'}}))
"""


def text(value):
    return {'type': 'text', 'part': {'text': value}}


class DelegationTests(unittest.TestCase):
    def handoff(self, events, code=0, forced=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                result = delegate.finish(root, code, forced)
            return result, json.loads((root / 'summary.json').read_text()), (root / 'final.md').read_text(), output.getvalue()

    def test_final_only(self):
        result, summary, final, output = self.handoff([
            text('CHATTER'), {'type': 'tool_use', 'part': {'output': 'NOISY_LOG'}},
            {'type': 'step_start'}, {'type': 'reasoning', 'part': {'text': 'REASONING'}},
            text('Status: done\nAnswer: requested result'),
            {'type': 'step_finish', 'part': {'reason': 'stop'}},
        ])
        self.assertEqual(result, 0)
        self.assertEqual(summary['task_status'], 'done')
        for value in ('CHATTER', 'NOISY_LOG', 'REASONING'):
            self.assertNotIn(value, final+output)

    def test_real_blocked_handoff_with_markdown_is_not_success(self):
        result, summary, final, _ = self.handoff([
            text('Status: **blocked**\nBrowser "firefox" is not installed.'),
            {'type': 'step_finish', 'part': {'reason': 'stop'}}])
        self.assertEqual(result, 20)
        self.assertEqual(summary['process_exit_code'], 0)
        self.assertEqual(summary['run_status'], 'responded')
        self.assertEqual(summary['task_status'], 'blocked')
        self.assertIn('not installed', final)

    def test_partial_is_not_success(self):
        self.assertEqual(self.handoff([text('Status: partial'),
            {'type': 'step_finish', 'part': {'reason': 'stop'}}])[0], 21)

    def test_missing_finish_or_status_is_incomplete(self):
        for events in ([text('Status: done')], [text('Looks good'),
                       {'type': 'step_finish', 'part': {'reason': 'stop'}}], []):
            self.assertNotEqual(self.handoff(events)[0], 0)

    def test_timeout_error_and_failed_exit_suppress_partial_output(self):
        for code, forced in [(124, 'timeout'), (130, 'interrupted'), (7, None)]:
            result, _, final, _ = self.handoff([text('unfinished')], code, forced)
            self.assertEqual(result, code)
            self.assertEqual(final, '')
        for events in ([text('Status: done'), {'type': 'step_finish', 'part': {'reason': 'stop'}},
                        {'type': 'error'}],
                       [{'type': 'error'}, text('Status: done')]):
            result, summary, final, _ = self.handoff(events)
            self.assertNotEqual(result, 0)
            self.assertEqual(summary['run_status'], 'error')
            self.assertEqual(final, '')

    def test_recovered_error_keeps_completed_handoff(self):
        result, summary, final, _ = self.handoff([
            {'type': 'error'}, {'type': 'step_start'}, text('Status: done\nAnswer: OK'),
            {'type': 'step_finish', 'part': {'reason': 'stop'}}])
        self.assertEqual(result, 0)
        self.assertEqual(summary['run_status'], 'responded')
        self.assertEqual(summary['error_events'], 1)
        self.assertIn('Answer: OK', final)

    def test_launcher_preflight_prevents_model_call_and_task_is_literal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / 'opencode'
            fake.write_text(f'#!{sys.executable}\n'+"""import json,os,sys
from pathlib import Path
if '--version' in sys.argv:
    if os.environ.get('FAIL_STARTUP'):
        print('EROFS read-only file system'); sys.exit(1)
    print('opencode v2.2.5'); sys.exit(0)
if 'models' in sys.argv:
    print('opencode-go/deepseek-v4.1-flash'); sys.exit(0)
task=sys.stdin.read()
assert '$(touch INJECTED)' in task
assert task.startswith('OPENCODE DELEGATED WORKER')
assert '--auto' not in sys.argv
scratch=Path(os.environ['OPENCODE_WORKER_SCRATCHPAD'])
assert scratch.is_dir() and str(scratch) in task
(Path.cwd()/'MODEL_CALLED').touch()
print(json.dumps({'type':'text','part':{'text':'Status: done\\nAnswer: OK'}}))
print(json.dumps({'type':'step_finish','part':{'reason':'stop'}}))
""")
            fake.chmod(0o755)
            task = root / 'task.txt'
            task.write_text('Check literal $(touch INJECTED).')
            env = dict(os.environ, PATH=str(root)+os.pathsep+os.environ['PATH'])
            command = [sys.executable, '-B', str(Path(delegate.__file__).resolve()), '--cwd', str(root), '--task', str(task)]
            result = subprocess.run(command, env=dict(env, FAIL_STARTUP='1'), capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root/'MODEL_CALLED').exists())
            self.assertIn('sandbox escalation', result.stdout)
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr+result.stdout)
            self.assertTrue((root/'MODEL_CALLED').exists())
            self.assertFalse((root/'INJECTED').exists())

    def test_sigterm_to_launcher_stops_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / 'opencode'
            fake.write_text(f'#!{sys.executable}\n'+"""import os,sys,time
from pathlib import Path
if '--version' in sys.argv:
    print('opencode v2.2.5'); sys.exit(0)
if 'models' in sys.argv:
    print('opencode-go/deepseek-v4.1-flash'); sys.exit(0)
sys.stdin.read()
(Path.cwd()/'worker.pid').write_text(str(os.getpid()))
time.sleep(30)
(Path.cwd()/'STILL_RAN').touch()
""")
            fake.chmod(0o755)
            task = root / 'task.txt'
            task.write_text('Sleep.')
            env = dict(os.environ, PATH=str(root)+os.pathsep+os.environ['PATH'], TMPDIR=str(root))
            launcher = subprocess.Popen([sys.executable, '-B', str(Path(delegate.__file__).resolve()),
                                         '--cwd', str(root), '--task', str(task)],
                                        env=env, stdout=subprocess.PIPE, text=True)
            pid_file = root / 'worker.pid'
            for _ in range(100):
                if pid_file.exists() and pid_file.read_text():
                    break
                time.sleep(0.05)
            worker = int(pid_file.read_text())
            launcher.send_signal(signal.SIGTERM)
            output, _ = launcher.communicate(timeout=10)
            self.assertEqual(launcher.returncode, 128 + signal.SIGTERM)
            with self.assertRaises(ProcessLookupError):
                os.kill(worker, 0)
            run_dir = Path(output.splitlines()[0].removeprefix('Run directory: '))
            self.assertEqual(run_dir.parent, root)
            summary = json.loads((run_dir / 'summary.json').read_text())
            self.assertEqual(summary['run_status'], 'terminated')

    def launch(self, root, *extra, env=None):
        """Run the launcher against a configurable fake OpenCode in root/bin."""
        bin_dir = root / 'bin'
        bin_dir.mkdir(exist_ok=True)
        fake = bin_dir / 'opencode'
        fake.write_text(f'#!{sys.executable}\n' + FAKE_OPENCODE)
        fake.chmod(0o755)
        task = root / 'task.txt'
        task.write_text('Do the thing.')
        environment = dict(os.environ, PATH=str(bin_dir)+os.pathsep+os.environ['PATH'], TMPDIR=str(root))
        environment.update(env or {})
        project = root / 'project'
        project.mkdir(exist_ok=True)
        result = subprocess.run([sys.executable, '-B', str(Path(delegate.__file__).resolve()),
                                 '--cwd', str(project), '--task', str(task), *extra],
                                env=environment, capture_output=True, text=True, timeout=60)
        runs = sorted(root.glob('opencode-delegate-*'), key=lambda run: run.stat().st_mtime_ns)
        summary = json.loads((runs[-1] / 'summary.json').read_text()) if runs else {}
        return result, summary, project

    def git_project(self, root):
        project = root / 'project'
        project.mkdir()
        def git(*args):
            subprocess.run(['git', *args], cwd=project, check=True, capture_output=True)
        git('init', '-q')
        git('config', 'user.email', 't@example.com')
        git('config', 'user.name', 'T')
        (project / '.gitignore').write_text('node_modules/\n')
        (project / 'tracked.txt').write_text('v1\n')
        git('add', '.')
        git('commit', '-qm', 'init')
        (project / 'tracked.txt').write_text('v2 uncommitted\n')
        (project / 'untracked.txt').write_text('mine\n')
        (project / 'node_modules').mkdir()
        (project / 'node_modules' / 'dep.js').write_text('dep\n')
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=project, capture_output=True, text=True).stdout
        return project, head

    def test_verify_checks_decide_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, summary, _ = self.launch(root, '--verify', 'test -f made.txt', env={'FAKE_EDIT': 'made.txt'})
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual(summary['checks'], 'pass')
            result, summary, _ = self.launch(root, '--verify', 'echo BROKEN_OUTPUT; exit 3')
            self.assertEqual(result.returncode, 22)
            self.assertEqual(summary['task_status'], 'done')
            self.assertEqual(summary['checks'], 'fail')
            self.assertEqual(summary['check_results'][0]['exit_code'], 3)
            self.assertIn('BROKEN_OUTPUT', result.stdout)
            result, summary, _ = self.launch(root, '--verify', 'true', env={'FAKE_STATUS': 'blocked'})
            self.assertEqual(result.returncode, 20)
            self.assertEqual(summary['checks'], 'none')
            self.assertIn('skipped_checks', summary)

    def test_unknown_model_blocks_before_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, summary, project = self.launch(root, '--model', 'nope/missing')
            self.assertEqual(result.returncode, 2)
            self.assertEqual(summary['run_status'], 'preflight_blocked')
            self.assertFalse((project / 'MODEL_CALLED').exists())

    def test_worktree_lands_passing_work_without_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, head = self.git_project(root)
            result, summary, _ = self.launch(root, '--worktree', '--verify', 'test -f made.txt && grep -q v2 tracked.txt',
                                             env={'FAKE_EDIT': 'made.txt', 'FAKE_EXPECT_WORKTREE': '1'})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(summary['worktree']['status'], 'landed')
            self.assertEqual(summary['worktree']['changed'], ['made.txt'])
            self.assertEqual((project / 'made.txt').read_text(), 'worker\n')
            self.assertEqual((project / 'tracked.txt').read_text(), 'v2 uncommitted\n')
            self.assertEqual((project / 'untracked.txt').read_text(), 'mine\n')
            self.assertFalse((project / 'MODEL_CALLED').exists())
            git = lambda *a: subprocess.run(['git', *a], cwd=project, capture_output=True, text=True).stdout
            self.assertEqual(git('rev-parse', 'HEAD'), head)
            self.assertEqual(len(git('worktree', 'list').splitlines()), 1)
            self.assertNotIn('made.txt', git('diff', '--cached', '--name-only'))

    def test_worktree_keeps_failed_or_racing_work_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, _ = self.git_project(root)
            result, summary, _ = self.launch(root, '--worktree', '--verify', 'false', env={'FAKE_EDIT': 'made.txt'})
            self.assertEqual(result.returncode, 22)
            self.assertEqual(summary['worktree']['status'], 'not_landed')
            self.assertFalse((project / 'made.txt').exists())
            self.assertIn('made.txt', Path(summary['worktree']['patch']).read_text())
            # Someone else wrote the same file during the run: never overwrite it.
            result, summary, _ = self.launch(root, env={'FAKE_EDIT': 'made.txt', 'FAKE_MAIN_EDIT': str(project / 'made.txt')})
            self.assertEqual(result.returncode, 24, result.stdout)
            self.assertEqual(summary['worktree']['status'], 'conflict')
            self.assertEqual(summary['worktree']['conflicts'], ['made.txt'])
            self.assertEqual((project / 'made.txt').read_text(), 'raced\n')
            (project / 'made.txt').unlink()

    def test_cache_files_never_land(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, _ = self.git_project(root)
            check = ('mkdir -p __pycache__ pkg/__pycache__ .pytest_cache && touch __pycache__/c.pyc '
                     'pkg/__pycache__/m.pyc stray.pyc .pytest_cache/x && test -f made.txt')
            result, summary, _ = self.launch(root, '--verify', check,
                                             env={'FAKE_EDIT': 'made.txt', 'FAKE_CACHE': '1'})
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual(summary['worktree']['changed'], ['made.txt'])
            for junk in ('__pycache__', 'pkg', 'stray.pyc', '.pytest_cache', 'worker.pyc'):
                self.assertFalse((project / junk).exists(), junk)

    def test_worktree_lands_alongside_edits_to_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, _ = self.git_project(root)
            result, summary, _ = self.launch(root, env={'FAKE_EDIT': 'made.txt', 'FAKE_MAIN_EDIT': str(project / 'tracked.txt')})
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual(summary['worktree']['status'], 'landed')
            self.assertEqual((project / 'made.txt').read_text(), 'worker\n')
            self.assertEqual((project / 'tracked.txt').read_text(), 'raced\n')

    def test_parallel_workers_on_different_files_both_land(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, _ = self.git_project(root)
            self.launch(root, '--dry-run')  # writes the fake opencode
            env = dict(os.environ, PATH=str(root / 'bin')+os.pathsep+os.environ['PATH'],
                       TMPDIR=str(root), FAKE_SLEEP='1')
            jobs = [subprocess.Popen([sys.executable, '-B', str(Path(delegate.__file__).resolve()),
                                      '--cwd', str(project), '--task', str(root / 'task.txt'),
                                      '--verify', f'test -f {name}'],
                                     env=dict(env, FAKE_EDIT=name), stdout=subprocess.PIPE, text=True)
                    for name in ('one.txt', 'two.txt')]
            outputs = [job.communicate(timeout=60)[0] for job in jobs]
            self.assertEqual([job.returncode for job in jobs], [0, 0], outputs)
            self.assertEqual((project / 'one.txt').read_text(), 'worker\n')
            self.assertEqual((project / 'two.txt').read_text(), 'worker\n')
            self.assertEqual((project / 'tracked.txt').read_text(), 'v2 uncommitted\n')

    def test_worktree_is_default_and_falls_back_without_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, summary, project = self.launch(root, '--worktree')
            self.assertEqual(result.returncode, 2)
            self.assertEqual(summary['run_status'], 'worktree_error')
            result, summary, project = self.launch(root, env={'FAKE_EDIT': 'made.txt'})
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual(summary['worktree']['status'], 'not_used')
            self.assertIn('not a git repository', summary['worktree']['note'])
            self.assertEqual((project / 'made.txt').read_text(), 'worker\n')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, _ = self.git_project(root)
            result, summary, _ = self.launch(root, env={'FAKE_EXPECT_WORKTREE': '1'})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(summary['worktree']['status'], 'no_changes')
            result, summary, _ = self.launch(root, '--no-worktree', env={'FAKE_EDIT': 'direct.txt'})
            self.assertEqual(summary['worktree']['status'], 'not_used')
            self.assertEqual((project / 'direct.txt').read_text(), 'worker\n')


if __name__ == '__main__':
    unittest.main()
