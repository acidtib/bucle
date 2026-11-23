"""Check OpenCode startup without making a model call."""
import json
import os
import re
import signal
import subprocess


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=3)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def check_model(executable, cwd, run_dir, model):
    """Block a model name OpenCode doesn't list; skip quietly if listing fails."""
    try:
        result = subprocess.run([executable, 'models'], cwd=cwd, capture_output=True,
                                stdin=subprocess.DEVNULL, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    (run_dir / 'preflight-models.log').write_text(result.stdout + '\n' + result.stderr)
    available = {line.strip() for line in result.stdout.splitlines() if '/' in line}
    if result.returncode or not available:
        return None
    if model.split('#', 1)[0] not in available:
        return f'Model {model} is not in `opencode models`; check the name or provider login.'
    return None


def check(executable, cwd, run_dir, model=None):
    evidence = {'checks': [], 'blockers': []}
    try:
        result = subprocess.run([executable, '--version'], cwd=cwd, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=25)
    except (OSError, subprocess.TimeoutExpired) as exc:
        evidence['blockers'].append(f'OpenCode startup: {type(exc).__name__}')
    else:
        output = result.stdout + '\n' + result.stderr
        (run_dir / 'preflight-startup.log').write_text(output)
        if result.returncode:
            hint = ('Use host sandbox escalation for OpenCode state/log access.'
                    if re.search(r'EROFS|EACCES|read-only|permission denied', output, re.I)
                    else 'Inspect preflight-startup.log.')
            evidence['blockers'].append(f'OpenCode startup failed. {hint}')
        else:
            evidence['checks'].append('startup')
            problem = check_model(executable, cwd, run_dir, model) if model else None
            if problem:
                evidence['blockers'].append(problem)
            elif model:
                evidence['checks'].append('model')
    (run_dir / 'preflight.json').write_text(json.dumps(evidence, indent=2) + '\n')
    return evidence
