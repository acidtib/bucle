"""Run the orchestrator's verification commands after the worker finishes."""
import os
import subprocess
import time

from preflight import stop

TAIL_LINES = 20


def run_checks(commands, cwd, log_path, timeout):
    """Run each shell command in cwd; never trusts the worker's own report."""
    results = []
    with open(log_path, 'a', encoding='utf-8', errors='replace') as log:
        for command in commands:
            started = time.monotonic()
            process = subprocess.Popen(command, shell=True, cwd=cwd, stdin=subprocess.DEVNULL,
                                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                output, _ = process.communicate(timeout=timeout)
                code = process.returncode
            except subprocess.TimeoutExpired:
                stop(process)
                output, _ = process.communicate()
                code = 124
            except BaseException:
                stop(process)
                raise
            text = output.decode(errors='replace')
            elapsed = int((time.monotonic() - started) * 1000)
            log.write(f'$ {command}\n{text}\n(exit {code}, {elapsed} ms)\n\n')
            log.flush()
            result = {'cmd': command, 'exit_code': code, 'ms': elapsed}
            if code:
                result['tail'] = text.rstrip().splitlines()[-TAIL_LINES:]
            results.append(result)
    return results
