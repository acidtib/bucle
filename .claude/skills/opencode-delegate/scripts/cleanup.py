"""Remove what delegated runs leave behind: stray worktrees, finished run folders and,
on request, the workers' Cargo target directory."""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PREFIX = 'opencode-delegate-'


def size(path):
    total = 0
    for item in path.rglob('*'):
        if item.is_file() and not item.is_symlink():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def git(root, *args):
    return subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)


def stray_worktrees(root, temp):
    """Worktrees registered under a run folder, for example after a killed launcher."""
    listing = git(root, 'worktree', 'list', '--porcelain')
    if listing.returncode != 0:
        return []
    paths = [line.split(' ', 1)[1] for line in listing.stdout.splitlines() if line.startswith('worktree ')]
    return [Path(path) for path in paths if Path(path).parent.name.startswith(PREFIX)
            and Path(path).parent.parent == temp]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cwd', default='.', help='any directory inside the repository')
    parser.add_argument('--all', action='store_true',
                        help='also remove run folders without a summary (runs still going or killed)')
    parser.add_argument('--target', help="the workers' CARGO_TARGET_DIR to delete, once no worker needs it")
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    temp = Path(tempfile.gettempdir()).resolve()
    top = git(Path(args.cwd), 'rev-parse', '--show-toplevel')
    root = Path(top.stdout.strip()) if top.returncode == 0 else None
    freed = 0

    if root:
        for path in stray_worktrees(root, temp):
            # A run without a summary may still be going; its worktree is in use.
            if not (path.parent / 'summary.json').exists() and not args.all:
                continue
            print(f'worktree {path}')
            if not args.dry_run:
                git(root, 'worktree', 'remove', '--force', str(path))
        if not args.dry_run:
            git(root, 'worktree', 'prune')

    for run in sorted(temp.glob(PREFIX + '*')):
        if not run.is_dir():
            continue
        finished = (run / 'summary.json').exists()
        if not finished and not args.all:
            print(f'kept {run} (no summary: still running?)')
            continue
        bytes_ = size(run)
        print(f'run folder {run} ({bytes_ / 2**20:.1f} MiB)')
        if not args.dry_run:
            shutil.rmtree(run, ignore_errors=True)
        freed += bytes_

    if args.target:
        target = Path(args.target).resolve()
        if root and (target == root or target == root / 'target'):
            sys.exit(f'refusing to delete {target}: pass the workers\' own target directory')
        if target.is_dir():
            bytes_ = size(target)
            print(f'target {target} ({bytes_ / 2**30:.2f} GiB)')
            if not args.dry_run:
                shutil.rmtree(target, ignore_errors=True)
            freed += bytes_

    print(f"{'would free' if args.dry_run else 'freed'} {freed / 2**20:.1f} MiB")


if __name__ == '__main__':
    main()
