"""Run a worker in a throwaway git worktree and land its changes as a patch.

The worktree starts from HEAD plus the project's uncommitted state (tracked
changes and untracked, non-ignored files). Dependency folders are symlinked
from the main checkout instead of installed. Snapshots use a private index, so
neither checkout's index, branches, or history are touched; nothing is committed.
"""
import os
import contextlib
import fcntl
from pathlib import Path
import shutil
import subprocess

LINK_DIRS = ('node_modules', '.venv', 'venv', 'vendor')
# Test and tool caches never count as the worker's changes, even without a .gitignore.
CACHE_GLOBS = ('**/__pycache__/**', '**/*.pyc', '**/.pytest_cache/**', '**/.mypy_cache/**',
               '**/.ruff_cache/**',
               # Package managers in a monorepo create these below the root during a run.
               '**/node_modules', '**/node_modules/**', '**/.venv', '**/.venv/**',
               '**/venv', '**/venv/**')


class WorktreeError(Exception):
    pass


class NotARepository(WorktreeError):
    """The project can't use worktrees; the launcher falls back to direct edits."""


def git(cwd, *args, data=None, env=None):
    result = subprocess.run(['git', *args], cwd=cwd, input=data, capture_output=True, env=env)
    if result.returncode:
        message = result.stderr.decode(errors='replace').strip() or f'git {args[0]} failed'
        raise WorktreeError(message)
    return result.stdout


def untracked(root):
    names = git(root, 'ls-files', '--others', '--exclude-standard', '-z').split(b'\0')
    return [os.fsdecode(name) for name in names if name]


def snapshot(path, links, index):
    """Write the worktree's current files as a git tree object; returns its id."""
    env = dict(os.environ, GIT_INDEX_FILE=str(index))
    git(path, 'read-tree', 'HEAD', env=env)
    excludes = [f':(exclude){name}' for name in links] + [f':(exclude,glob){g}' for g in CACHE_GLOBS]
    git(path, 'add', '-A', '--', '.', *excludes, env=env)
    return git(path, 'write-tree', env=env).decode().strip()


def create(project, run_dir):
    project = Path(project)
    if not shutil.which('git'):
        raise NotARepository('git is not installed')
    try:
        root = Path(git(project, 'rev-parse', '--show-toplevel').decode().strip())
        git(root, 'rev-parse', '--verify', 'HEAD')
    except WorktreeError as exc:
        raise NotARepository(f'not a git repository with at least one commit ({exc})')
    path = Path(run_dir) / 'worktree'
    git(root, 'worktree', 'add', '--detach', str(path), 'HEAD')
    info = {'root': str(root), 'path': str(path), 'subdir': str(project.relative_to(root)),
            'links': [], 'index': str(Path(run_dir) / 'snapshot.index')}
    try:
        changes = git(root, 'diff', 'HEAD', '--binary')
        if changes:
            git(path, 'apply', '--binary', '--whitespace=nowarn', data=changes)
        for name in untracked(root):
            target = path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, target, follow_symlinks=False)
        for name in LINK_DIRS:
            source = root / name
            if source.is_dir() and not (path / name).exists():
                (path / name).symlink_to(source, target_is_directory=True)
                info['links'].append(name)
        info['base_tree'] = snapshot(path, info['links'], info['index'])
    except BaseException:
        remove(info)
        raise
    return info


def collect(info, patch_path):
    """Save the worker's changes as a binary patch; returns the changed paths."""
    path = Path(info['path'])
    tree = snapshot(path, info['links'], info['index'])
    patch = git(path, 'diff', '--binary', info['base_tree'], tree)
    Path(patch_path).write_bytes(patch)
    names = git(path, 'diff', '--name-only', '-z', info['base_tree'], tree).split(b'\0')
    return [os.fsdecode(name) for name in names if name]


def blob(root, name):
    """Blob id of a path as it is now in the main checkout, or None if absent."""
    path = root / name
    if path.is_symlink():
        return git(root, 'hash-object', '--stdin', data=os.fsencode(os.readlink(path))).decode().strip()
    if path.is_dir():
        return 'directory'
    if not path.exists():
        return None
    return git(root, 'hash-object', '--', name).decode().strip()


def conflicts(info, changed):
    """Paths the worker changed that someone else also changed in the main checkout."""
    root = Path(info['root'])
    clashes = []
    for name in changed:
        try:
            base = git(root, 'rev-parse', '--verify', '--quiet', f"{info['base_tree']}:{name}").decode().strip()
        except WorktreeError:
            base = None
        if blob(root, name) != base:
            clashes.append(name)
    return clashes


@contextlib.contextmanager
def landing_lock(root):
    """Serialize landings from parallel workers into the same repository."""
    common = Path(git(root, 'rev-parse', '--git-common-dir').decode().strip())
    common = common if common.is_absolute() else root / common
    with open(common / 'opencode-delegate.lock', 'w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def land(info, patch_path, changed):
    """Apply the patch to the main checkout's files only.

    Returns (status, clashing paths). Only the files this worker changed are
    compared, so parallel workers on different files all land, while a file that
    changed in the main checkout since the run started is never overwritten.
    """
    root = Path(info['root'])
    patch = Path(patch_path).read_bytes()
    if not patch:
        return 'no_changes', []
    with landing_lock(root):
        clashes = conflicts(info, changed)
        if clashes:
            return 'conflict', clashes
        try:
            git(root, 'apply', '--check', '--binary', '--whitespace=nowarn', data=patch)
        except WorktreeError:
            return 'conflict', []
        git(root, 'apply', '--binary', '--whitespace=nowarn', data=patch)
    return 'landed', []


def remove(info):
    path = Path(info['path'])
    for name in info.get('links', []):
        link = path / name
        if link.is_symlink():
            link.unlink()
    try:
        git(Path(info['root']), 'worktree', 'remove', '--force', str(path))
    except WorktreeError:
        pass
    Path(info['index']).unlink(missing_ok=True)
