"""Linux execution boundary. No data import, model access or answer formatting here."""
from __future__ import annotations

import platform
import os
import shutil
import sys
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Sequence


def find_bwrap() -> str | None:
    explicit = os.environ.get('DATAMATE_BWRAP')
    if explicit:
        found = shutil.which(explicit)
        if not found:
            raise RuntimeError(f'DATAMATE_BWRAP is not executable: {explicit}')
        return str(Path(found).resolve())
    env_binary = Path(sys.prefix) / 'bin' / 'bwrap'
    if env_binary.is_file() and os.access(env_binary, os.X_OK):
        return str(env_binary)
    local = Path(__file__).resolve().parents[1] / '.tools' / 'bubblewrap' / 'bin' / 'bwrap'
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return shutil.which('bwrap')


@lru_cache(maxsize=4)
def _check_bwrap(executable: str) -> None:
    help_text = subprocess.run([executable, '--help'], capture_output=True, text=True, timeout=5)
    if help_text.returncode or '--size' not in help_text.stdout:
        raise RuntimeError("bubblewrap must support --size for a real tmpfs quota (use bubblewrap >= 0.8); upgrade the host package.")


def sandbox_command(workspace: Path, bootstrap: str, seconds: int,
                    protected_paths: Sequence[Path], disk_bytes: int) -> list[str]:
    if platform.system() != "Linux":
        raise RuntimeError("Linux bubblewrap (bwrap) is required; no unsandboxed fallback.")
    executable = find_bwrap()
    if not executable:
        raise RuntimeError('bubblewrap missing; run bash scripts/setup_sandbox.sh')
    _check_bwrap(executable)
    # Build an empty namespace. Never mount the host root, home, datasets,
    # model files, result directory, credentials or other question workspaces.
    mounts = [Path(p) for p in ("/usr", "/bin", "/lib", "/lib64") if Path(p).exists()]
    for runtime in (Path(sys.prefix).absolute(), Path(sys.base_prefix).absolute()):
        if not any(runtime == p or p in runtime.parents for p in mounts):
            mounts.append(runtime)
    for source in mounts:
        for data in protected_paths:
            data = data.resolve()
            if source == data or source in data.parents or data in source.parents:
                raise RuntimeError(f"Runtime mount overlaps protected data: {source}; use a separate virtualenv.")
    command = [executable, "--unshare-all", "--die-with-parent", "--new-session"]
    for source in mounts:
        command += ["--ro-bind", str(source), str(source)]
    for name in ("/etc/ld.so.cache", "/etc/localtime"):
        if Path(name).exists():
            command += ["--ro-bind", name, name]
    command += ["--ro-bind", str(workspace), "/tmp",
                "--size", str(disk_bytes), "--tmpfs", "/tmp/output",
                "--ro-bind", str(workspace / "output"), "/previous_output",
                "--proc", "/proc", "--dev", "/dev", "--remount-ro", "/dev",
                "--remount-ro", "/", "--clearenv"]
    for name, value in {"HOME":"/tmp/output", "PATH":"/usr/bin:/bin",
                        "TMPDIR":"/tmp/output/.tmp", "OPENBLAS_NUM_THREADS":"1",
                        "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
                        "DATAMATE_RPC_SOCKET":"/tmp/.rpc.sock",
                        "DATAMATE_CPU_SECONDS":str(seconds)}.items():
        command += ["--setenv", name, value]
    return command + ["--chdir", "/tmp", str(Path(sys.executable).absolute()), "-I", "-c", bootstrap]


# Applied in the fresh interpreter before agent code, never in a preexec_fn
# after forking the multithreaded CUDA/LLM parent.
LIMITS_BOOTSTRAP = r'''
import os, resource
_cpu = int(os.environ["DATAMATE_CPU_SECONDS"])
resource.setrlimit(resource.RLIMIT_CPU, (_cpu, _cpu + 1))
resource.setrlimit(resource.RLIMIT_AS, (2*1024**3, 2*1024**3))
resource.setrlimit(resource.RLIMIT_FSIZE, (64*1024**2, 64*1024**2))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
'''


SYSCALL_FILTER = r'''
# Imports finish before installing the irreversible kernel syscall filter.
# One interpreter cannot bypass the RAM budget by spawning children or threads,
# execute pip/shell programs, inspect another process or alter namespaces.
import ctypes, errno
_seccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
_seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
_seccomp.seccomp_init.restype = ctypes.c_void_p
_seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
_seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
_seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
_seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
_seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
_filter = _seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
if not _filter: raise RuntimeError("Cannot initialize syscall filter")
try:
    for _name in ("clone", "clone3", "fork", "vfork", "execve", "execveat", "ptrace",
                  "process_vm_readv", "process_vm_writev", "mount", "umount2", "unshare",
                  "setns", "open_by_handle_at", "bpf", "perf_event_open", "io_uring_setup",
                  "io_uring_enter", "io_uring_register"):
        _number = _seccomp.seccomp_syscall_resolve_name(_name.encode())
        if _number >= 0 and _seccomp.seccomp_rule_add(_filter, 0x00050000 | errno.EPERM, _number, 0) != 0:
            raise RuntimeError("Cannot restrict syscall: " + _name)
    if _seccomp.seccomp_load(_filter) != 0: raise RuntimeError("Cannot install syscall filter")
finally:
    _seccomp.seccomp_release(_filter)
'''
