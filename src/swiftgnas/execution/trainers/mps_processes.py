from __future__ import annotations
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    start: int
    session: int


def identity(pid: int, *, include_zombie: bool = False) -> ProcessIdentity | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        fields = text[text.rindex(")") + 2 :].split()
        if fields[0] == "Z" and (not include_zombie):
            return None
        return ProcessIdentity(pid, int(fields[19]), int(fields[3]))
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(process: ProcessIdentity) -> bool:
    return identity(process.pid) == process


def session_members(owner: ProcessIdentity) -> set[ProcessIdentity]:
    leader = identity(owner.session)
    if leader is not None and leader != owner:
        return set()
    found = set()
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            item = identity(int(path.name))
            if item and item.session == owner.session and (item.start >= owner.start):
                found.add(item)
    return found


def private_process(process: ProcessIdentity, pipe: Path) -> bool:
    try:
        path = Path(f"/proc/{process.pid}")
        env = (path / "environ").read_bytes().split(b"\x00")
        return (
            alive(process)
            and path.stat().st_uid == os.getuid()
            and (os.fsencode(f"CUDA_MPS_PIPE_DIRECTORY={pipe}") in env)
        )
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False


def signal_owned(process: ProcessIdentity, sig: int) -> None:
    if alive(process):
        try:
            os.kill(process.pid, sig)
        except ProcessLookupError:
            pass


def check_clients(clients: Sequence[subprocess.Popen], *, ready: bool = False) -> bool:
    codes = [client.poll() for client in clients]
    if any((code is not None and (ready or code != 0) for code in codes)):
        raise RuntimeError(f"client exited {('before ready' if ready else 'with failure')}: {codes}")
    return all((code == 0 for code in codes))


class ProcessSupervisor:
    def __init__(self, root: Path, env: dict[str, str], *, cleanup_seconds: float = 60):
        self.root = root
        self.pipe = root / "p"
        self.env = dict(env, CUDA_MPS_PIPE_DIRECTORY=str(self.pipe), CUDA_MPS_LOG_DIRECTORY=str(root / "l"))
        self.cleanup_seconds = cleanup_seconds
        self.children: list[subprocess.Popen] = []
        self.sessions: set[ProcessIdentity] = set()
        self.servers: set[ProcessIdentity] = set()
        self.release_last: set[ProcessIdentity] = set()
        self.daemon: subprocess.Popen | None = None
        self.created = False
        self.closed = False
        self.start_ticks = int(time.monotonic() * os.sysconf("SC_CLK_TCK")) - 1

    def spawn(self, argv: Sequence[str], *, stdout, mps: bool = False, release_last: bool = False) -> subprocess.Popen:
        env = self.env.copy()
        if not mps:
            env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            env.pop("CUDA_MPS_LOG_DIRECTORY", None)
        child = subprocess.Popen(argv, env=env, stdout=stdout, stderr=subprocess.STDOUT, start_new_session=True)
        self.children.append(child)
        owner = identity(child.pid)
        if owner is not None:
            self.sessions.add(owner)
            if release_last:
                self.release_last.add(owner)
        return child

    def control(self, command: str, *, timeout: float = 2) -> str:
        result = subprocess.run(
            ["nvidia-cuda-mps-control"],
            input=command + "\n",
            env=self.env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        return result.stdout

    def start_mps(self, *, stdout, guard: Callable[[], None]) -> None:
        if self.daemon is not None or self.root.exists():
            raise RuntimeError("MPS directory/session must be fresh")
        if len(os.fsencode(str(self.pipe))) > 75:
            raise ValueError("MPS pipe path too long")
        self.root.mkdir(mode=448)
        self.created = True
        self.pipe.mkdir()
        (self.root / "l").mkdir()
        self.daemon = self.spawn(["nvidia-cuda-mps-control", "-f"], stdout=stdout, mps=True)
        end = time.monotonic() + 15
        while True:
            guard()
            if self.daemon.poll() is not None:
                raise RuntimeError("MPS daemon exited during startup")
            try:
                self.control("get_server_list")
                return
            except (subprocess.SubprocessError, OSError):
                if time.monotonic() >= end:
                    raise RuntimeError("MPS control pipe not ready") from None
                time.sleep(0.1)

    def discover_servers(self) -> set[ProcessIdentity]:
        if self.daemon is None:
            return set()
        if self.daemon.poll() is not None:
            raise RuntimeError("MPS daemon exited unexpectedly")
        listing = self.control("get_server_list").split()
        for token in listing:
            if not token.isdecimal():
                raise RuntimeError(f"invalid private server list: {listing}")
            proc = identity(int(token))
            if proc is not None:
                if not private_process(proc, self.pipe):
                    raise RuntimeError(f"unverified MPS server identity: {proc.pid}")
                self.servers.add(proc)
        return {p for p in self.servers if alive(p)}

    def owned(self) -> set[ProcessIdentity]:
        result = {p for p in self.servers if alive(p)}
        for owner in self.sessions:
            result.update(session_members(owner))
        if self.created:
            for path in Path("/proc").iterdir():
                if path.name.isdigit():
                    proc = identity(int(path.name))
                    if proc and proc.start >= self.start_ticks and private_process(proc, self.pipe):
                        result.add(proc)
        return result

    def allowed_gpu_pids(self) -> set[int]:
        self.discover_servers()
        allowed = {p.pid for p in self.owned()}
        for recorded in self.sessions | self.servers:
            current = identity(recorded.pid, include_zombie=True)
            if current is None or current == recorded:
                allowed.add(recorded.pid)
        return allowed

    def close(self) -> None:
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
        try:
            self._close()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)

    def _close(self) -> None:
        if self.closed:
            return
        end = time.monotonic() + self.cleanup_seconds
        if self.release_last:
            consumers = self.sessions - self.release_last
            if self.daemon is not None:
                consumers = {p for p in consumers if p.pid != self.daemon.pid}
            for sig, limit in ((signal.SIGTERM, 3), (signal.SIGKILL, 2)):
                for owner in consumers:
                    for proc in session_members(owner):
                        signal_owned(proc, sig)
                until = min(end, time.monotonic() + limit)
                while any((session_members(p) for p in consumers)) and time.monotonic() < until:
                    for child in self.children:
                        child.poll()
                    time.sleep(0.05)
            if any((session_members(p) for p in consumers)):
                raise RuntimeError("IPC consumers remain alive; retaining original input owner")
        if self.daemon is not None and self.daemon.poll() is None:
            try:
                self.discover_servers()
            except (RuntimeError, subprocess.SubprocessError, OSError):
                pass
        for child in self.children:
            if child is not self.daemon:
                owner = next((p for p in self.sessions if p.pid == child.pid), None)
                if owner:
                    for proc in session_members(owner):
                        signal_owned(proc, signal.SIGTERM)
        if self.daemon is not None and self.daemon.poll() is None:
            try:
                self.control("quit", timeout=min(2, self.cleanup_seconds))
            except (subprocess.SubprocessError, OSError):
                pass
        graceful = min(end, time.monotonic() + 3)
        while self.owned() and time.monotonic() < graceful:
            for child in self.children:
                child.poll()
            time.sleep(0.05)
        for proc in self.owned():
            signal_owned(proc, signal.SIGTERM)
        while self.owned() and time.monotonic() < min(end, graceful + 2):
            for child in self.children:
                child.poll()
            time.sleep(0.05)
        for proc in self.owned():
            signal_owned(proc, signal.SIGKILL)
        while self.owned() and time.monotonic() < end:
            for child in self.children:
                child.poll()
            time.sleep(0.05)
        if self.owned():
            raise RuntimeError("owned MPS/client processes remain after cleanup deadline; retaining pipe")
        for child in self.children:
            child.wait(timeout=max(0.01, end - time.monotonic()))
        if self.created:
            shutil.rmtree(self.root)
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
