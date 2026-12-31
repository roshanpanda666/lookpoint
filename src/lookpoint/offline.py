"""Takes the network away from this process.

MediaPipe reports usage to play.googleapis.com and has no switch for it. A program that watches you
through a camera should not be able to send anything, so the kernel refuses it: every thread and every
child process gets "permission denied" for internet sockets. Local sockets (X11, D-Bus) still work.
"""
import ctypes
import os
import platform
import struct

# Machine: audit number, socket(), seccomp()
_MACHINES = {"x86_64": (0xC000003E, 41, 317), "aarch64": (0xC00000B7, 198, 277)}
_AF_INET, _AF_INET6, _EACCES = 2, 10, 13
_NO_NEW_PRIVS, _SET_FILTER, _ALL_THREADS = 38, 1, 1
_LOAD, _IF_EQUAL, _RETURN = 0x20, 0x15, 0x06  # BPF instructions
_ALLOW, _REFUSE = 0x7FFF0000, 0x00050000 | _EACCES


class _Program(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("code", ctypes.c_char_p)]


def block_network():
    """Cannot be undone. Raises if the kernel does not cooperate, so nothing runs unprotected."""
    if platform.machine() not in _MACHINES:
        raise RuntimeError(f"Lookpoint does not know how to block the network on {platform.machine()}.")
    audit, socket, seccomp = _MACHINES[platform.machine()]
    # Each step: instruction, steps to skip if equal, if not equal, value. Loads read the system call's
    # number (0), machine (4) and first argument (16).
    steps = [(_LOAD, 0, 0, 4), (_IF_EQUAL, 0, 6, audit),
             (_LOAD, 0, 0, 0), (_IF_EQUAL, 0, 4, socket),
             (_LOAD, 0, 0, 16), (_IF_EQUAL, 1, 0, _AF_INET), (_IF_EQUAL, 0, 1, _AF_INET6),
             (_RETURN, 0, 0, _REFUSE), (_RETURN, 0, 0, _ALLOW)]
    program = _Program(len(steps), b"".join(struct.pack("HBBI", *s) for s in steps))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_NO_NEW_PRIVS, 1, 0, 0, 0) or libc.syscall(seccomp, _SET_FILTER, _ALL_THREADS, ctypes.byref(program)):
        raise RuntimeError(f"Cannot block the network: {os.strerror(ctypes.get_errno())}")
