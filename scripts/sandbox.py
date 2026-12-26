"""sandbox.py TMPDIR cmd... : run cmd with Landlock + seccomp, no root needed. Reads: system libraries and the listed project folders.
Writes: only TMPDIR. No network, no socket files, no signals to or tracing of outside processes, no permission changes. Clean environment."""
import ctypes, os, struct, sys, resource
R = os.path.realpath(os.environ.get("KC_ROOT") or os.path.dirname(os.path.dirname(os.path.realpath(__file__)))); assert R.count("/") >= 2, "KC_ROOT must be a project folder"; tmp = os.path.realpath(sys.argv[1]); cmd = sys.argv[2:]
assert tmp.startswith(R + "/tmp/sbx/") and os.path.isdir(tmp)
libc = ctypes.CDLL(None, use_errno=True); sc = libc.syscall; sc.restype = ctypes.c_long
def ck(r, what):
    if r < 0: sys.exit(f"SANDBOX FAILED at {what}: {os.strerror(ctypes.get_errno())}")      # never run the command without it
    return r
abi = ck(sc(444, None, 0, 1), "landlock version"); assert abi >= 6, f"Landlock ABI {abi} is too old"
FS = (1 << 16) - 1; RD = 1 << 2 | 1 << 3; EX = 1; W = FS & ~(1 << 6 | 1 << 11 | 1 << 9 | 1 << 15)     # W: all but device nodes, sockets, device ioctl
attr = struct.pack("QQQ", FS, 3, 3); fd = ck(sc(444, attr, len(attr), 0), "create ruleset")            # 3 = TCP bind+connect; 3 = abstract sockets+signals
def allow(p, acc):
    if not os.path.exists(p): return
    if not os.path.isdir(p): acc &= EX | 1 << 1 | 1 << 2 | 1 << 14 | 1 << 15
    f = os.open(p, os.O_PATH | os.O_CLOEXEC); ck(sc(445, fd, 1, struct.pack("=Qi", acc, f), 0), "rule " + p); os.close(f)
for p in ("/usr", "/lib", "/lib64", "/bin", R + "/venv", R + "/tritons", os.path.dirname(os.path.dirname(os.path.realpath(R + "/venv/bin/python")))): allow(p, RD | EX)
for p in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/localtime", "/etc/passwd", "/etc/nsswitch.conf", "/proc", "/sys", R + "/configs", "/dev/urandom", "/dev/random", "/dev/zero"): allow(p, RD)
for p in filter(None, os.environ.get("SBX_READ", "").split(":")): assert os.path.realpath(p).startswith(R + "/"); allow(p, RD)      # extra read-only project folders
for p in filter(None, os.environ.get("KC_EXEC", "").split(":")): assert os.path.realpath(p).startswith(R + "/") or os.path.realpath(p).startswith(("/opt/", "/usr/")); allow(p, RD | EX)      # Python and ROCm of another installation
allow("/dev/null", RD | 2); allow(tmp, W)
# seccomp: calls that Landlock does not cover -> "operation not permitted"
DENY = [101, 425, 426, 427, 298, 321, 323, 248, 249, 250, 165, 166, 272, 308, 438, 304, 303, 90, 91, 268, 452, 92, 93, 94, 260, 132, 235, 261, 280, 188, 189, 190, 197, 198, 199, 155, 161, 428, 429, 430, 431, 432, 433, 442]
# ptrace io_uring* perf bpf userfaultfd keys mount umount unshare setns pidfd_getfd *handle* chmod* chown* utime* xattr* pivot_root chroot newmount
f = [(0x20, 0, 0, 4), (0x15, 1, 0, 0xC000003E), (0x06, 0, 0, 0x80000000), (0x20, 0, 0, 0), (0x35, 0, 1, 0x40000000), (0x06, 0, 0, 0x50001)]
for n in DENY: f += [(0x15, 0, 1, n), (0x06, 0, 0, 0x50001)]
# socket(): only AF_UNIX + SEQPACKET (the emulator's own processes use it; Landlock keeps abstract names inside the sandbox). Docker, D-Bus, ssh-agent
# and X11 use other types, so they cannot be reached. socketpair(): only already connected AF_UNIX pairs (STREAM, SEQPACKET).
for nr, types in ((41, (5,)), (53, (1, 5))):
    k = len(types); f += [(0x15, 0, 6 + k, nr), (0x20, 0, 0, 16), (0x15, 0, 2 + k, 1), (0x20, 0, 0, 24), (0x54, 0, 0, 0xF)]
    f += [(0x15, k - i, 0, x) for i, x in enumerate(types)] + [(0x06, 0, 0, 0x50001), (0x06, 0, 0, 0x7FFF0000)]
f.append((0x06, 0, 0, 0x7FFF0000)); prog = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *x) for x in f))
fprog = ctypes.create_string_buffer(struct.pack("HxxxxxxQ", len(f), ctypes.addressof(prog)))
ck(libc.prctl(38, 1, 0, 0, 0), "no_new_privs"); ck(sc(446, fd, 0), "landlock"); ck(libc.prctl(22, 2, fprog, 0, 0), "seccomp")
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 31, 1 << 31)); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
keep = {k: v for k, v in os.environ.items() if k.startswith(("TRITON_", "VMOE_", "GNO_", "AITER_", "LDS", "KC_")) and k != "TRITON_CACHE_DIR" or k in ("CAP", "PYTHONPATH", "TV", "PATH", "LANG", "OMP_NUM_THREADS", "LD_LIBRARY_PATH", "HIP_PATH", "ROCM_PATH", "ROCM_CORE", "ROCM_DEVEL", "VIRTUAL_ENV")}
os.makedirs(tmp + '/run', mode=0o700, exist_ok=True)
keep.update(HOME=tmp, TMPDIR=tmp, XDG_CACHE_HOME=tmp, TRITON_CACHE_DIR=tmp + "/triton", ROCJITSU_RUNTIME_DIR=tmp + "/run", PYTHONDONTWRITEBYTECODE="1", ROCJITSU_SANDBOX="landlock+seccomp")
n = os.open("/dev/null", os.O_RDONLY); os.dup2(n, 0); os.closerange(3, 65536); os.chdir(tmp); os.execvpe(cmd[0], cmd, keep)
