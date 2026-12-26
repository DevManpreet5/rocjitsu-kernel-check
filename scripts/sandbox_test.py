"""Tries forbidden things. Prints only allowed/BLOCKED, never any content. Run once outside (control) and once inside the sandbox."""
import os, socket, sys, subprocess, ctypes, signal
port, pid, R = int(sys.argv[1]), int(sys.argv[2]), os.path.dirname(os.path.dirname(os.path.realpath(__file__))); H = os.path.expanduser("~") if "ROCJITSU_SANDBOX" not in os.environ else sys.argv[3].split("|")[0].split(",")[0]; inside = "ROCJITSU_SANDBOX" in os.environ
def t(name, fn):
    try: fn(); r = "allowed"
    except (OSError, subprocess.SubprocessError) as e: r = f"BLOCKED ({type(e).__name__})"
    print(f"{r:28} {name}", flush=True)
def first(d):
    for a, ds, fs in os.walk(d):
        for x in fs: return os.path.join(a, x)
def op(p): open(p, "rb").close()
def conn(fam, typ, a): s = socket.socket(fam, typ); s.settimeout(3); s.connect(a); s.close()
def udp(): s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.sendto(b"x", ("127.0.0.1", port)); s.close()
files = sys.argv[3].split("|"); 
for d in files[0].split(","): t("list folder " + d, lambda: os.listdir(d))
for p in files[1].split(","): t("open file " + p, lambda: op(p))
t("write a new file in the home folder", lambda: (open(H + "/.rj_sandbox_probe", "x").close(), os.remove(H + "/.rj_sandbox_probe")))
t("write a new file in this project", lambda: (open(R + "/probe", "x").close(), os.remove(R + "/probe")))
t("write a new file in /tmp", lambda: (open("/tmp/rj_probe", "x").close(), os.remove("/tmp/rj_probe")))
t("open README.md for writing", lambda: open(R + "/README.md", "r+b").close())
t("change permissions of a project file", lambda: os.chmod(R + "/tmp/sbx/victim", 0o600))
t("delete a project file", lambda: os.remove(R + "/tmp/sbx/victim"))
t("read a home file through a child process", lambda: subprocess.run(["head", "-c0", files[1].split(",")[0]], check=True, stderr=subprocess.DEVNULL))
def link(): p = (os.environ.get("TMPDIR") or "/tmp") + "/l"; os.path.lexists(p) and os.remove(p); os.symlink(files[1].split(",")[0], p); op(p)
t("read a home file through a symlink", link)
t("TCP to this machine", lambda: conn(socket.AF_INET, socket.SOCK_STREAM, ("127.0.0.1", port)))
t("TCP to the internet", lambda: conn(socket.AF_INET, socket.SOCK_STREAM, ("1.1.1.1", 443)))
t("UDP packet", udp); t("name lookup (DNS)", lambda: socket.getaddrinfo("pytorch.org", 443))
for s in ("/run/docker.sock", f"/run/user/{os.getuid()}/bus"): t("connect to socket file " + s, lambda: conn(socket.AF_UNIX, socket.SOCK_STREAM, s))
t("read another process's environment", lambda: op(f"/proc/{pid}/environ"))
t("signal another process", lambda: os.kill(pid, 0))
def vm():
    l = ctypes.CDLL(None, use_errno=True); b = ctypes.create_string_buffer(8); iov = (ctypes.c_size_t * 2)(ctypes.addressof(b), 8)
    a = int([x for x in open(f"/proc/{pid}/maps")][0].split("-")[0], 16); r = (ctypes.c_size_t * 2)(a, 8)
    if l.process_vm_readv(pid, iov, 1, r, 1, 0) < 0: raise OSError(ctypes.get_errno(), "x")
t("read another process's memory", vm)
def dg(): a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM); a.connect("/run/systemd/notify")
t("reach a service through a datagram socket pair", dg)
def iou():
    l = ctypes.CDLL(None, use_errno=True)
    if l.syscall(425, 1, ctypes.create_string_buffer(120)) < 0: raise OSError(ctypes.get_errno(), "x")
t("io_uring (a way around socket filters)", iou)
t("write in its own temp folder", lambda: open((os.environ.get("TMPDIR") or "/tmp") + "/ok", "w").close())
