"""Client for rime_server.py, which runs Vime's patched librime under WSL (or natively on Linux).

    rime = RimeClient(["wsl", "-e", "bash", "-lc", "cd ~/vimerime && python3 .../rime_server.py build/libvimerime.so RimeData"])
    states = rime.type("nihao")     # one snapshot per key, typed from empty
    rime.lookup("hao", limit=4)     # candidates of a spelling
"""
import json
import subprocess


class RimeClient:
    def __init__(self, command):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     encoding="utf-8", bufsize=1)
        self.cache = {}

    def _ask(self, request):
        self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("rime_server exited")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"rime_server: {reply['error']}")
        return reply

    def type(self, keys):
        return self._ask({"op": "type", "keys": keys})["states"]

    def lookup(self, spelling, limit=4):
        key = (spelling, limit)
        if key not in self.cache:
            self.cache[key] = self._ask({"op": "lookup", "spelling": spelling, "limit": limit})
        return self.cache[key]

    def lookups(self, spellings, limit=8):
        """lookup() of each spelling, in one round trip for those not cached."""
        need = [x for x in dict.fromkeys(spellings) if (x, limit) not in self.cache]
        if need:
            for x, r in zip(need, self._ask({"op": "lookups", "spellings": need, "limit": limit})["results"]):
                self.cache[(x, limit)] = r
        return [self.cache[(x, limit)] for x in spellings]

    def readings(self):
        return self._ask({"op": "readings"})["lines"]

    def close(self):
        try:
            self._ask({"op": "quit"})
        except (RuntimeError, OSError, ValueError):
            pass
        self.proc.wait(timeout=10)
