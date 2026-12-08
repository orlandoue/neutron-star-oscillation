"""Minimal executor for this repository's Makefile, for machines without GNU make (e.g. Windows).

It reads ``Makefile``, expands the simple variables it defines (``PY``, ``RUN``, ``EOS_MODELS``, exported
variables), resolves target dependencies in order, and runs each recipe line with ``bash -c`` (Git Bash on Windows),
stopping at the first failure, like make.  It logs every command with its wall time to ``--log``.

Usage:  python tools/run_make.py [--py PATH] [--log FILE] [--paper-cmd CMD] target [target ...]

Only the Makefile features used here are supported (``VAR = ...``, ``VAR ?= ...``, ``VAR := ...``,
``export VAR := ...``, ``.PHONY``, ``target: deps`` and tab-indented recipes, ``$(VAR)`` and ``$$``).
"""
import argparse, os, re, subprocess, sys, time


def parse(path):
    vars_, exports, rules, order = {}, set(), {}, []
    cur = None
    for raw in open(path, encoding='utf-8'):
        line = raw.rstrip('\n').rstrip('\r')
        if line.startswith('\t'):
            if cur is not None:
                rules[cur]['recipe'].append(line[1:])
            continue
        code = line.split('#', 1)[0].rstrip() if not line.startswith('\t') else line
        if not code.strip():
            continue
        m = re.match(r'^(export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(\?=|:=|=)\s*(.*)$', code)
        if m:
            name, op, val = m.group(2), m.group(3), m.group(4).strip()
            if op == '?=' and name in vars_:
                continue
            vars_[name] = val
            if m.group(1):
                exports.add(name)
            cur = None
            continue
        m = re.match(r'^([^:=\s][^:=]*?)\s*:(?!=)\s*(.*)$', code)
        if m:
            tgt, deps = m.group(1).strip(), m.group(2).split()
            cur = None if tgt == '.PHONY' else tgt
            if cur:
                rules[cur] = {'deps': deps, 'recipe': []}
                order.append(cur)
    return vars_, exports, rules, order


def expand(s, vars_, depth=0):
    if depth > 20:
        raise RuntimeError('recursive variable')
    def rep(m):
        return expand(vars_.get(m.group(1), ''), vars_, depth + 1)
    s = s.replace('$$', '\0')
    s = re.sub(r'\$\(([A-Za-z_][A-Za-z0-9_]*)\)', rep, s)
    return s.replace('\0', '$')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='+')
    ap.add_argument('--py', default=None, help='override PY')
    ap.add_argument('--log', default='make_run.log')
    ap.add_argument('--paper-cmd', default=None, help='replace the recipe of target "paper" (e.g. tectonic)')
    ap.add_argument('--resume-from', default=None,
                    help='skip recipe lines (in execution order) until the first one containing this text')
    ap.add_argument('--bash', default=None, help='bash executable (on Windows: Git Bash, not the WSL launcher)')
    a = ap.parse_args()
    if a.bash is None:
        a.bash = 'bash'
        if os.name == 'nt':  # the bash.exe in System32 launches WSL; prefer Git for Windows' bash
            import shutil
            cands = [os.path.join(d, 'bash.exe') for d in os.environ.get('PATH', '').split(os.pathsep)
                     if d and 'system32' not in d.lower() and 'windowsapps' not in d.lower()]
            git = shutil.which('git')
            if git:
                root = os.path.dirname(os.path.dirname(os.path.realpath(git)))
                cands += [os.path.join(root, 'usr', 'bin', 'bash.exe'), os.path.join(root, 'bin', 'bash.exe')]
            for c in cands:
                if os.path.exists(c):
                    a.bash = c
                    break
    vars_, exports, rules, _ = parse('Makefile')
    if a.py:
        vars_['PY'] = a.py
    if a.paper_cmd and 'paper' in rules:
        rules['paper']['recipe'] = [a.paper_cmd]
    env = dict(os.environ)
    for v in exports:
        env[v] = expand(vars_[v], vars_)
    done, log = set(), open(a.log, 'a', encoding='utf-8')
    resume = [a.resume_from]

    def say(msg):
        print(msg, flush=True)
        log.write(msg + '\n'); log.flush()

    def build(t):
        if t in done:
            return
        if t not in rules:
            raise SystemExit(f'no rule for target {t}')
        for d in rules[t]['deps']:
            build(d)
        say(f'=== target {t} ({time.strftime("%Y-%m-%d %H:%M:%S")})')
        for line in rules[t]['recipe']:
            cmd = expand(line, vars_).strip()
            if not cmd:
                continue
            if resume[0] is not None:
                if resume[0] not in cmd:
                    say(f'(skipped, resuming) {cmd}')
                    continue
                resume[0] = None
            t0 = time.time()
            say(f'$ {cmd}')
            r = subprocess.run([a.bash, '-c', cmd], env=env)
            say(f'  -> exit {r.returncode}, {time.time() - t0:.1f} s')
            if r.returncode != 0:
                say(f'FAILED in target {t}')
                sys.exit(r.returncode)
        done.add(t)

    say(f'bash: {a.bash}')
    T0 = time.time()
    for t in a.targets:
        build(t)
    say(f'ALL DONE in {(time.time() - T0) / 3600:.2f} h')


if __name__ == '__main__':
    main()
