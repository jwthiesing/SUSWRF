"""Prototype CUDA -> Metal translator for ArWen's kernels: text in, MSL out, for one kernel of a module at a time.
Works on the preprocessed source: only functions the kernel reaches are kept; helper functions become templates on their
pointer/reference parameters, so Metal deduces each call's address spaces; kernel arguments become one struct of GPU addresses."""
import math, os, re, struct, subprocess, pathlib
# "none": no call is left in a kernel.  "ref" (helpers that write through a reference or a pointer) and "all" keep calls, and with them a kernel's results
# go wrong now and then while other programs use the GPU (ysu_column, docs/METAL.md): for experiments only
NOINLINE = os.environ.get("CC_NOINLINE", "none")
HERE = pathlib.Path(__file__).parent
PRE = "#define __CUDACC__ 1\n#define __CUDACC_RTC__ 1\n#define __CUDA_ARCH__ 860\n"
RESERVED = "half thread device constant kernel vertex fragment sample access texture sampler threadgroup thread_scope constexpr_ quad patch bfloat ushort uchar visible intersection mesh object ray_data".split()
QUAL = r"(?:__device__|__host__|__forceinline__|__noinline__|inline|static|extern|__launch_bounds__\s*\([^)]*\)|\"C\")"
ASM = re.compile(r'(?:__)?asm(?:__)?\s*(?:volatile\s*)?\(\s*"(add|sub|mul|div)\.rn\.f(32|64)\s+%0\s*,\s*%1\s*,\s*%2\s*;"\s*'
                 r':\s*"=[fd]"\s*\(\s*(\w+)\s*\)\s*:\s*"[fd]"\s*\(\s*([^()]+?)\s*\)\s*,\s*"[fd]"\s*\(\s*([^()]+?)\s*\)\s*\)')   # as cpu/kernels.py
_TESTS = dict(eq="{0} == {1}", ne="({0} < {1} || {0} > {1})", lt="{0} < {1}", le="{0} <= {1}", gt="{0} > {1}", ge="{0} >= {1}")      # (each false beside a NaN)
ASM_TEST = re.compile(r'(?:__)?asm(?:__)?\s*\(\s*"\{ \.reg \.pred (%*\w+); setp\.(eq|ne|lt|le|gt|ge)\.f32 \1,\s*%1,\s*%2; selp\.u32 %0,\s*1,\s*0,\s*(?:"\s*")?\1; \}"\s*'
                       r':\s*"=r"\s*\(\s*(\w+)\s*\)\s*:\s*"f"\s*\(\s*(\w+)\s*\)\s*,\s*"f"\s*\(\s*(\w+)\s*\)\s*\)')
class Untranslatable(Exception): pass

def preprocess(code, options):
    fl, it = [], iter(options)
    for o in it:
        if o in ("-D", "-I"): fl.append(o + next(it))
        elif o.startswith(("-D", "-I")): fl.append(o)
        elif o.startswith(("--define-macro=", "--include-path=")): fl.append(("-D" if "define" in o else "-I") + o.split("=", 1)[1])
    r = subprocess.run(["/usr/bin/clang++", "-std=c++17", "-E", "-P", "-x", "c++", "-undef", "-nostdinc", "-nostdinc++", "-w", *fl, "-"], input=PRE + code, capture_output=True, text=True)
    if r.returncode: raise Untranslatable("preprocess: " + r.stderr[:500])
    return r.stdout

def match(s, i, a="(", b=")"):
    d = 0; n = len(s)
    while i < n:
        c = s[i]
        if c in "\"'":
            j = i + 1
            while s[j] != c: j += 2 if s[j] == "\\" else 1
            i = j
        elif c == a: d += 1
        elif c == b:
            d -= 1
            if d == 0: return i
        i += 1
    raise Untranslatable("unbalanced")

def _split(s, sep=","):
    out, d, cur = [], 0, ""
    for ch in s:
        if ch in "([{": d += 1
        elif ch in ")]}": d -= 1
        if ch == sep and d == 0: out.append(cur); cur = ""
        else: cur += ch
    return out + ([cur] if cur.strip() else [])

_TA = re.compile(r"(?<=\w)<\s*(?:\w+(?:\s*,\s*\w+)+)\s*>(?=\s*[&\w])")
def split(s, *a):
    """_split, with the commas of Name<A, B> kept"""
    return [x.replace("\x01", ",") for x in _split(_TA.sub(lambda m: m.group().replace(",", "\x01"), s), *a)]

def items(s):
    """top-level items: (kind, text) in order; extern "C" { } blocks and namespaces are opened."""
    s = re.sub(r'^\s*#.*$', "", s, flags=re.M); i, n = 0, len(s)
    while i < n:
        while i < n and s[i] in " \t\r\n;": i += 1
        if i >= n: break
        j = i
        while j < n and s[j] not in ";{":
            if s[j] == "(": j = match(s, j)
            elif s[j] in "\"": j = s.index('"', j + 1)
            j += 1
        if j >= n: break
        if s[j] == ";": yield s[i:j + 1]; i = j + 1; continue
        head = s[i:j]; e = match(s, j, "{", "}")
        if re.fullmatch(r'\s*(extern\s*"C"|namespace\s*\w*)\s*', head): yield from items(s[j + 1:e]); i = e + 1; continue
        if re.search(r"\)\s*(const|noexcept)?\s*$", head) and "=" not in re.sub(r"\(.*\)|^\s*template\s*<(?:[^{}()<>]|<[^{}()<>]*>)*>", "", head, flags=re.S): yield s[i:e + 1]; i = e + 1; continue
        k = s.index(";", e); yield s[i:k + 1]; i = k + 1

FN = re.compile(r"^(?P<tpl>\s*template\s*<(?:[^{}<>]|<[^{}<>]*>)*>)?(?P<ret>[^()]*?)\b(?P<name>\w+)\s*$", re.S)
def func(text):
    """(template, return type, name, params, body or None) of a function item, else None"""
    d = 0
    p = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", text); b = p.find("{"); head = p[:b] if b >= 0 else p.rstrip("; \n")
    head = head.rstrip()
    if not head.endswith(")") : return None
    i = len(head) - 1
    while i >= 0:
        if head[i] == ")": d += 1
        elif head[i] == "(":
            d -= 1
            if d == 0: break
        i -= 1
    m = FN.match(head[:i])
    if not m or "=" in m["ret"] or re.search(r"\b(typedef|using|struct\s*$)", m["ret"]) or not m["ret"].strip(): return None
    return m["tpl"] or "", m["ret"], m["name"], head[i + 1:-1], p[b:] if b >= 0 else None

def unary_end(s, i):
    """index after the unary expression starting at i"""
    n = len(s)
    while i < n and s[i] in " \n\t&*-!~+": i += 1
    if s[i] == "(":
        e = match(s, i); inner = s[i + 1:e]
        i = e + 1
        if re.fullmatch(r"\s*(const\s+)?(unsigned\s+)?\w+(\s*const)?\s*\**\s*", inner) and re.match(r"\s*[\w(&]", s[i:]) and re.search(r"\*|\b(size_t|int|long|ulong|unsigned|char)\b", inner): return unary_end(s, i)
    else:
        m = re.match(r"[\w.]+", s[i:]); i += m.end() if m else 0
    while i < n:
        m = re.match(r"\s*(\(|\[|\.\s*\w+|->\s*\w+)", s[i:])
        if not m: break
        g = m.group(1)
        if g in "([": st = i + m.end() - 1; i = match(s, st, g, ")" if g == "(" else "]") + 1
        else: i += m.end()
    return i

NUMBER = re.compile(r"(?:0[xX][0-9a-fA-F.]+[pP][-+]?\d+[fF]?|(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?[fF]?)(?![\w.])")
def operand(s, i, types):
    """index after the operand a division at i is by: signs, casts, then a number, a name or a parenthesis with what follows it"""
    n = len(s)
    while i < n and s[i] in " \n\t&*-!~+": i += 1
    if (m := NUMBER.match(s, i)): return m.end()
    if i < n and s[i] == "(":
        e = match(s, i); inner = re.sub(r"\b(const|volatile|device|thread|threadgroup|constant)\b|[\s*]", " ", s[i + 1:e]).split()
        i = e + 1
        if len(inner) == 1 and inner[0] in types and re.match(r"\s*[\w(.]", s[i:]): return operand(s, i, types)
    elif (m := re.compile(r"\w+(?:\s*<[\w\s,]*>(?=\s*\())?").match(s, i)): i = m.end()
    while (m := re.compile(r"\s*(\(|\[|\.\s*[A-Za-z_]\w*|->\s*\w+)").match(s, i)):
        g = m.group(1)
        i = match(s, m.end() - 1, g, ")" if g == "(" else "]") + 1 if g in "([" else m.end()
    return i

def divisions(b, types):
    """x / y with y handed to shim.metal's cc_den: binary32 divisions through a reciprocal and one correction, a third of the cost of Apple's
    precise ones and the same bits; by a number, with its reciprocal worked out here.  Other types come out of cc_den as they went in."""
    pos = 0; call = re.compile(r"\b(?:__fdiv_rn|__fdividef)\s*\(")
    while (m := call.search(b, pos)):
        e = match(b, m.end() - 1); a = split(b[m.end():e]); pos = m.start()
        if len(a) != 2: pos = m.end(); continue
        y = a[1].strip(); b = b[:pos] + f"((float)({a[0]}) / " + (y if NUMBER.fullmatch(y) and y[-1] in "fF" else f"((float)({y}))") + ")" + b[e + 1:]
    pos = 0
    while (m := re.compile(r"/(=?)\s*").search(b, pos)):
        i = pos = m.end(); start = max(b.rfind(";", 0, m.start()), b.rfind("{", 0, m.start()), b.rfind("}", 0, m.start())) + 1
        if re.search(r"\b(constant|constexpr|static_assert|enum)\b", b[start:m.start()]): continue      # (worked out by the compiler)
        e = i
        if m.group(1):
            d = 0
            while d or b[e] not in ";,)": d += (b[e] in "([{") - (b[e] in ")]}"); e += 1
        else: e = operand(b, i, types)
        y = b[i:e].strip()
        if NUMBER.fullmatch(y):
            v = 0.0 if y[-1] not in "fF" else float.fromhex(y[:-1]) if y[1:2] in "xX" else float(y[:-1])      # (without an f: a double, or C's)
            if NUMBER.fullmatch(re.split(r"[^\w.]", b[start:m.start()].rstrip())[-1]) or not v or math.frexp(v)[0] == 0.5: continue
            b = b[:i] + f"cc_num({y}, 1.0f / {y})" + b[e:]; pos = i + 7
        elif y and not re.fullmatch(r"\d+[uUlL]*", y): b = b[:i] + f"cc_den({y})" + b[e:]; pos = i + 7
    return b

class Ty(str):
    """a value argument's type name, with the alignment its definition gives it"""
    def __new__(c, s, align): o = str.__new__(c, s); o.align = align; return o
def narrow(t):
    """size_t as int in every local, parameter and cast (an index has under 2^31 elements, and a kernel compares one only with another).  Left:
    what has a layout (structs, the arguments) or an address (size_t*), and a typedef such a place uses."""
    keep = [m.span() for m in re.finditer(r"\bstruct\s+\w+\s*\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", t)]
    laid = " ".join(t[a:b] for a, b in keep)
    if re.search(r"\bsize_t\b", re.sub(r"struct cc_args \{[^}]*\}", "", laid)): return t      # (a struct's member would be given an int in braces)
    def one(m):
        if any(a <= m.start() < b for a, b in keep) or re.match(r"\s*(?:const\s*)?[*&]", t[m.end():]): return m.group()
        d = re.match(r"\s+(\w+)\s*;", t[m.end():]) if t[:m.start()].rstrip().endswith("typedef") else None
        return m.group() if d and (re.search(rf"\b{d.group(1)}\b", laid) or re.search(rf"\b{d.group(1)}\s*(?:const\s*)?[*&]", t)) else "int"
    return re.sub(r"\bsize_t\b", one, t)
def cheaper(t, sync):
    """The same whole numbers from what Apple GPUs do fast: no 64-bit products in an index (an array has under 2^31 elements), no division
    to wrap an index that is inside, none to take a thread's position apart and put it together again, no 64-bit locals to index with."""
    def close(i):                                             # the parenthesis at i's partner
        d = 0
        for j in range(i, len(t)):
            d += (t[j] == "(") - (t[j] == ")")
            if not d: return j
        return -1
    at = 0
    while (m := re.compile(r"\(\(\(").search(t, at)):           # (((E) % (N)) + (N)) % (N)
        at = i = m.start(); at += 1
        e = close(i + 2)
        if e < 0 or not (q := re.compile(r" % \(").match(t, e + 1)): continue
        f = close(q.end() - 1); w = t[q.end() - 1:f + 1]
        if t[f + 1:].startswith(f") + {w}) % {w}"): t = t[:i] + f"cc_wrap({t[i + 3:e]}, {w})" + t[f + 1 + len(f") + {w}) % {w}"):]
    for m in reversed(list(re.finditer(r"\(size_t\)(?=\()", t))):
        if re.match(r"\s*\*(?!\s*\(size_t\))", t[close(m.end()) + 1:]): t = t[:m.start()] + "(int)" + t[m.end():]
    t = re.sub(r"\(size_t\)(?=[A-Za-z_][\w.]*\s*\*\s*[A-Za-z_(])", "(int)", t)
    t = narrow(t)
    if not sync:
        i = t.rfind("\nkernel void ") + 1                      # (a helper is handed threadIdx and the rest, not cc_g)
        t = t[:i] + re.sub(r"\bblockIdx\.([xyz]) \* blockDim\.\1 \+ threadIdx\.\1\b", r"cc_g.\1", t[i:])
    return t


def _after(b, i):
    """The end of the statement whose text goes on at i, behind a block or a jump: its else branches, the while of a do."""
    while (m := re.match(r"\s*else\b\s*(?:if\s*(?=\())?", b[i:])):
        i += m.end()
        if b[i] == "(": i = match(b, i) + 1; i += len(b[i:]) - len(b[i:].lstrip())
        i = (match(b, i, "{", "}") if b[i] == "{" else b.index(";", i)) + 1
    m = re.match(r"\s*while\s*\(", b[i:])
    return i, m
def jumps(b):
    """Every goto forward to a label of a block around it: a flag, a break out of each loop on the way, and what lies between only where the flag is unset."""
    n = 0; DECL = re.compile(r"\s*(?!return\b|goto\b|else\b|break\b|continue\b)(?:const\s+)?[A-Za-z_]\w*[\s*]+[A-Za-z_]\w*\s*(?:=(?!=)|;|\[|,)")
    while (g := re.search(r"\bgoto\s+(\w+)\s*;", b)):
        name = g.group(1); no = Untranslatable(f"goto {name}"); label = re.search(rf"(?<=[;}}])\s*\b{name}\s*:(?!:)", b)
        if not label or label.start() < g.start() or len(re.findall(rf"(?<=[;}}])\s*{name}\s*:(?!:)", b)) != 1: raise no
        n += 1; v = f"cc_go{n}"; new = f"{{ {v} = true; }}"; b = b[:g.start()] + new + b[g.end():]
        at, first = g.start(), g.start() + len(new)
        while True:
            depth, i = 0, at - 1                                  # the brace that opens the block the statement at `at` is in
            while i >= 0 and (b[i] != "{" or depth): depth += (b[i] == "}") - (b[i] == "{"); i -= 1
            if i < 0: raise no
            j = at - 1; par = 0                                   # the head of this statement: if (...), else, for (...), up to the one before
            while j > i and (par or b[j] not in ";{}"): par += (b[j] == ")") - (b[j] == "("); j -= 1
            head = b[j + 1:at]; loop = re.search(r"\b(for|while|do)\b", head)
            if re.search(r"\bswitch\b", head) or len(re.findall(r"\b(?:for|while|do)\b", head)) > 1 or (loop and re.search(r"\b(if|else)\b", head)): raise no
            end, do = _after(b, first)
            if do:
                if not re.match(r"\s*(?:\w+\s*:\s*)*do\s*$", head): do = None
                else: end = match(b, end + do.end() - 1) + 2
            close = match(b, i, "{", "}"); start = j + 1; k = re.search(rf"(?<=[;}}])\s*\b{name}\s*:(?!:)", b)
            here = i < k.start() < close and b.count("{", i + 1, k.start()) == b.count("}", i + 1, k.start())
            if here:
                mid, parts, pos = b[end:k.start()], [], 0         # (other labels in between stay where they are)
                for l in re.finditer(r"(?:(?<=[;}])|^)\s*[A-Za-z_]\w*\s*:(?!:)", mid):
                    if mid.count("{", 0, l.start()) == mid.count("}", 0, l.start()): parts += [(mid[pos:l.start()], l.group())]; pos = l.end()
                parts += [(mid[pos:], "")]; new = ""
                for x, l in parts:
                    d = 0; top = ""
                    for c in x:
                        d += c == "{"; top += c if not d else (";" if c == "}" and d == 1 else ""); d -= c == "}"
                    if any(DECL.match(y + ";") for y in _split(top, ";")): raise no
                    new += (f" if (!{v}) {{{x}}}" if x.strip() else "") + l
                more = re.search(rf"\bgoto\s+{name}\b", b)
                b = b[:i + 1] + f" bool {v} = false;" + b[i + 1:end] + new + (k.group() if more else "") + b[k.end():]
                break
            body = re.search(r"(?:\b(?:for|while)\s*\((?:[^()]|\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))*\)|\bdo)\s*$", b[max(0, i - 2000):i])
            if re.search(r"\bswitch\s*\([^{}]*\)\s*$", b[max(0, i - 2000):i]): raise no
            if body: b = b[:end] + f" if ({v}) break; " + b[end:]
            elif b[end:close].strip(): b = b[:end] + f" if (!{v}) {{" + b[end:close] + "}" + b[close:]
            at, first = i, match(b, i, "{", "}") + 1
    return re.sub(r"(?<=[;{}])(\s*)(?!default\b)[A-Za-z_]\w*\s*:(?!:)", r"\1", b)
class Module:
    def __init__(self, code, options=()):
        s = preprocess(code, options)
        s = ASM.sub(lambda m: f"{m.group(3)} = ({m.group(4)}) {dict(add='+', sub='-', mul='*', div='/')[m.group(1)]} ({m.group(5)})", s)
        s = ASM_TEST.sub(lambda m: f"{m.group(3)} = {_TESTS[m.group(2)].format(m.group(4), m.group(5))} ? 1u : 0u", s)
        self.raw = s
        s = re.sub(r"\b(" + "|".join(RESERVED) + r")\b", r"\1_v", s)
        s = re.sub(r"\bunsigned\s+long\s+long(\s+int)?\b|\blong\s+long\s+unsigned(\s+int)?\b|\bunsigned\s+long\b", "ulong", s)
        s = re.sub(r"\blong\s+long(\s+int)?\b", "long", s); s = re.sub(r"\bsigned\s+char\b", "char", s); s = re.sub(r"\bunsigned\s+int\b", "uint", s)
        s = re.sub(r"\bunsigned\s+(char|short)\b", r"u\1", s); s = re.sub(r"\bunsigned\b", "uint", s)
        s = re.sub(r"\b__grid_constant__\b|\b__restrict__\b|\b__restrict\b|\brestrict\b|\b__align__\s*\(\s*\d+\s*\)", "", s)
        s = re.sub(r"\b(\d+)(?:ull|llu|ULL|LLU)\b", r"\1ul", s); s = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)(?:ll|LL)\b", r"\1l", s); s = re.sub(r"\b(0[xX][0-9a-fA-F]+)(?:ull|ULL)\b", r"\1ul", s)
        s = re.sub(r"\bconst\s+(\w+)\s*\*\s*const\s*\*", r"cc_pp_\1 ", s)          # a table of addresses in device memory
        s = re.sub(r"\bnullptr\b", "0", s); s = re.sub(r"\bif\s+constexpr\b", "if constexpr", s)
        s = re.sub(r"\bstatic_cast\s*<([^<>]*)>\s*\(", r"(\1)(", s); s = re.sub(r"\breinterpret_cast\s*<([^<>]*)>\s*\(", r"(\1)(", s); s = re.sub(r"\bstd::", "", s); s = re.sub(r"\b__syncthreads_(or|and|count)\s*\(", r"__syncthreads_\1(cc_tgr, ", s)
        s = re.sub(r"(\b\w+\s*<[^<>{};]*>)\s*\{\s*\}(?=\s*[,)])", r"\1()", s)
        self.soft = bool(re.search(r"\bdouble\b", s))           # binary64 left in the text: soft64.metal's word, and its literals as bits
        if self.soft:
            lit = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")
            s = lit.sub(lambda m: f"cc_f64({struct.unpack('<Q', struct.pack('<d', float(m.group(1))))[0]:#x}ul, true)", s); s = re.sub(r"\bdouble\b", "cc_f64", s)
            s = re.sub(r"\b__d(add|sub|mul|div)_rn\s*\(", r"cc_d\1(", s)
        self.items = []; self.types = {"float", "cc_f64", "int", "uint", "bool", "char", "uchar", "short", "ushort", "long", "ulong", "size_t", "double", "void", "float2", "float4", "int2", "uint2", "uint3", "uint4", "int4", "float3", "auto", "cc_pp_float", "cc_pp_real", "cc_pp_int"}
        for t in items(s):
            for m in re.finditer(r"\bstruct\s+(\w+)", t): self.types.add(m.group(1))
            m = re.match(r"\s*typedef\b(?:[^{};]*\{[^{}]*\})?[^;{}]*?(\w+)\s*;", t, re.S) or re.match(r"\s*using\s+(\w+)\s*=", t)
            if m: self.types.add(m.group(1))
            f = func(t)
            for x in split(f[0][f[0].index("<") + 1:f[0].rindex(">")]) if f and f[0] else ():
                if re.match(r"\s*(typename|class)\s", x): self.types.add(x.split()[-1])
            self.items.append((f, t))
        self.fns = {}
        for f, t in self.items:
            if f and f[4]: self.fns.setdefault(f[2], []).append(f)
        # module variables a kernel writes (__device__ T name = init;): kept in device memory, reached through the last word of the arguments
        self.mutable = []; bodies = " ".join(f[4] for f, t in self.items if f and f[4])
        for f, t in self.items:
            m = None if f else re.fullmatch(r"\s*(?:static\s+|extern\s+)?__device__\s+(?!const)((?:\w+\s+)*?\w+)\s+(\w+)\s*(?:\[\s*(\d+)\s*\])?\s*(?:=\s*(.*?))?\s*;\s*", t, re.S)
            if m and re.search(rf"\b{m.group(2)}\s*(?:\[[^\]]*\]\s*)?(?:=(?!=)|[-+*/|&^]=|\+\+|--)", bodies): self.mutable.append((m.group(1), m.group(2), int(m.group(3) or 0), m.group(4)))
        self.kernels = [f[2] for f, t in self.items if f and f[4] and "__global__" in f[1]]
    def reach(self, k):
        seen, todo = set(), [k]
        while todo:
            x = todo.pop()
            if x in seen: continue
            seen.add(x)
            for f in self.fns.get(x, ()):
                todo += [w for w in set(re.findall(r"\b\w+\b", f[4])) if w in self.fns and w not in seen]
        return seen
    def align(self, ty):
        """alignment of a value argument: a struct's is its widest member's"""
        ty = re.sub(r"\b(const|struct|volatile)\b", "", ty).strip(); known = dict(cc_f64=8, gpuwm_w64=8, char=1, uchar=1, bool=1, short=2, ushort=2, int=4, uint=4, float=4, long=8, ulong=8, size_t=8, float2=8, int2=8, uint2=8, float3=16, uint3=16, float4=16, int4=16, uint4=16)
        if ty in known: return known[ty]
        if "*" in ty or ty.startswith("cc_pp_"): return 8
        for f, t in self.items:
            m = None if f else re.search(rf"\bstruct\s+{re.escape(ty)}\s*(\{{.*\}})", t, re.S) or re.match(rf"\s*typedef\s+struct\b[^{{;]*(\{{.*\}})\s*{re.escape(ty)}\s*;", t, re.S)
            if m: return max((8 if "*" in x or "cc_pp_" in x else self.align(next(w for w in re.findall(r"\w+", x) if w not in ("const", "struct", "volatile")))) for x in m.group(1).strip("{} \n").split(";") if x.strip())
            m = None if f else re.match(rf"\s*typedef\s+([\w\s]+?)\s+{re.escape(ty)}\s*;|\s*using\s+{re.escape(ty)}\s*=\s*([\w\s]+);", t)
            if m: return self.align(m.group(1) or m.group(2))
        raise ValueError(f"alignment of {ty} unknown")
    def plain(self, ty):
        """what a name stands for that the text gives a plain type (using RateIndex = long long): its size is what a launch wants to know"""
        for f, t in self.items:
            m = None if f else re.match(rf"\s*typedef\s+(\w+)\s+{re.escape(ty)}\s*;|\s*using\s+{re.escape(ty)}\s*=\s*(\w+)\s*;", t)
            if m: return self.plain(m.group(1) or m.group(2))
        return ty
    # ---- pieces
    def param(self, p):
        p = " ".join(p.split("=")[0].split()); pa = re.match(r"(.*?)\(\s*\*\s*(?:const\s+)?(\w+)\s*\)\s*((?:\[[^\]]*\]\s*)+)$", p)
        if pa: return "ptr", pa.group(2), f"{pa.group(1).strip()} (*){pa.group(3)}"          # T (*name)[N]: a pointer to rows
        m = re.search(r"(\w+)\s*((?:\[[^\]]*\]\s*)*)$", p)
        kind = "arrref" if re.search(r"\(\s*&", p) else "ptr" if "*" in p or m.group(2).strip() else "ref" if "&" in p else "val"
        name = re.search(r"&\s*(\w+)\s*\)", p).group(1) if kind == "arrref" else m.group(1)
        return kind, name, p[:m.start(1)].strip() if kind != "arrref" else p
    def body(self, b):
        T = r"(?:(?:const|volatile|struct)\s+)*(?:" + "|".join(sorted(self.types, key=len, reverse=True)) + r")\b(?:\s+const)?"
        # file-like constants inside functions
        b = re.sub(r"\bstatic\s+(?:const|constexpr)\b(?:\s+const\b)?|\bstatic\s+__constant__\s+(?:const\b)?|\b__constant__\b(?:\s+const\b)?|\bconstexpr\s+static\b", "constant", b)
        b = re.sub(r"\bstatic\b", "constant", b) if "constant" not in b else b
        b = re.sub(r"(?<!if )\bconstexpr\b", "const", b)
        # an array of pointers: at the thread's own variables ({&a, &b}) or arrays ({a, b}), or at device memory
        def own(x):
            x = [w.strip() for w in split(x or "")]
            return bool(x) and all(re.fullmatch(r"\w+", w) and re.search(rf"(?<=[;{{}}])\s*{T}\s+\w[^;]*;", b) and re.search(rf"(?:{T}\s|,)\s*{w}\s*\[[^\]]*\]\s*(?:=(?!=)|,|;)", b) for w in x)
        b = re.sub(r"(?<=[;{}])(\s*)((?:const\s+)?" + T + r")\s*\*\s*(const\s+)?(\w+\s*\[[^\[\]]*\]\s*(?:=\s*\{([^{}]*)\}\s*)?;)",
                   lambda m: f"{m.group(1)}{'thread' if re.match(r'\s*&', m.group(5) or '') or own(m.group(5)) else 'device'} {m.group(2)}* {m.group(3) or ''}{m.group(4)}", b)
        b = jumps(b)
        b = re.sub(r"(\b1(?:\.0?)?f?\s*-\s*(?:\(\s*float\s*\)\s*)?)expf?(?=\s*\()", r"\1cc_exp_near0", b)
        b = re.sub(r"\b__shared__\b", "threadgroup", b); b = re.sub(r"(?<=[;{}(])(\s*)(" + T + r")\s*&\s*(\w+)\s*=", r"\1\2 & \3 =", b)
        # reference parameters of lambdas name their address space, as helpers' do
        pos = 0; lam = re.compile(r"(?<![\w\])])\[\s*[&=]?\s*\]\s*\(")
        while (m := lam.search(b, pos)):
            e = match(b, m.end() - 1); ps = split(b[m.end():e])
            ps = [p if "&" not in p or re.search(r"\b(device|threadgroup|constant|thread)\b", p) else re.sub(r"^(\s*)", r"\1thread ", p, count=1) for p in ps]
            b = b[:m.end()] + ",".join(ps) + b[e:]; pos = m.end()
        # casts to pointers
        cast = re.compile(r"\(\s*(" + T + r")\s*\*\s*(?:const\s*)?\)(?=\s*[\w(&*])"); pos = 0
        while (m := cast.search(b, pos)):
            prev = b[:m.start()].rstrip()[-1:]
            if prev and (prev.isalnum() or prev in "_)]"): pos = m.end(); continue
            e = unary_end(b, m.end()); b = b[:m.start()] + f"cc_cast<{m.group(1)}>(" + b[m.end():e] + ")" + b[e:]; pos = m.start() + 8
        # local pointers and references
        out, pos = "", 0
        for m in re.finditer(r"(?<=[;{}(])(\s*)(?:const\s+)?(" + T + r")\s*(\*|&)\s*(?:const\s+)?(\w+)\s*=", b):
            if m.start() < pos: continue
            e = m.end(); d = 0
            while not (d == 0 and b[e] == ";"):
                d += (b[e] in "([{") - (b[e] in ")]}"); e += 1
            decl = split(b[m.start(4):e]); null = m.group(3) == "*" and all(re.search(r"=\s*(0|NULL)\s*$", x) for x in decl)
            if null: out += b[pos:m.start()] + m.group(1) + " ".join(f"device {m.group(2)}* {x.strip().lstrip('*').strip()};" if "const" in m.group(0) and "const" in m.group(2) else
                                                                     f"device {'const ' if re.match(r'\s*const', m.group(0)) else ''}{m.group(2)}* {x.strip().lstrip('*').strip()};" for x in decl); pos = e + 1; continue
            amp = "&" if m.group(3) == "&" else ""
            out += b[pos:m.start()] + m.group(1) + " ".join(f"auto{amp} {re.sub(r'^\s*[*&]\s*(const\s+)?', '', x).strip()};" for x in decl); pos = e + 1
        b = out + b[pos:]
        b = re.sub(r"(?<=[;{}])(\s*)((?:const\s+)?" + T + r"\s*\*\s*\w+(?:\s*,\s*\*\s*\w+)*\s*;)", r"\1device \2", b)
        return b if self.soft else divisions(b, self.types)
    def helper(self, f, sel, proto=False):
        dflt = {n: p.split("=", 1)[1].strip() for n, p in enumerate(split(f[3])) if "=" in p}
        tpl, ret, name, params, body = f; T, P = [], []
        # a pointer parameter to const that is later pointed at another parameter's memory may change address space: cc_any holds either
        pn = {self.param(p)[1]: self.param(p)[2] for p in split(params) if p.strip() != "void" and self.param(p)[0] == "ptr"}
        any_ = {n: re.sub(r"\bconst\b|\*", "", t).strip() for n, t in pn.items() if "const" in t and "(*)" not in t and
                any(set(re.findall(r"\w+", x)) & (set(pn) - {n}) for x in re.findall(rf"(?<![\w.*\]>])(?<!\* ){n}\s*=(?!=)([^;]*);", body))}
        ret = re.sub(r"\b(__device__|__host__|__forceinline__|__noinline__|static|inline|extern|constexpr)\b|\"C\"", "", ret).strip()
        for n, p in enumerate(split(params)):
            if p.strip() == "void": continue
            kind, nm, ty = self.param(p)
            if kind == "ptr" and n in dflt: T.append(f"class P{n}_" + (f" = device {ty}" if proto else "")); P.append(f"P{n}_ {nm}" + (" = 0" if proto else ""))
            elif kind == "ptr": T.append(f"class P{n}_"); P.append(f"P{n}_ {nm}" + ("_cc" if nm in any_ else ""))
            elif kind == "arrref": T.append(f"class P{n}_"); P.append(f"thread P{n}_& {nm}")
            elif kind == "ref":
                base = ty.replace("&", "").strip()
                if re.match(r"const\b", base) or re.search(r"\bconst$", base):
                    P.append(f"{base} {nm}")
                else: P.append(f"thread {base}& {nm}")
            else: P.append(f"{ty} {nm}" + (f" = {dflt[n]}" if n in dflt and proto else ""))
        if sel["builtins"].get(name): P = [sel["decl"].get(v, f"cc_u3 {v}") for v in sel["builtins"][name]] + P
        t = tpl.strip() if proto else re.sub(r"\s*=\s*[\w.]+(?:<[^<>]*>)?(?=\s*[,>])", "", tpl.strip())
        if T and t:
            # a type the CUDA call deduces from a pointer argument alone (template <class T> f(T* a)): Metal's pointer is a type of its own, so T is read off it
            own, rest, tail = split(t[t.index("<") + 1:t.rindex(">")]), [], []; called = re.compile(r"(?<![\w.])" + name + r"\s*<")
            explicit = any(called.search(g[4]) for r in (*sel["reach"], sel["kernel"]) for g in self.fns[r])
            dflts = {w for w in re.findall(r"\b(\w+)\s*=", tpl)}                      # one with a default stays, in the prototype and the definition alike
            for x in own:
                m = re.match(r"\s*(?:typename|class)\s+(\w+)\s*$", x); at = None
                if m and m.group(1) in dflts: m = None
                if m and not explicit:
                    kinds = [(n, *self.param(p)) for n, p in enumerate(split(params)) if re.search(rf"\b{m.group(1)}\b", p)]
                    if kinds and all(q[1] == "ptr" for q in kinds): at = next((q[0] for q in kinds if re.fullmatch(rf"(?:const\s+)?{m.group(1)}(?:\s+const)?\s*\*\s*(?:const)?", q[3].strip())), None)
                if at is None: rest.append(x)
                else: tail.append(f"class {m.group(1)}" + (f" = typename cc_elem<P{at}_>::t" if proto else ""))
            t = "template <" + ", ".join([*rest, *T, *tail]) + ">"
        elif T: t = "template <" + ", ".join(T) + ">"
        if "*" in ret: ret = "auto"
        # Apple's optimiser (safe math) can turn an inlined helper's conditional store through a reference into an unconditional one
        if any_ and not proto: b0 = body.index("{") + 1; body = body[:b0] + " " + " ".join(f"cc_any<{t_}> {n}({n}_cc);" for n, t_ in any_.items()) + body[b0:]
        out = NOINLINE == "all" or (NOINLINE == "ref" and (any(re.match(r"thread [\w ]+& ", x) for x in P) or any(self.param(p)[0] in ("ptr", "arrref") and not re.search(r"\bconst\b", p) for p in split(params) if p.strip() != "void")))
        inl = "[[clang::noinline]] static" if out else "static inline"
        return f"{t} {inl} {ret} {name}({', '.join(P)})" + (";" if proto else " " + self.finish(self.body(body), sel) + "\n")
    def finish(self, b, sel, args=()):
        """calls: hand the thread's indices on to helpers that read them, typed nulls for pointer parameters"""
        shared = [x for d in re.findall(r"\bthreadgroup\s+[\w ]+?\s(\w+\s*\[[^;=(){}]*);", b) for x in re.findall(r"(?:^|,)\s*(\w+)\s*\[", d)]; n = 0
        # and of device memory that a pointer of this very body reaches (RUC's d_name[i] = float& arguments)
        dev = set(args)
        while (more := {m.group(1) for m in re.finditer(r"(?<=[;{}])\s*auto (\w+) = (?:(cc_cast)<|(\w+))", b) if m.group(2) or m.group(3) in dev} - dev): dev |= more
        shared += sorted(dev - set(shared))
        for name in sel["reach"] if shared else ():               # words of the block's shared memory that a helper writes through references: handed over as the thread's own, then put back
            fs = self.fns[name]; refs = [i for i, p in enumerate(split(fs[0][3])) if self.param(p)[0] == "ref" and not re.search(r"\bconst\b", p)] if len(fs) == 1 else []
            pos = 0; rx = re.compile(r"(?<=[;{})])(\s*)(" + name + r"\s*\()")
            while refs and (m := rx.search(b, pos)):
                e = match(b, m.end() - 1); a = split(b[m.end():e]); pre = post = ""; pos = m.end()
                if not re.match(r"\s*;", b[e + 1:]): continue
                for i in refs:
                    if re.match(r"\s*(?:" + "|".join(shared) + r")\s*\[", a[i]):
                        ty = self.param(split(fs[0][3])[i])[2].replace("&", "").strip(); n += 1
                        pre += f"{ty} cc_w{n} = {a[i].strip()}; "; post += f" {a[i].strip()} = cc_w{n};"; a[i] = f"cc_w{n}"
                if pre: new = f"{m.group(1)}{{ {pre}{m.group(2)}{','.join(a)});{post} }}"; q = b.index(";", e) + 1; b = b[:m.start()] + new + b[q:]; pos = m.start() + len(new)
        for name in sel["reach"]:
            extra = sel["builtins"].get(name); fs = self.fns[name]
            ptr = [i for i, p in enumerate(split(fs[0][3])) if p.strip() != "void" and self.param(p)[0] == "ptr"] if len(fs) == 1 else []
            if not extra and not ptr: continue
            pos = 0; rx = re.compile(r"(?<![\w.])" + name + r"\s*(?:<[^;{}()]*>\s*)?\(")
            while (m := rx.search(b, pos)):
                e = match(b, m.end() - 1); a = split(b[m.end():e]); 
                for i in ptr:
                    if i < len(a) and re.fullmatch(r"\s*(0|NULL)\s*", a[i]): a[i] = f"cc_cast<{self.param(split(fs[0][3])[i])[2].replace('*', '').strip()}>(0ul)"
                new = ", ".join([*(extra or ()), *a]); b = b[:m.end()] + new + b[e:]; pos = m.end()
        return b
    def translate(self, k, spill=False):
        """spill: dynamic shared memory over the device's threadgroup limit (32 KiB on Apple GPUs) goes to device memory, one slice per block"""
        reach = self.reach(k)
        calls = {f: {w for g in self.fns[f] for w in re.findall(r"\b(\w+)\s*\(", g[4]) if w in reach} for f in reach}
        for f in reach:                                       # Metal would compile a recursion, as real calls (f<N - 1>(x) is none)
            seen, todo = set(), list(calls[f])
            while todo:
                w = todo.pop()
                if w == f and len(self.fns[f]) == 1: raise Untranslatable(f"{f} calls itself")
                if w not in seen: seen.add(w); todo += calls[w]
        names = ("threadIdx", "blockIdx", "blockDim", "gridDim")
        uses = {f: {v for g in self.fns[f] for v in names if re.search(rf"\b{v}\b", g[4])} for f in reach if f != k}
        for _ in range(12):
            for f in uses:
                for g in self.fns[f]:
                    for h in uses:
                        if h != f and re.search(rf"\b{h}\b", g[4]): uses[f] |= uses[h]
        # threadgroup arrays of helpers belong to the kernel in Metal: declared there, handed down by reference
        dynh = ""; DY = re.compile(r"\bextern\s+__shared__\s+([\w ]+?)\s+(\w+)\s*\[\s*\]\s*;"); decl, own = {}, []; SH = re.compile(r"\b__shared__\s+([\w ]+?)\s+(\w+)\s*((?:\[[^\]]+\]\s*)+);")
        for f in uses:
            for n, g in enumerate(self.fns[f]):
                body = g[4]
                for m in SH.finditer(body):
                    v = m.group(2); decl[v] = f"threadgroup {m.group(1)} (&{v}){m.group(3)}"; own.append(f"threadgroup {m.group(1)} {v}{m.group(3)};"); uses[f].add(v)
                for m in DY.finditer(body): v = m.group(2); decl[v] = f"{'device' if spill else 'threadgroup'} {m.group(1)}* {v}"; uses[f].add(v); dynh = f", threadgroup {m.group(1)}* {v} [[threadgroup(0)]]"
                if DY.search(body): body = DY.sub("", body); g = (*g[:4], body); self.fns[f][n] = g; self.items = [(g, t) if h and h[2] == f and h[4] else (h, t) for h, t in self.items]
                if SH.search(body): g = (*g[:4], SH.sub("", body)); self.fns[f][n] = g; self.items = [(g, t) if h and h[2] == f and h[4] else (h, t) for h, t in self.items]
        mut = [g for g in self.mutable if any(re.search(rf"\b{g[1]}\b", h[4]) for x in reach for h in self.fns[x])]; self.uses_globals = bool(mut)
        for ty, v, n, _i in mut:
            decl[v] = f"device {ty}{'*' if n else '&'} {v}"
            for f in uses:
                if any(re.search(rf"\b{v}\b", g[4]) for g in self.fns[f]): uses[f].add(v)
        if any("cc_tgr" in g[4] for x in reach for g in self.fns[x]):
            decl["cc_tgr"] = "threadgroup metal::atomic_int& cc_tgr"; own.append("threadgroup metal::atomic_int cc_tgr;")
            for f in uses:
                if any("cc_tgr" in g[4] for g in self.fns[f]): uses[f].add("cc_tgr")
        for _ in range(12 if decl else 0):
            for f in uses:
                for g in self.fns[f]:
                    for h in uses:
                        if h != f and re.search(rf"\b{h}\b", g[4]): uses[f] |= uses[h]
        names = (*names, *decl)
        sel = dict(kernel=k, reach=[r for r in reach if r != k], builtins={f: [v for v in names if v in u] for f, u in uses.items()}, decl=decl)
        self.shared = own
        used = set(re.findall(r"\b\w+\b", " ".join(g[4] + g[3] + g[1] + g[0] for r in reach for g in self.fns[r])))
        glob, protos, defs = [], [], []; reg = [(f, t) for f, t in self.items if not f]
        changed = True                                        # globals that used globals name
        while changed:
            changed = False
            for f, t in reg:
                ids = set(re.findall(r"\b[A-Za-z_]\w*\b", t))
                m = re.match(r"\s*(?:typedef\b(?:[^{};]*\{[^{}]*\})?[^;{}]*?(\w+)\s*;|using\s+(\w+)|(?:template\s*<[^>]*>\s*)?struct\s+(\w+)|.*?(\w+)\s*(?:\[[^=;]*\]\s*)*(?:=|;|\{))", t, re.S)
                nm = next((g for g in m.groups() if g), None) if m else None
                if nm in used and not ids <= used: used |= ids; changed = True
        for f, t in self.items:
            if f:
                if f[2] == k and f[4]: kern = f
                elif f[2] in reach and f[4]:
                    protos.append(self.helper(f, sel, True)); defs.append(self.helper(f, sel))
                continue
            m = re.match(r"\s*(?:typedef\b(?:[^{};]*\{[^{}]*\})?[^;{}]*?(\w+)\s*;|using\s+(\w+)|(?:template\s*<[^>]*>\s*)?struct\s+(\w+)|.*?(\w+)\s*(?:\[[^=;]*\]\s*)*(?:=|;|\{))", t, re.S)
            nm = next((g for g in m.groups() if g), None) if m else None
            if any(nm == g[1] for g in self.mutable): continue
            if nm not in used and not re.match(r"\s*enum\b", t): continue
            if re.match(r"\s*(template\b[^{]*)?struct\b", t):
                T1 = r"(?:const\s+)?(?:" + "|".join(self.types | set(re.findall(r"(?:class|typename)\s+(\w+)", t))) + r")\b"
                t = re.sub(r"(" + T1 + r")\s*&\s*operator\s*\[\s*\]", r"device \1& operator[]", t); t = re.sub(r"(class\s+\w+\s*=\s*)(" + T1 + r"\s*\*)", r"\1device \2", t)
                t = re.sub(r"(?m)([;{]\s*)(" + T1 + r"\s*\*)(?=\s*\w+\s*[;,])", r"\1device \2", t); t = re.sub(r"(?<=[(,])(\s*)(" + T1 + r"\s*\*)(?=\s*\w+\s*[,)])", r"\1device \2", t)
                def apart(m):                                     # T *a, *b, c;  one at a time: a member's address space is of its own pointer
                    return "".join(f" {'device ' if x.strip().startswith('*') else ''}{m.group(1)} {x.strip()};" for x in split(m.group(2)))
                t = re.sub(r"(?<=[;{])\s*(?:device\s+)?(" + T1 + r")\s*((?:\*\s*\w+|\w+)\s*(?:,\s*\*?\s*\w+(?:\s*\[[^\]]*\])*\s*)+);", lambda m: apart(m) if "*" in m.group(2) else m.group(0), t)
                if nm == "gpuwm_w64": continue                    # shim.metal has it with device overloads
                t = re.sub(r"\b__device__\b|\b__host__\b|\b__forceinline__\b|\b__inline__\b", "", t); t = re.sub(r"(?<![\w&])(?<!device )(?<!device const )((?:const\s+)?\b(?:" + "|".join(self.types) + r")\b(?:\s+const)?)\s*&(?!&)", r"thread \1&", t)
                t = re.sub(r"(?m)([;{]\s*)(const\s+)?(" + "|".join(self.types) + r")(\s+const)?\s*\*", r"\1device \2\3\4*", t); t = re.sub(r",\s*\*", ", *", t)
            elif not re.match(r"\s*(typedef|using|enum|static_assert)\b", t):
                t = "constant " + re.sub(r"\b(__constant__|__device__|static|constexpr|const|inline)\b", "", t).strip()
            glob.append(t)
        # the kernel
        fields, unpack, self.argtypes, self.argnames = [], [], [], []
        for p in split(kern[3]):
            kind, nm, ty = self.param(p); self.argnames.append(nm)
            if ty.startswith("cc_pp_"): fields.append(f"ulong {nm};"); self.argtypes.append(("ptr", ty)); unpack.append(f"{ty} {nm} = ({ty})cc_a.{nm};"); continue
            pp = re.fullmatch(r"(\w+)\s*\*\s*const\s*\*", ty)          # a table of addresses the kernel writes through (P3's)
            if pp: fields.append(f"ulong {nm};"); self.argtypes.append(("ptr", f"cc_pp_w_{pp.group(1)}")); unpack.append(f"device {pp.group(1)}* device const* {nm} = (device {pp.group(1)}* device const*)cc_a.{nm};"); continue
            if kind == "ptr":
                fields.append(f"device {ty} {nm};"); self.argtypes.append(("ptr", ty))
            else:
                ty = re.sub(r"^const\s+|\s+const$", "", ty); fields.append(f"{ty} {nm};"); self.argtypes.append(("val", Ty(self.plain(ty), self.align(ty))))
            # a const struct is read where it is: a copy of it in every thread (rk_copy_words' 1.5 KB of addresses) costs far more than the kernel's work
            here = kind != "ptr" and re.match(r"\s*const\b", p) and re.search(rf"\bstruct\s+{re.escape(ty)}\b", " ".join(t for f, t in self.items if not f))
            unpack.append(f"auto {nm} = cc_a.{nm};" if kind == "ptr" else f"constant {ty}& {nm} = cc_a.{nm};" if here else f"{ty} {nm} = cc_a.{nm};")
        b = self.finish(self.body(kern[4]), sel, [n for n, t in zip(self.argnames, self.argtypes) if t[0] == "ptr"])
        dyn = re.search(r"extern\s+threadgroup\s+([\w\s]+?)\s*(\w+)\s*\[\s*\]\s*;", b); tgp = ""
        if dyn: b = b.replace(dyn.group(0), ""); tgp = f", threadgroup {dyn.group(1)}* {dyn.group(2)} [[threadgroup(0)]]"
        tgp = tgp or dynh; dyn = dyn or dynh
        allb = " ".join(g[4] for r in reach for g in self.fns[r])
        if own: b = "{ " + " ".join(own) + b.strip()[1:]
        if spill and tgp:
            ty_, v_ = re.match(r", threadgroup ([\w ]+?)\s*\* (\w+)", tgp).groups(); tgp = ""; fields.append("ulong cc_spill; ulong cc_spill_n;")
            unpack.append(f"device {ty_}* {v_} = (device {ty_}*)(cc_a.cc_spill + cc_a.cc_spill_n * (blockIdx.x + (ulong)gridDim.x * (blockIdx.y + (ulong)gridDim.y * blockIdx.z)));")
        self.spill = spill
        self.sync = bool(own) or bool(dynh) or bool(re.search(r"\b(__sync\w+|__shfl\w*|__ballot\w*|__any_sync|__all_sync|__shared__)\b", allb))
        self.dyn = bool(dyn)
        if self.sync: idx = "cc_u3 threadIdx [[thread_position_in_threadgroup]], cc_u3 blockIdx [[threadgroup_position_in_grid]]"; pre = ""
        else: idx = "cc_u3 cc_g [[thread_position_in_grid]]"; pre = "const cc_u3 threadIdx = cc_g % blockDim, blockIdx = cc_g / blockDim;"
        src = (HERE / "shim.metal").read_text() + "\n" + ((HERE / "soft64.metal").read_text() + "\n" if self.soft else "") + "\n".join(glob) + "\n" + "\n".join(protos) + "\n" + "\n".join(defs)
        if mut:
            src += "\nstruct cc_globals { " + " ".join(f"{ty} {v}{f'[{n}]' if n else ''};" for ty, v, n, _i in self.mutable) + " };"
            fields.append("device cc_globals* cc_m;"); unpack += [f"device {ty}{'*' if n else '&'} {v} = cc_a.cc_m->{v};" for ty, v, n, _i in mut]
        src += f"\nstruct cc_args {{ metal::packed_uint3 grid, block; {' '.join(fields)} }};\n"
        if NOINLINE == "none": src += "#pragma clang attribute pop\n"          # (pushed at the head of shim.metal: every function inlined)
        else: src = re.sub(r"#pragma clang attribute push.*", lambda m: " " * len(m.group()), src, count=1)
        src += f"kernel void {k}(constant cc_args& cc_a [[buffer(0)]], {idx}{tgp})\n{{ const cc_u3 gridDim = cc_u3(cc_a.grid), blockDim = cc_u3(cc_a.block); {pre} {' '.join(unpack)}\n (void)gridDim;\n" + b.strip()[1:] + "\n"
        n = len((HERE / "shim.metal").read_text())
        return src[:n] + cheaper(src[n:], self.sync).replace("__cc_dref ", "device ")
if __name__ == "__main__":
    import sys, json
    d = json.loads(pathlib.Path(sys.argv[1]).read_text()); print(Module(d["code"], d["options"]).translate(sys.argv[2]))
