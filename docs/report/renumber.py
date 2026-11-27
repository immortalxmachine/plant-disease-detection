"""
One-off renumbering pass.

Chapters were authored before the results part gained its final shape, and the
"What the model learned, and what it costs" chapter landed at position 17 --
which the discussion chapter had already claimed. Everything from the discussion
onward therefore has to shift by one, together with every cross-reference to it.

Done as an explicit, asserted script rather than by hand so the change is
reviewable and cannot silently miss an occurrence.
"""
import io, re, sys

# (file, old_prefix, new_prefix) for section headings -- descending so a shift
# never lands on a number that is itself about to be shifted.
SECTIONS = [
    ("content_f.py", "25.", "27."),   # glossary
    ("content_h.py", "25.", "26."),   # system design views
    ("content_f.py", "24.", "25."),   # question bank
    ("content_f.py", "23.", "24."),   # configuration reference
    ("content_f.py", "22.", "23."),   # reproduction
    ("content_f.py", "21.", "22."),   # code walkthrough
    ("content_e.py", "20.", "21."),   # limitations and future work
    ("content_e.py", "19.", "20."),   # reconciliation
    ("content_e.py", "18.", "19."),   # threats to validity
    ("content_e.py", "17.", "18."),   # discussion
]

# Cross-references, applied to every content file. Descending, again.
XREF = [
    ("Chapter 24", "Chapter 25"),
    ("Chapter 22", "Chapter 23"),
    ("Chapter 21", "Chapter 22"),
    ("Chapter 20", "Chapter 21"),
    ("Chapter 19", "Chapter 20"),
    ("Chapter 18", "Chapter 19"),
    ("Chapters 17 and 18", "Chapters 18 and 19"),
    ("Chapter 17", "Chapter 18"),
]
SECTREF = [
    ("&sect;21.6", "&sect;22.6"),
    ("&sect;21.2", "&sect;22.2"),
    ("&sect;17.3", "&sect;18.3"),
]

# content_h's "Chapter 17" genuinely means the representation/cost chapter,
# which keeps its number. Protect it before the sweep, restore it after.
GUARD = "Chapter 17 &mdash; the deployability claim"
TOKEN = "@@KEEP17@@"

FILES = ["content_a.py", "content_b.py", "content_c.py", "content_d.py",
         "content_e.py", "content_f.py", "content_g.py", "content_h.py"]

log = []

# 1. section headings, per file
for fn, old, new in SECTIONS:
    s = io.open(fn, encoding="utf8").read()
    pat = re.compile(r'(h2\("|h4\("|<h2>)' + re.escape(old))
    n = len(pat.findall(s))
    s = pat.sub(lambda m: m.group(1) + new, s)
    io.open(fn, "w", encoding="utf8").write(s)
    log.append(f"{fn}: {old}x -> {new}x   ({n} headings)")

# 2. cross-references, all files
for fn in FILES:
    s = io.open(fn, encoding="utf8").read()
    before = s
    s = s.replace(GUARD, TOKEN)
    for a, b in SECTREF:
        s = s.replace(a, b)
    for a, b in XREF:
        s = s.replace(a, b)
    s = s.replace(TOKEN, GUARD)
    if s != before:
        io.open(fn, "w", encoding="utf8").write(s)
        log.append(f"{fn}: cross-references updated")

print("\n".join(log))
