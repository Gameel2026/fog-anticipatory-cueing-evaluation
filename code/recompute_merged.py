import os, sys, glob
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import mx3_twente as m3
import mx4_reeval as m4


def clean(d):
    for f in glob.glob(os.path.join(d, "refs_*_first.*")) + glob.glob(os.path.join(d, "refs_*_nullonly.*")):
        os.remove(f)


_F = {}


def fast(r):
    if id(r) not in _F:
        _F[id(r)] = m4.FastRefs(r.ev, r.act)
    return _F[id(r)]


def refs(c):
    assert m3.TIMELY_MERGED and os.path.isdir(os.path.join(ROOT, "reference_selection"))
    if c == "twente":
        m3.surrogate_test = lambda r, name, cue, n, rng: fast(r).test(name, cue, n, rng)
        m3.stage_refs()
        return
    clean(os.path.join(m4.OUT, c))
    m4.stage_refs(c)
    m4.stage_refs_align(c)
    m4.stage_gtime_validation(c)


if __name__ == "__main__":
    if ARGS[0] == "refs":
        refs(ARGS[1])
