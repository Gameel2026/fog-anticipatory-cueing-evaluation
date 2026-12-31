"""Model built to the published specification, home cohort with the official event list. Usage: final_spec.py configuration seeds jobs"""
import sys; Q, SD, J = sys.argv[1], tuple(int(x) for x in sys.argv[2].split(",")), int(sys.argv[3]); sys.argv = sys.argv[:1]
import devcheck_pardoel as d
if __name__ == "__main__":
    d.CONF = {k: (p, n, tuple(x for x in s if x in SD)) for k, (p, n, s) in d.CONF.items()}; d.run(Q, ("defog",), J)
