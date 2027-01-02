import csv
import random
import statistics as stats

rng = random.Random(1988)


def load(p):
    with open(p) as file:
        return list(csv.DictReader(file))


def col(rows, key, build):
    return [int(x[key]) for x in rows if x["build"] == build]


a = load("accuracy.csv")
assert len(a) == 48 and all(x["vs_main"] == "True" for x in a)
print(
    "48/48 exact pixels and reported metadata vs main. Pillow max and worst per-image mean absolute error:",
    max(int(x["max_abs_vs_pillow"]) for x in a),
    max(float(x["mae_vs_pillow"]) for x in a),
)
for f, count in [("metered.csv", 16), ("bench.csv", 24)]:
    d = load(f)
    print(f)
    for name in ["normal", "rotate", "scaled", "small"]:
        rows = [x for x in d if x["fixture"] == name]
        assert len(rows) == 2 * count and len({x["sha256"] for x in rows}) == 1
        old, new = [col(rows, "ns", k) for k in ["base", "new"]]
        ratios = [(b / a - 1) * 100 for a, b in zip(old, new)]
        lo, hi = stats.quantiles(
            [stats.median(rng.choices(ratios, k=count)) for _ in range(10000)],
            n=40,
            method="inclusive",
        )[::38]
        print(
            name,
            "ms",
            *[round(stats.median(x) / 1e6, 3) for x in [old, new]],
            "paired median %",
            round(stats.median(ratios), 2),
            "bootstrap 95% percentile interval",
            round(lo, 2),
            round(hi, 2),
            "faster",
            sum(x < 0 for x in ratios),
            "/",
            count,
        )
        if f == "metered.csv":
            for key in ["peak_bytes", "allocated_bytes", "calls"]:
                before, after = [
                    stats.median(col(rows, key, k)) for k in ["base", "new"]
                ]
                print(key, before, after)
                # A single extra byte is the growth sentinel on the bounded file read.
                assert after <= before + (1 if key != "calls" else 0), (
                    name,
                    key,
                    before,
                    after,
                )
        elif lo > 0:
            raise AssertionError((name, "paired slowdown", lo, hi))
