"""Generate the command lines of the variant comparison experiments.

Usage (from the repository root):
    python scripts/make_grid.py --stage core --out runs_core.sh
    python scripts/make_grid.py --stage full --problems "NK 256 4" "QUBO 128 0" --out runs_full.sh
    python scripts/make_grid.py --stage core --seeds 0 1 2 --param_grid param_grid_core.sh   # -> grids/, for launcher.sh

With --param_grid, a param grid file for launcher.sh is written instead (the variant keys and the problem keys are
coupled with ':' so that only the listed configurations are run, crossed with the problems and the seeds).

Each line of the output script is one call to main_rl_eda.py (10 instances x 10 restarts by default, run in parallel
on the GPU). A CSV manifest with the configuration of each line is written next to the script.

Stages:
    orders     4 order configurations x {original variant, corrected variant}
    adv        (sigma, sigma) x surrogate {ratio_train, log} x advantages {old, ties, ties_pos}
    sur_kl     {(sigma, sigma), (delta, sigma)} x surrogate {ratio_gen, ratio_train, log} x 5 KL variants of the term kl1
               (kl1_est x kl1_ctx: exact x {cross, gen, train}, k1 x {cross, gen}), tie-averaged advantages
    core       union of orders, adv and sur_kl restricted to (sigma, sigma)
    full       every distinct combination (configurations that coincide when sigma_T = sigma_G are counted once)

When the training order equals the generation order (train_order = delta), ratio_gen = ratio_train and the KL
contexts cross, gen and train coincide; only the canonical version is kept (ratio_gen, kl1_ctx = cross).
"""
import argparse
import csv
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eda_strategies.RL_EDA import GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KL_EST, KL_CTX  # noqa: E402

# (estimator, context) of the KL term kl1 on the population (k1 is not defined in the train context)
KLS = [(e, c) for e in KL_EST for c in KL_CTX if not (e == "k1" and c == "train")]
ORIGINAL = dict(adv="old", surrogate="ratio_gen", kl1_est="exact", kl1_ctx="cross")
CORRECTED = dict(adv="ties", surrogate="ratio_train", kl1_est="k1", kl1_ctx="cross")
ORDER_CONFIGS = [("delta", "delta"), ("sigma", "delta"), ("delta", "sigma"), ("sigma", "sigma")]


def upgrade_conf(conf):
    """Read the setter_conf.yaml of a job run before the KL terms (Dec. 2026) with the current keys: kl, beta,
    beta_mode, kl_target, beta_min, beta_max -> kl1_*; distill_gamma, distill_M -> kl2_* (k1 on fresh samples, cross)."""
    if "kl" not in conf or "kl1_est" in conf:
        return conf
    conf = dict(conf)
    kl = conf.pop("kl")
    est, ctx = kl.split("_", 1) if kl.startswith("k1") else ("exact", kl[len("full_"):])
    if ctx.endswith("_rev"):      # reverse KLs (removed)
        est, ctx = "exact_rev", ctx[:-len("_rev")]
    conf.update(kl1_est=est, kl1_ctx=ctx, kl1_data="pop")
    for old, new in (("beta", "kl1_beta"), ("beta_mode", "kl1_mode"), ("kl_target", "kl1_target"),
                     ("beta_min", "kl1_beta_min"), ("beta_max", "kl1_beta_max"), ("distill_gamma", "kl2_beta"),
                     ("distill_M", "kl2_M")):
        if old in conf:
            conf[new] = conf.pop(old)
    conf.update(kl2_data="fresh", kl2_est="k1", kl2_ctx="cross")
    conf.setdefault("kl2_beta", 0.0)
    return conf


def canonical(cfg):
    """Map configurations that are equivalent when sigma_T = sigma_G to a single representative."""
    cfg = dict(cfg)
    if cfg["train_order"] == "delta":
        if cfg["surrogate"] == "ratio_train":
            cfg["surrogate"] = "ratio_gen"
        cfg["kl1_ctx"] = "cross"
    return cfg


def stage_configs(stage):
    cfgs = []
    if stage in ("orders", "core"):
        for g, t in ORDER_CONFIGS:
            for variant in (ORIGINAL, CORRECTED):
                cfgs.append(dict(gen_order=g, train_order=t, **variant))
    if stage in ("adv", "core"):
        for su, a in itertools.product(("ratio_train", "log"), ADVANTAGES):
            cfgs.append(dict(gen_order="sigma", train_order="sigma", adv=a, surrogate=su, kl1_est="k1", kl1_ctx="cross"))
    if stage in ("sur_kl", "core"):
        orders = [("sigma", "sigma")] if stage == "core" else [("sigma", "sigma"), ("delta", "sigma")]
        for (g, t), su, (e, c) in itertools.product(orders, SURROGATES, KLS):
            cfgs.append(dict(gen_order=g, train_order=t, adv="ties", surrogate=su, kl1_est=e, kl1_ctx=c))
    if stage == "full":
        for g, t, a, su, (e, c) in itertools.product(GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KLS):
            cfgs.append(dict(gen_order=g, train_order=t, adv=a, surrogate=su, kl1_est=e, kl1_ctx=c))

    # canonicalize and deduplicate while keeping the order
    seen, out = set(), []
    for c in map(canonical, cfgs):
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


VARIANT_KEYS = ["gen_order", "train_order", "adv", "surrogate", "kl1_est", "kl1_ctx"]


def write_param_grid(args, cfgs):
    if os.sep not in args.param_grid:   # bare file name -> grids/ directory of the repository
        args.param_grid = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "grids",
                                       args.param_grid)
    problems = [":".join(pb.split()) for pb in args.problems]
    variants = [":".join(c[k] for k in VARIANT_KEYS) for c in cfgs]
    with open(args.param_grid, "w") as f:
        f.write("#!/bin/bash\n")
        f.write("# generated by: python scripts/make_grid.py %s\n" % " ".join(sys.argv[1:]))
        f.write("# %d variants (stage %s) x %d problems x %d seeds = %d jobs\n"
                % (len(cfgs), args.stage, len(problems), len(args.seeds), len(cfgs) * len(problems) * len(args.seeds)))
        f.write("# keys not listed here take their value in the hydra config (configs/config_base.yaml or --config)\n\n")
        f.write("declare -A parametres\n\n")
        f.write('parametres[type_problem:dim:type_instance]="%s"\n' % ";".join(problems))
        f.write('parametres[seed]="%s"\n' % ";".join(map(str, args.seeds)))
        f.write('parametres[%s]="%s"\n' % (":".join(VARIANT_KEYS), ";".join(variants)))
    print("%d variants x %d problems x %d seeds = %d jobs -> %s"
          % (len(cfgs), len(problems), len(args.seeds), len(cfgs) * len(problems) * len(args.seeds), args.param_grid))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="core", choices=["orders", "adv", "sur_kl", "core", "full"])
    parser.add_argument("--problems", nargs="+", default=["NK 256 4"],
                        help='problems as "TYPE DIM TYPE_INSTANCE", e.g. "NK 256 4" "QUBO 128 0" "NK3 128 2"')
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--extra", default="", help="extra arguments passed to main_rl_eda.py (e.g. '--kl1_beta 1 --nb_train 50')")
    parser.add_argument("--tag", default="", help="tag added to the result file names")
    parser.add_argument("--out", default="runs.sh")
    parser.add_argument("--param_grid", default=None, help="write a param grid file for launcher.sh instead (bare name: written in grids/)")
    args = parser.parse_args()

    cfgs = stage_configs(args.stage)
    if args.param_grid:
        write_param_grid(args, cfgs)
        return
    lines, rows = [], []
    for pb, cfg, seed in itertools.product(args.problems, cfgs, args.seeds):
        cmd = "python main_rl_eda.py %s --device %s --seed %d " % (pb, args.device, seed) \
            + " ".join("--%s %s" % (k, cfg[k]) for k in VARIANT_KEYS)
        if args.tag:
            cmd += " --tag %s" % args.tag
        if args.extra:
            cmd += " " + args.extra
        lines.append(cmd)
        rows.append(dict(problem=pb, seed=seed, **cfg))

    with open(args.out, "w") as f:
        f.write("#!/bin/bash\n# %d runs (stage %s)\n" % (len(lines), args.stage))
        f.write("\n".join(lines) + "\n")
    os.chmod(args.out, 0o755)
    manifest = os.path.splitext(args.out)[0] + "_manifest.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["problem", "seed"] + VARIANT_KEYS)
        w.writeheader()
        w.writerows(rows)
    print("%d configurations x %d problems x %d seeds = %d runs -> %s (+ %s)"
          % (len(cfgs), len(args.problems), len(args.seeds), len(lines), args.out, manifest))


if __name__ == "__main__":
    main()
