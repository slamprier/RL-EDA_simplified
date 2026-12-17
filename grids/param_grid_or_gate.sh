#!/bin/bash
# OR consistency term (kl2_est=pair, marg_w=0, or_mode=abs, pair_ctx=random) with a per-run adaptive coefficient
# (kl2_mode=adaptive), initialized at 10, x2 / /2 before each update, clamped to [0.001, 1000], driven by measures on
# the population (EMA 0.8 per run):
#   gate=ctx : hold ctx_use = KL(pi(.|gen ctx) || pi(.|empty ctx)) per variable near the target (beta up if above)
#   gate=okl : hold order KL per variable (k1, generation order vs a random order) near the target
# NK n=256, K in {4, 8}, (sigma,sigma), shared net, onehot/softmax, ratio_train, adv=ties, full_train, train_hidden=true,
# seeds 0-2 (references: pair_seeds and or_variants abs10, same seeds and instances).
# x (gate : target): ctx 1e-3 | ctx 1e-2 | ctx 3e-2 | okl 1e-3 | okl 1e-2
# 2 x 3 x 5 = 30 jobs
#   bash launcher.sh or_gate --gputype v100 --param_grid grids/param_grid_or_gate.sh

declare -A parametres

parametres[type_problem:dim]="NK:256"
parametres[type_instance]="4;8"
parametres[seed]="0;1;2"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[gen_order:train_order]="sigma:sigma"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est:kl1_ctx]="1:fixed:pop:exact:train"
parametres[kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_mode:kl2_pair_ctx]="pair:pop:0:1:0:abs:random"
parametres[kl2_mode:kl2_beta:kl2_beta_min:kl2_beta_max]="adaptive:10:0.001:1000"
parametres[kl2_gate:kl2_target]="ctx:0.001;ctx:0.01;ctx:0.03;okl:0.001;okl:0.01"
