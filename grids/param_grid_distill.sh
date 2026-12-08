#!/bin/bash
# Evaluation of the order distillation (second KL term kl2: k1 on kl2_M fresh samples of pi_old, cross context,
# coefficient kl2_beta, formerly distill_gamma / distill_M) with the diagnostics order_kl / ctx_tv.
# Same setting as param_grid_fig2.sh (config_base, NK 256 4, seed 0), orders (sigma, sigma), adv=ties.
# 3 (surrogate, kl1) x 4 kl2_beta = 12 jobs ; kl2_beta=0 is the reference (same as fig2, + diagnostics).
# keys not listed here take their value in the hydra config (configs/config_base.yaml or --config)

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[gen_order:train_order:adv]="sigma:sigma:ties"
parametres[surrogate:kl1_est:kl1_ctx]="ratio_train:exact:train;ratio_train:exact:cross;ratio_gen:exact:cross"
parametres[kl2_beta]="0;0.3;1;3"
parametres[kl2_est:kl2_ctx]="k1:cross"   # kl2 = order distillation: k1 on fresh samples (data=fresh), cross context
parametres[kl2_M]="100"
parametres[diagnostics]="true"
