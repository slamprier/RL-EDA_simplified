#!/bin/bash
# Order distillation (second KL term kl2, coefficient kl2_beta > 0 (formerly distill_gamma): k1 estimate, in the cross
# context, of KL(pi_old || pi_theta) on kl2_M = 100 fresh samples of the old model, i.e. a penalty estimated on samples
# other than the trained population) on one network
# per variable (paper's standard version: Tanh, 2 hidden layers of 20), the architecture where the update problems are
# the strongest. kl1_beta = 1 fixed (the KL on the population is kept). NK n=256 K=4, one seed, adv=ties, surrogate
# ratio_train, all the diagnostics.
# train_hidden true | input | false (false: control, already works without distillation)
# x orders / kl1 (exact on the population): (sigma,sigma) and (delta,sigma) with ctx cross and train, (sigma,delta) and (delta,delta)
# x kl2_beta 0.3 | 1 | 3   (reference kl2_beta = 0: grid param_grid_diag2.sh)
# 3 x 6 x 3 = 54 jobs
#   bash launcher.sh distill_pervar --gputype v100 --param_grid grids/param_grid_distill_pervar.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[share_params:numberHiddenLayersG]="false:1"
parametres[train_hidden]="true;input;false"
parametres[surrogate]="ratio_train"
parametres[gen_order:train_order:kl1_est:kl1_ctx]="sigma:sigma:exact:cross;sigma:sigma:exact:train;delta:sigma:exact:cross;delta:sigma:exact:train;sigma:delta:exact:cross;delta:delta:exact:cross"
parametres[kl2_beta]="0.3;1;3"
parametres[kl2_est:kl2_ctx]="k1:cross"   # kl2 = order distillation: k1 on fresh samples (data=fresh), cross context
parametres[kl2_M]="100"
