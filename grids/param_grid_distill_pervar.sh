#!/bin/bash
# Order distillation (distill_gamma > 0: log-likelihood, in new random orders, of distill_M = 100 fresh samples of the
# old model = a KL(pi_old || pi_theta) penalty estimated on samples other than the trained population) on one network
# per variable (paper's standard version: Tanh, 2 hidden layers of 20), the architecture where the update problems are
# the strongest. beta = 1 fixed (the KL on the population is kept). NK n=256 K=4, one seed, adv=ties, surrogate
# ratio_train, all the diagnostics.
# train_hidden true | input | false (false: control, already works without distillation)
# x orders / KL: (sigma,sigma) and (delta,sigma) with full_cross and full_train, (sigma,delta) and (delta,delta)
# x distill_gamma 0.3 | 1 | 3   (reference distill_gamma = 0: grid param_grid_diag2.sh)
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
parametres[gen_order:train_order:kl]="sigma:sigma:full_cross;sigma:sigma:full_train;delta:sigma:full_cross;delta:sigma:full_train;sigma:delta:full_cross;delta:delta:full_cross"
parametres[distill_gamma]="0.3;1;3"
parametres[distill_M]="100"
