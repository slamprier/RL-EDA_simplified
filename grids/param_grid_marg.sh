#!/bin/bash
# Marginal consistency term (kl2_est=marg): for each sample x, random order sigma and cut t, context c = x_{sigma<t},
# pivot b = sigma_t; delta * KL( sg(sum_u pi(b=u|c) pi(.|c,b=u)) || pi(.|c) ) averaged over the free variables
# (conditionals with less context learn the marginalization of those with more context; no gradient to the latter).
# Shared network (config_base, 3 x 100 ReLU), onehot / softmax, (sigma,sigma), ratio_train, adv=ties, diagnostics, seed 0.
# x NK n=256, K in {4, 8}
# x train_hidden true | input | false
# x setups (kl1_ctx : kl2_beta = delta : kl2_data):
#   full_cross alone (reference) | full_train alone | full_train + marg delta in {0.1, 1, 10} x contexts from the
#   population (pop) or from 100 fresh samples of pi_old (fresh)
# 2 x 3 x 8 = 48 jobs
#   bash launcher.sh marg --gputype v100 --param_grid grids/param_grid_marg.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4;NK:256:8"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true;input;false"
parametres[gen_order:train_order]="sigma:sigma"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_M:kl2_ent]="fixed:marg:100:0"
parametres[kl1_ctx:kl2_beta:kl2_data]="cross:0:pop;train:0:pop;train:0.1:pop;train:1:pop;train:10:pop;train:0.1:fresh;train:1:fresh;train:10:fresh"
