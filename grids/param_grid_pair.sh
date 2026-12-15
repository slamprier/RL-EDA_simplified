#!/bin/bash
# Pairwise order consistency (kl2_est=pair): context c = x_{sigma<t}, pivots a = sigma_t, b = sigma_{t+1};
# eta * [ marginal part (poor pi(.|c) <- sg(marginalization of pi(.|c, pivot)), pivots a and b, all free variables)
#         + kappa * mean (rho_{a|b} - rho_{b|a})^2 (log odds ratio symmetry of the pair, rich conditionals trained) ]
# eta = kl2_beta, kappa = kl2_kappa (= 0: marginal part only, i.e. the corrected est=marg).
# Diagnostics logged in curve.csv: kl2 (term value, mean over the epochs), pc_marg / pc_or / pc_rho (pair consistency
# of the current model on its own samples, for every setup).
# NK n=256 K=4, (sigma,sigma), shared network, onehot / softmax, ratio_train, adv=ties, seed 0.
# x train_hidden true | input | false
# x setups (kl1_ctx : eta : kappa): full_cross | full_train | full_train + pair eta in {0.1, 1, 10}, kappa 1 |
#   full_train + marginal part only (kappa 0), eta 10
# 3 x 6 = 18 jobs
#   bash launcher.sh pair --gputype v100 --param_grid grids/param_grid_pair.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true;input;false"
parametres[gen_order:train_order]="sigma:sigma"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent]="fixed:pair:pop:0"
parametres[kl1_ctx:kl2_beta:kl2_kappa]="cross:0:1;train:0:1;train:0.1:1;train:1:1;train:10:1;train:10:0"
