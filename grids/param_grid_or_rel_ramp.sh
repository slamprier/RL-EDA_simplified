#!/bin/bash
# Relative log odds ratio penalty (kl2_or_norm=rel: (LOR_a|b - LOR_b|a)^2 / (LOR_a|b^2 + LOR_b|a^2 + 0.01), no gain in
# shrinking both interactions toward 0) and increasing OR weight (kl2_sched lin / geom, weak -> strong over the 10k evals).
# NK n=256 K in {4, 8}, (sigma,sigma), shared net, ratio_train, adv=ties, train_hidden=true, full_train, seeds 0-2.
# The marginal part is kept negligible (kappa 100 or 1000, eta <= 0.1). References (cross, train, pair1, pair10,
# no_context) with the same seeds and instances: grid pair_seeds (2011226).
# x setups (kl2 beta : kappa : or_norm : sched : beta0) -> OR weight eta*kappa:
#   rel 1 | rel 10 | rel 100 | abs lin 0 -> 10 | abs geom 0.1 -> 10 | abs geom 1 -> 100 | rel geom 0.1 -> 10
# 2 x 3 x 7 = 42 jobs
#   bash launcher.sh or_rel_ramp --gputype v100 --param_grid grids/param_grid_or_rel_ramp.sh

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
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_ramp]="fixed:pair:pop:0:10000"
parametres[kl2_beta:kl2_kappa:kl2_or_norm:kl2_sched:kl2_beta0]="0.01:100:rel:const:0;0.01:1000:rel:const:0;0.1:1000:rel:const:0;0.1:100:abs:lin:0;0.1:100:abs:geom:0.001;0.1:1000:abs:geom:0.001;0.01:1000:rel:geom:0.0001"
