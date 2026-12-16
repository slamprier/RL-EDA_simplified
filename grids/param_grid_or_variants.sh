#!/bin/bash
# Log odds ratio part alone (kl2_est=pair, kl2_marg_w=0, kappa 1) with three forms of the OR penalty:
#   abs : (LOR_a|b - LOR_b|a)^2                         (reference: pair_seeds pair1/pair10 had the marginal part too)
#   rel : (LOR_a|b - LOR_b|a)^2 / (LOR_a|b^2 + LOR_b|a^2 + 0.01)   scale invariant: no gain from shrinking interactions
#   up  : (LOR_weak - sg(LOR_strong))^2                  only the weaker interaction moves, toward the stronger one
# NK n=256, K in {4, 8}, (sigma,sigma), shared net, onehot/softmax, ratio_train, adv=ties, full_train, train_hidden=true,
# seeds 0-2 (same as pair_seeds: cross / train / pair1 / pair10 / no_context references there).
# x setups (or_mode : weight eta): abs:10 | rel:1 | rel:10 | up:1 | up:10
# 2 x 3 x 5 = 30 jobs
#   bash launcher.sh or_variants --gputype v100 --param_grid grids/param_grid_or_variants.sh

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
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_eps]="fixed:pair:pop:0:1:0:0.01"
parametres[kl2_or_mode:kl2_beta]="abs:10;rel:1;rel:10;up:1;up:10"
