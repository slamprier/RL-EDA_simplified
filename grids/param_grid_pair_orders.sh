#!/bin/bash
# OR consistency term (kl2_est=pair, marg_w=0, or_mode=abs, weight 10) for the 4 order configurations, with the context
# of the term drawn at random (pair_ctx=random: uniform order per sample) or along the generation order of each sample
# (pair_ctx=gen: prefix + the next two variables, i.e. generation path vs swap of two adjacent variables).
# NK n=256, K in {4, 8}, shared net, onehot/softmax, ratio_train, adv=ties, train_hidden=true, seed 0.
# x (gen_order, train_order) in {(sigma,sigma), (sigma,delta), (delta,sigma), (delta,delta)}
# x setups (kl1_ctx : kl2_beta : pair_ctx): full_cross | full_train | full_train + OR random | full_train + OR gen
# 2 x 4 x 4 = 32 jobs
#   bash launcher.sh pair_orders --gputype v100 --param_grid grids/param_grid_pair_orders.sh

declare -A parametres

parametres[type_problem:dim]="NK:256"
parametres[type_instance]="4;8"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[gen_order:train_order]="sigma:sigma;sigma:delta;delta:sigma;delta:delta"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_mode]="fixed:pair:pop:0:1:0:abs"
parametres[kl1_ctx:kl2_beta:kl2_pair_ctx]="cross:0:random;train:0:random;train:10:random;train:10:gen"
