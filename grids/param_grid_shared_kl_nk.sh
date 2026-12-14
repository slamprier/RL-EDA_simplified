#!/bin/bash
# KL terms on the shared network across NK configurations. Priority: full_train + order consistency on new samples.
# Fixed: shared network (config_base: relu, 100 neurons, int(max(0, log2(N) + 2 - 8)) extra hidden layers, i.e.
# 1 x 100 for N=64, 2 x 100 for N=128, 3 x 100 for N=256), onehot inputs / softmax output, train_hidden=true,
# surrogate ratio_train, adv=ties, fixed betas (no adaptive mode), diagnostics, budget 10 000, 10 instances x 10 restarts.
# x NK: N in {64, 128, 256} x K in {1, 2, 4, 8} (the paper's sizes; instances in instances/nk/<N>/<K>)
# x orders (gen, train): (sigma,sigma) and (delta,sigma) (train = sigma: otherwise cross = train, nothing to compare)
# x KL setups:
#   full_cross              kl1 = {beta 1, pop, exact, cross}
#   full_train              kl1 = {beta 1, pop, exact, train}
#   full_train + new g      kl1 = {beta 1, pop, exact, train} + kl2 = {beta g, new, k1, cross, grad k1}: lambda new
#                           samples x ~ pi_theta(.|sigma_G) of the current model at each epoch, term
#                           log pi_theta(x|sigma_G) - log pi_theta(x|sigma_T) (k1 of KL(pi_theta^G || pi_theta^T), both
#                           sides with gradient, no score function), g in {0.3, 1, 3}
#   full_train + distill    kl1 = {beta 1, pop, exact, train} + kl2 = {beta 0.3, fresh (M=100, pi_old), k1, cross}
#                           (reference: best final score of the grid distill, N=256 K=4)
# x seeds 0, 1, 2
# 12 x 2 x 6 x 3 = 432 jobs
#   bash launcher.sh shared_kl_nk --gputype v100 --param_grid grids/param_grid_shared_kl_nk.sh
# (references, N=256 K=4, seed 0: diag2 shared/true: (s,s) full_cross 0.745, full_train 0.738;
#  (d,s) full_cross 0.681, full_train 0.727)

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:64:1;NK:64:2;NK:64:4;NK:64:8;NK:128:1;NK:128:2;NK:128:4;NK:128:8;NK:256:1;NK:256:2;NK:256:4;NK:256:8"
parametres[seed]="0;1;2"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[input_encoding:binary_output]="onehot:softmax"
parametres[gen_order:train_order]="sigma:sigma;delta:sigma"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_M:kl2_est:kl2_ctx:kl2_grad:kl2_ent]="fixed:100:k1:cross:k1:0"
parametres[kl1_ctx:kl2_beta:kl2_data]="cross:0:fresh;train:0:fresh;train:0.3:new;train:1:new;train:3:new;train:0.3:fresh"
