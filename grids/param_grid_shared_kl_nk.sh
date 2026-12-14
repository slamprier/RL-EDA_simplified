#!/bin/bash
# KL terms on the shared network across NK configurations.
# Fixed: shared network (config_base: relu, 100 neurons, int(max(0, log2(N) + 2 - 8)) extra hidden layers, i.e.
# 1 x 100 for N=64, 2 x 100 for N=128, 3 x 100 for N=256), onehot inputs / softmax output, train_hidden=true,
# surrogate ratio_train, adv=ties, fixed beta (no adaptive mode), diagnostics, budget 10 000, 10 instances x 10 restarts.
# x NK: N in {64, 128, 256} x K in {1, 2, 4, 8} (the paper's sizes; instances in instances/nk/<N>/<K>)
# x orders (gen, train): (sigma,sigma) and (delta,sigma) (train = sigma: otherwise cross = train, nothing to compare)
# x KL setups:
#   full_cross               kl1 = {beta 1, pop, exact, cross}
#   full_train               kl1 = {beta 1, pop, exact, train}
#   full_train + distill g   kl1 = {beta 1, pop, exact, train} + kl2 = {beta g, fresh (M=100, drawn with gen_order),
#                            k1, cross}, g in {0.3, 1} (grid distill, shared net, N=256 K=4: g=0.3 best final score, 0.751
#                            with full_train; g=1 faster but Hamming ~1.5 at the end; g=3 freezes early, ceiling 0.71)
# x seeds 0, 1, 2
# 12 x 2 x 4 x 3 = 288 jobs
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
parametres[kl1_ctx:kl2_beta]="cross:0;train:0;train:0.3;train:1"
parametres[kl2_mode:kl2_data:kl2_M:kl2_est:kl2_ctx]="fixed:fresh:100:k1:cross"
