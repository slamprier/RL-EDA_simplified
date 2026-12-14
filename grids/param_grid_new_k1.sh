#!/bin/bash
# Order consistency on new samples of the current model: full_train + kl2 = {new, k1, cross, grad k1} for several gamma.
# kl2 term: lambda new samples y ~ pi_theta(.|sigma_G) at each epoch, gamma * [log pi_theta(y|sigma_G) - log pi_theta(y|sigma_T)]
# (both sides with gradient, no score function).
# Usual setting: NK n=256 K=4, one seed, adv=ties, surrogate ratio_train, diagnostics, shared network (config_base,
# 3 x 100 ReLU), onehot / softmax, kl1 = full_train {beta 1 fixed, pop, exact, train}.
# x train_hidden true | input | false
# x orders (sigma,sigma) and (delta,sigma) (train = delta: sigma_T = sigma_G, the term is 0)
# x gamma in {0, 0.1, 0.3, 1, 3, 10} (0 = full_train alone, same as diag2)
# 3 x 2 x 6 = 36 jobs
#   bash launcher.sh new_k1 --gputype v100 --param_grid grids/param_grid_new_k1.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true;input;false"
parametres[gen_order:train_order]="sigma:sigma;delta:sigma"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est:kl1_ctx]="1:fixed:pop:exact:train"
parametres[kl2_data:kl2_mode:kl2_est:kl2_ctx:kl2_grad:kl2_ent]="new:fixed:k1:cross:k1:0"
parametres[kl2_beta]="0;0.1;0.3;1;3;10"
