#!/bin/bash
# Complement of grids/param_grid_lambda.sh: lambda 100 with nb_train 500 (same number of Adam steps per evaluation),
# with 4 restarts per instance instead of 10 (10 instances x 10 restarts does not fit in an H100 80 GB at lambda 100),
# x learning rate (1e-3, 3e-3), budget 20000, for full_cross, full_train, full_train + OR (abs, weight 10, marg_w 0,
# pair_ctx random) and no_context.
# (sigma,sigma), onehot (+-1), shared net, softmax, ratio_train, adv=ties, train_hidden=true, KL1 exact on the
# population (beta 1). Problems: NK 256 K4, NK 256 K8, PUBOi 256 t0. Seed 0.
# 3 x 4 x 2 = 24 jobs (H100: OR NK 256 K8, 20000 evaluations ~10 h, peak memory 52.9 GB)
#   bash launcher.sh lambda100 --gputype h100 --param_grid grids/param_grid_lambda100.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4;NK:256:8;QUBO:256:0"
parametres[kl1_ctx:kl2_beta:no_context]="cross:0:false;train:0:false;train:10:false;train:0:true"
parametres[lambda_:nb_train:log_every:nb_restarts]="100:500:100:4"
parametres[learning_rate]="0.001;0.003"
parametres[budget]="20000"
parametres[gen_order:train_order]="sigma:sigma"
parametres[input_encoding]="onehot"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_mode:kl2_pair_ctx]="fixed:pair:pop:0:1:0:abs:random"
parametres[seed]="0"
