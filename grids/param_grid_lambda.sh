#!/bin/bash
# Population size lambda with nb_train proportional to lambda (same number of Adam steps per evaluation:
# (budget / lambda) generations x nb_train epochs), x learning rate (1e-3, 3e-3), budget 20000, for full_cross,
# full_train, full_train + OR (abs, weight 10, marg_w 0, pair_ctx random) and no_context.
# (sigma,sigma), onehot (+-1), shared net, softmax, ratio_train, adv=ties, train_hidden=true, KL1 exact on the
# population (beta 1). Problems: NK 256 K4, NK 256 K8, PUBOi 256 t0. Seed 0.
# log_every is a multiple of lambda (lambda 30: every 300 evaluations, last row at 19980 = 666 x 30).
# 3 x 4 x 2 x 2 = 48 jobs (H100: OR NK 256 K8 20000 evaluations ~2.5 h at lambda 10, ~6.5 h at lambda 30)
#   bash launcher.sh lambda --gputype h100 --param_grid grids/param_grid_lambda.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4;NK:256:8;QUBO:256:0"
parametres[kl1_ctx:kl2_beta:no_context]="cross:0:false;train:0:false;train:10:false;train:0:true"
parametres[lambda_:nb_train:log_every]="10:50:100;30:150:300"
# lambda 100 / nb_train 500 removed: CUDA OOM even on H100 80 GB with 10 instances x 10 restarts (peak > 71 GB;
# lambda 10: 13.4 GB, lambda 30: 39.8 GB)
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
