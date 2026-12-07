#!/bin/bash
# full_cross vs full_train with model diagnostics (order_kl, ctx_tv in curve.csv), every order, NK n=256 K=4, one seed,
# adv=ties, to run with  --config config_base  (the architecture is set here, per setup).
# Architectures (coupled keys share_params:nh:activation:numberHiddenLayersG:train_hidden:input_encoding:binary_output):
#   shared       one shared network, relu, adaptive depth (3 x 100 for n=256), all layers trained, one-hot inputs
#   pv_onehot_*  one network per variable, input -> 20 -> 20 -> output, Tanh, one-hot inputs (unknown -> 0), softmax,
#                train_hidden false / input / true
#   pv_paper_*   same with the paper code's encoding (1 input x*mask*2-1, unknown -> -1) and sigmoid output,
#                train_hidden input (= config_paper_code) / true
# Variants: train=sigma: surrogate {ratio_gen, ratio_train} x kl {full_cross, full_train}; train=delta: sigma_T = sigma_G,
# so all of them coincide with ratio_gen + full_cross (one job).
# 6 architectures x (2 x 4 + 2 x 1) = 60 jobs
#   bash launcher.sh diag --gputype v100 --param_grid grids/param_grid_diag.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[share_params:nh:activation:numberHiddenLayersG:train_hidden:input_encoding:binary_output]="true:null:null:-1:true:onehot:softmax;false:20:Tanh:1:false:onehot:softmax;false:20:Tanh:1:input:onehot:softmax;false:20:Tanh:1:true:onehot:softmax;false:20:Tanh:1:input:paper:sigmoid;false:20:Tanh:1:true:paper:sigmoid"
parametres[gen_order:train_order:surrogate:kl]="sigma:sigma:ratio_gen:full_cross;sigma:sigma:ratio_gen:full_train;sigma:sigma:ratio_train:full_cross;sigma:sigma:ratio_train:full_train;delta:sigma:ratio_gen:full_cross;delta:sigma:ratio_gen:full_train;delta:sigma:ratio_train:full_cross;delta:sigma:ratio_train:full_train;sigma:delta:ratio_gen:full_cross;delta:delta:ratio_gen:full_cross"
