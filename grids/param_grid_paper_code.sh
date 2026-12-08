#!/bin/bash
# Effect of the paper code's model choices, paper variant (ratio_gen + exact KL, ctx cross), adv=ties, NK n=256 K=4, one seed,
# to run with  --config config_paper_standard  (one network per variable, input -> 20 -> 20 -> output, Tanh):
#   4 order configurations x train_hidden {false, input, true} x input_encoding {onehot, paper} x binary_output {softmax, sigmoid}
#   = 48 jobs. (input, paper, sigmoid) = config_paper_code = closest to GoudetOlivier/RL-EDA.
#   bash launcher.sh paper_code --gputype v100 --config config_paper_standard --param_grid grids/param_grid_paper_code.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv:surrogate:kl1_est:kl1_ctx]="ties:ratio_gen:exact:cross"
parametres[gen_order:train_order]="sigma:sigma;delta:sigma;sigma:delta;delta:delta"
parametres[train_hidden]="false;input;true"
parametres[input_encoding]="onehot;paper"
parametres[binary_output]="softmax;sigmoid"
