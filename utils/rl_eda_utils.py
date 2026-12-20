import math
import torch
from torch.nn import Parameter
import numpy as np




class OrderGenerator(torch.nn.Module):

    def __init__(self, device, nb_runs, size_pop, N):
        super(OrderGenerator, self).__init__()

        self.N = N
        self.nb_runs = nb_runs
        self.size_pop = size_pop
        self.device = device

        self.A = torch.tensor(np.triu(np.ones((self.nb_runs, size_pop, self.N, self.N)), k=1)).to(
            self.device).float()


    def get_order(self):

        with torch.no_grad():

            #order = torch.argsort(torch.rand(self.nb_runs, self.size_pop, self.N)).to(self.device)
            order = torch.argsort(torch.rand(self.nb_runs, self.size_pop, self.N, device=self.device), dim=-1)
            P = torch.nn.functional.one_hot(order, num_classes=self.N).float()
            mask = torch.transpose(P, 2, 3) @ self.A.float() @ P

        return order, mask

    def get_identity_order(self):

        # Fixed order (original order of the problem's dimensions) for every individual
        with torch.no_grad():

            order = torch.arange(self.N, device=self.device).repeat(self.nb_runs, self.size_pop, 1)
            mask = self.A.clone()

        return order, mask





class LinearCustom(torch.nn.Module):

    def __init__(self, nb_instances, channels, in_features, out_features, size_pop, batch_size=-1, bias=True):
        super(LinearCustom, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.channels = channels

        self.size_pop = size_pop

        self.weight = Parameter(torch.Tensor(nb_instances, self.in_features, out_features))

        if bias:
            self.bias = Parameter(torch.Tensor(nb_instances, out_features))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(2))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, data, order_variable=None):


        if (order_variable is not None):
            output = data @ self.weight
            output = (output + self.bias.unsqueeze(1)).squeeze(-1)

        else:
            output = data @ self.weight.unsqueeze(1)
            output = (output + self.bias.unsqueeze(1).unsqueeze(1)).squeeze(-1)


        return output

    def extra_repr(self):
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None
        )



class LinearPerVariable(torch.nn.Module):
    """Linear layer with its own weights for each variable (one network per variable, no parameter sharing).

    weight: (nb_instances, nb_vars, in_features, out_features), bias: (nb_instances, nb_vars, out_features).
    forward(data, order_variable):
        - generation (order_variable of shape (nb_instances, size_pop) gives the variable decoded by each individual):
          data (nb_instances, size_pop, in_features) -> (nb_instances, size_pop, out_features)
        - training (order_variable is None, all variables decoded at once):
          data (nb_instances, size_pop, nb_vars, in_features) -> (nb_instances, size_pop, nb_vars, out_features)
    """

    def __init__(self, nb_instances, nb_vars, in_features, out_features, bias=True):
        super(LinearPerVariable, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.nb_vars = nb_vars

        self.weight = Parameter(torch.Tensor(nb_instances, nb_vars, in_features, out_features))

        if bias:
            self.bias = Parameter(torch.Tensor(nb_instances, nb_vars, out_features))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        # U(-1/sqrt(in_features), 1/sqrt(in_features)), as the per-variable layers of the paper's code
        # (GoudetOlivier/RL-EDA, LinearCustom with shareParameters=False: weight (inst, vars, in, out), size(2) = in).
        # Not 1/sqrt(out_features): with 2n one-hot inputs, that saturates the tanh and gives peaked, context-dependent
        # initial conditionals.
        stdv = 1. / math.sqrt(self.in_features)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, data, order_variable=None):

        if order_variable is not None:
            runs = torch.arange(self.weight.size(0), device=data.device).unsqueeze(1).expand_as(order_variable)
            output = torch.einsum('rpi,rpio->rpo', data, self.weight[runs, order_variable])
            if self.bias is not None:
                output = output + self.bias[runs, order_variable]
        else:
            output = torch.einsum('rpvi,rvio->rpvo', data, self.weight)
            if self.bias is not None:
                output = output + self.bias.unsqueeze(1)

        return output

    def extra_repr(self):
        return 'nb_vars={}, in_features={}, out_features={}, bias={}'.format(
            self.nb_vars, self.in_features, self.out_features, self.bias is not None
        )



def normalize_train_hidden(value):
    """True / False / "input" from a bool or a string (hydra, argparse): true, false, input."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes"):
            return True
        if v in ("false", "0", "no"):
            return False
        if v == "input":
            return "input"
        raise ValueError("train_hidden must be true, false or input, not %r" % value)
    return bool(value)


class RL_EDA_generator(torch.nn.Module):
    """Ensemble of all the generators."""


    def __init__(self, data_shape, nh, size_pop,  numberHiddenLayersG=1,
                 device="cuda:0", cat_sizes=None, activation="Tanh", train_hidden=True, share_params=True,
                 input_encoding="onehot", binary_output="softmax", no_context=False):
        """Init the model.

        input_encoding (binary variables only; categorical variables always use the one-hot encoding):
            "onehot": 2 inputs per variable, one_hot(x) * 2 - 1 for a known variable, (0, 0) for an unknown one;
            "onehot01": max_cat inputs per variable, one_hot(x) in {0, 1} for a known variable, all 0 for an unknown one
                     (unlike "onehot", whose binary inputs are +-(1, -1), the first layer can then tell a known variable
                     from an unknown one independently of its value; for categorical variables, C >= 3, it is a linear
                     reparametrization of "onehot"; applies to every variable);
            "paper": 1 input per variable, x * mask * 2 - 1, i.e. +1 / -1 for a known x = 1 / 0 and -1 for an unknown
                     variable (code of the paper, GoudetOlivier/RL-EDA, binary problems).
        binary_output (binary variables only): "softmax" (2 logits per variable) or "sigmoid" (1 logit z,
            P(x=1) = sigmoid(z), code of the paper).

        share_params: if True, a single network whose input and hidden layers are shared by all variables, with one
        output head per variable (code of this repository, close to the share-params variant of the paper); if False,
        one independent network per variable (standard version of the paper).

        train_hidden: if True, the input and hidden layers are registered as sub-modules and trained with the output
        layer; if False, they are kept in plain Python lists, so that they stay at their random initialization and only
        the output layer is trained (behaviour of the original code of this repository); if "input", the input and
        output layers are trained and the hidden layers (nh -> nh) stay at their random initialization (behaviour of the
        paper's code, GoudetOlivier/RL-EDA, where the hidden layers are kept in a plain list).
        """
        super(RL_EDA_generator, self).__init__()
        self.no_context = bool(no_context)

        self.size_pop = size_pop

        nb_vars = data_shape[2]

        self.nb_vars = nb_vars
        self.batch_size = data_shape[0]
        
        if(activation == "Tanh"):
            self.activation = torch.nn.Tanh()
        elif(activation == "relu"):
            self.activation = torch.nn.ReLU()
        elif(activation == "gelu"):
            self.activation = torch.nn.GELU()
        elif(activation == "leaky_relu"):
            self.activation = torch.nn.LeakyReLU(negative_slope=0.01)

        self.sizes = cat_sizes

        self.max_cat_size = max(cat_sizes)
        if input_encoding not in ("onehot", "onehot01", "paper"):
            raise ValueError("input_encoding must be onehot, onehot01 or paper, not %r" % input_encoding)
        self.onehot01 = input_encoding == "onehot01"
        if binary_output not in ("softmax", "sigmoid"):
            raise ValueError("binary_output must be softmax or sigmoid, not %r" % binary_output)
        binary = self.max_cat_size == 2
        self.paper_input = binary and input_encoding == "paper"
        self.n_out = 1 if (binary and binary_output == "sigmoid") else self.max_cat_size   # logits per variable
        size_data_input = (1 if self.paper_input else self.max_cat_size) * self.nb_vars
        output_dim = self.n_out

        self.device = device

        output_dim = output_dim * nb_vars
        index_variables = torch.arange(nb_vars).to(device)

        self.tensor_index_variables = index_variables.unsqueeze(0).unsqueeze(0).unsqueeze(3).unsqueeze(4).repeat([data_shape[0],size_pop,1,1,self.n_out])


        # Input and hidden layers: trained only if registered in a ModuleList
        #   train_hidden=True: input + hidden ; "input": input only ; False: none (the output layer is always trained)
        train_hidden = normalize_train_hidden(train_hidden)
        self.train_hidden = train_hidden
        self.share_params = share_params
        self.list_input_layer = torch.nn.ModuleList() if train_hidden in (True, "input") else []
        self.list_hidden_layer = torch.nn.ModuleList() if train_hidden is True else []

        if share_params:
            self.list_input_layer.append(LinearCustom(data_shape[0], nb_vars, size_data_input, nh, size_pop))
            for i in range(numberHiddenLayersG):
                self.list_hidden_layer.append(LinearCustom(data_shape[0], nb_vars, nh, nh, size_pop))

            # The output layer is always trained
            self.output_layer = LinearCustom(data_shape[0], nb_vars, nh, output_dim, size_pop)

        else:
            self.list_input_layer.append(LinearPerVariable(data_shape[0], nb_vars, size_data_input, nh))
            for i in range(numberHiddenLayersG):
                self.list_hidden_layer.append(LinearPerVariable(data_shape[0], nb_vars, nh, nh))

            # The output layer is always trained
            self.output_layer = LinearPerVariable(data_shape[0], nb_vars, nh, self.n_out)



    def encode_onehot(self, data):
        # one-hot of the values, in {-1, +1} ("onehot") or {0, 1} ("onehot01"); multiplied by the mask by the caller
        oh = torch.nn.functional.one_hot(data.long(), self.max_cat_size).float()
        return oh if self.onehot01 else oh * 2 - 1

    def forward(self, data, mask_input , order_variables=None):

        if self.no_context:
            # control: every conditional sees an empty context (product model learned by the same surrogate)
            mask_input = torch.zeros_like(mask_input)

        if (order_variables is not None):

            if self.paper_input:
                data_input = data * mask_input * 2 - 1
            else:
                data_input_tmp = self.encode_onehot(data)
                data_input = data_input_tmp * mask_input.unsqueeze(3)
                data_input = data_input.view(data_input.size()[0], data_input.size()[1], -1)

            out = self.list_input_layer[0](data_input, order_variables)
            out = self.activation(out)

            for idx, hidden_layer in enumerate(self.list_hidden_layer):
                out = hidden_layer(out, order_variables)
                out = self.activation(out)

            output = self.output_layer(out, order_variables)

            if self.share_params:
                output = output.view(self.batch_size,self.size_pop,self.nb_vars,  self.n_out)
                output = torch.gather(output, 2, order_variables.unsqueeze(2).unsqueeze(3).repeat([1,1,1,self.n_out])).squeeze(2)

        else:

            data = data.unsqueeze(2).repeat(1, 1, self.nb_vars, 1)

            
            if self.paper_input:
                data_input = data * torch.transpose(mask_input, 2, 3) * 2 - 1
            else:
                data_input_tmp = self.encode_onehot(data)
                data_input = data_input_tmp * torch.transpose(mask_input, 2,3).unsqueeze(4)
                data_input = data_input.view(data_input.size()[0], data_input.size()[1], data_input.size()[2], -1)

            out = self.list_input_layer[0](data_input)
            out = self.activation(out)

            for idx, hidden_layer in enumerate(self.list_hidden_layer):
                out = hidden_layer(out)
                out = self.activation(out)

            output = self.output_layer(out)

            if self.share_params:
                output = output.view(self.batch_size, self.size_pop, self.nb_vars, self.nb_vars, self.n_out)
                output = torch.gather(output, 3, self.tensor_index_variables).squeeze(3)

        if self.n_out == 1:   # binary_output="sigmoid": (P(x=0), P(x=1)) = (1 - sigmoid(z), sigmoid(z))
            p1 = torch.sigmoid(output)
            output = torch.cat([1 - p1, p1], -1)
        else:
            output = torch.softmax(output ,  -1)

        return output

    def reset_parameters(self):

        self.list_input_layer[0].reset_parameters()
        self.list_input_layer[0].to(self.device)

        self.output_layer.reset_parameters()

        for hidden_layer in self.list_hidden_layer:
            hidden_layer.reset_parameters()
            hidden_layer.to(self.device)
            






