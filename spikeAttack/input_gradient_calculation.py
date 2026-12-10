import torch
import numpy as np
import torch.nn.functional as F

from cost_aware_objective import forward_with_cost_aware_spike_tracking
from tco_objective import forward_with_tco_spike_tracking


class _IdentityInput(torch.nn.Module):
    def forward(self, x):
        return x


def _is_spike_objective(objective):
    return objective in (
        "spike_max",
        "tw_early",
        "temporal_compression",
        "temporal_compression_norm",
        "layer_balanced_temporal_compression",
        "cost_aware_spike",
        "cost_aware_spike_hybrid",
    )


def _forward_with_total_spike_tracking(mod, x):
    total_spikes = x.new_tensor(0.0)
    orig_act = mod.act_func

    def tracked_act(mem_thr, last_spike):
        out = orig_act(mem_thr, last_spike)
        nonlocal total_spikes
        total_spikes = total_spikes + out.sum()
        return out

    mod.act_func = tracked_act
    try:
        logits = mod(x)
    finally:
        mod.act_func = orig_act
    return logits, total_spikes


def _vgg5_spike_loss_from_counts(mod, spike_form):
        if not hasattr(mod, "spike_count"):
            raise ValueError("spike_count not found; spike forms eq8/eq9 require VGG5 SNN path")
        counts = []
        for _, v in sorted(mod.spike_count.items()):
            if torch.is_tensor(v):
                counts.append(v.reshape(v.size(0), -1))
        if len(counts) == 0:
            raise ValueError("spike_count is empty")
        s = torch.cat(counts, dim=1)
        t_steps = float(mod.timesteps)
        if spike_form == 'eq8':
            # Eq.(8): sum_n (sum_t O_n(t) - T)^2
            return torch.pow(s - t_steps, 2).sum()
        if spike_form == 'eq9':
            # Eq.(9): sum_n tanh((sum_t O_n(t))/T)
            return torch.tanh(s / t_steps).sum()
        # Eq.(7): sum_n sum_t O_n(t)
        return s.sum()


def inp_grad_calc(
        x,
        labels,
        model,
        loss_func,
        objective='spike_max',
        spike_form='eq7',
        cost_lambda=1.0,
        cost_type='dense',
        tw_gamma=1.0,
):
        """
        Calculates the gradient of error with respect to input (del_loss/del_input)
        :param x: input
        :param labels: The labels used to calculate the loss or error
        :param model: Source model
        :loss_func: Loss function used to calculate the error or loss
        :param tw_gamma: gamma for objective=tw_early (and unused otherwise)
        """
        inputs = x.clone().detach()
        inputs.requires_grad_(True)
        inputs.grad = None       
        if model.module.type=='SNN' and hasattr(model.module, "grad_mem1") and hasattr(model.module, "features"):
            #----------------------------------------------------------------------------
            # preprocessing: conv1 weight matrix rotated by 180
            ############################################################################
            out_channel = model.module.features[0].weight.size()[0] # 64
            in_channel = model.module.features[0].weight.size()[1] # 3
            weight_new = np.zeros((model.module.features[0].weight.size()))
            for i in range(out_channel):
                for j in range(in_channel):
                    weight_new[i,j,0,0:] = np.flip(model.module.features[0].weight.detach().cpu().numpy()[i,j,2,0:])
                    weight_new[i,j,1,0:] = np.flip(model.module.features[0].weight.detach().cpu().numpy()[i,j,1,0:])
                    weight_new[i,j,2,0:] = np.flip(model.module.features[0].weight.detach().cpu().numpy()[i,j,0,0:])
            weight_new = np.transpose(weight_new,(1,0,2,3))
            weight_rotate = torch.from_numpy(weight_new).float().cuda()
            
            output, input_spike_count, total_spike_count, grad_mem_conv1 = model(inputs,0, True)
            output = output/model.module.timesteps
        elif model.module.type=='SNN':
            # Generic SNN fallback (e.g., RESNET20/VGG11 hybrid paths).
            mod = model.module
            orig_input_layer = getattr(mod, "input_layer", None)
            if _is_spike_objective(objective) and orig_input_layer is not None:
                mod.input_layer = _IdentityInput()
                if objective == "temporal_compression":
                    output, spike_loss = forward_with_tco_spike_tracking(mod, inputs)
                elif objective == "tw_early":
                    output, spike_loss = forward_with_tco_spike_tracking(
                        mod, inputs, gamma=float(tw_gamma)
                    )
                elif objective == "temporal_compression_norm":
                    output, spike_loss = forward_with_tco_spike_tracking(mod, inputs, normalized=True)
                elif objective == "layer_balanced_temporal_compression":
                    output, spike_loss = forward_with_tco_spike_tracking(
                        mod, inputs, layer_balanced=True
                    )
                elif objective == "cost_aware_spike":
                    output, spike_loss = forward_with_cost_aware_spike_tracking(
                        mod, inputs, cost_lambda=cost_lambda, cost_type=cost_type
                    )
                elif objective == "cost_aware_spike_hybrid":
                    output, spike_loss = forward_with_cost_aware_spike_tracking(
                        mod, inputs, cost_lambda=cost_lambda, include_spike=True, cost_type=cost_type
                    )
                else:
                    output, spike_loss = _forward_with_total_spike_tracking(mod, inputs)
            else:
                output = model(inputs)
                spike_loss = None
            if _is_spike_objective(objective) and spike_loss is not None:
                error = spike_loss
            elif _is_spike_objective(objective):
                raise ValueError(
                    "objective={} requires hybrid SNN with input_layer (VGG_SNN_STDB / "
                    "RESNET_SNN_STDB).".format(objective)
                )
            else:
                error = loss_func(output, labels)
            error.backward()
            if inputs.grad is None:
                raise RuntimeError(
                    "inp_grad_calc: inputs.grad is None for objective={}".format(objective)
                )
            if float(inputs.grad.abs().sum().item()) <= 0.0:
                raise RuntimeError(
                    "inp_grad_calc: grad abs sum is 0 for objective={}".format(objective)
                )
            inp_grad = inputs.grad.data
            if _is_spike_objective(objective) and orig_input_layer is not None:
                mod.input_layer = orig_input_layer
            inputs.requires_grad_(False)
            inputs.grad = None
            model.module.zero_grad()
            return inp_grad
        elif model.module.type == 'ANN':
            output = model(inputs)
            
        if model.module.type == 'SNN' and objective in (
            'tw_early',
            'temporal_compression',
            'temporal_compression_norm',
            'layer_balanced_temporal_compression',
            'cost_aware_spike',
            'cost_aware_spike_hybrid',
        ):
            raise ValueError(
                "{} is supported for hybrid SNN (VGG11/RESNET20) only, "
                "not the native VGG5 grad_mem1 path. Use --arch VGG11 or RESNET20."
                .format(objective)
            )
        if model.module.type == 'SNN' and objective == 'spike_max':
            # VGG5 SpikeAttack objectives: Eq.(7)/(8)/(9)
            error = _vgg5_spike_loss_from_counts(model.module, spike_form)
        else:
            error = loss_func(output, labels)
        error.backward()        
        if model.module.type=='SNN':
            grad_mem_conv1 = model.module.grad_mem1
            # del_loss/del_input = conv(del_loss/del_conv1, W_conv1(180rotated))
            inp_grad = F.conv2d(grad_mem_conv1, weight_rotate, padding=1)
        elif model.module.type=='ANN':
            inp_grad = inputs.grad.data
        # reset        
        inputs.requires_grad_(False)
        inputs.grad = None
        model.module.zero_grad()
        return inp_grad
