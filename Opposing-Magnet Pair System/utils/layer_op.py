import torch
from collections.abc import Iterable

def print_paras(model, layer_names=None):
    '''
    输出指定层的相关参数
    '''
    if layer_names is None:
        for name, parms in model.named_parameters():
            if "cali" in name:
                continue
            elif "bn" in name:
                print('-->name:', name, parms[0:3])
            elif "conv" in name and "weight" in name:
                print('-->name:', name, parms[0][0][0])
            elif "conv" in name and "bias" in name:
                print('-->name:', name, parms[0:3])
        return
    for name, parms in model.named_parameters():
        if not isinstance(layer_names, Iterable):
            layer_names = [layer_names]
        if name in layer_names:
            print('-->name:', name)
            print('-->para:', parms[0])
            print('-->grad_requirs:', parms.requires_grad)
            if parms.requires_grad == False:
                continue
            if "bias" in name:
                print('-->grad_value:',parms.grad)
            else:
                print('-->grad_value:',parms.grad[0])
            print("==="*20)
    print("****"*20)

def transfer_state_dict(pretrained_dict, model_dict):
    # state_dict2 = {k: v for k, v in save_model.items() if k in model_dict.keys()}
    state_dict = {}
    for k, v in pretrained_dict.items():
        if k in model_dict.keys():
            # state_dict.setdefault(k, v)
            state_dict[k] = v
        else:
            print("Missing key(s) in state_dict :{}".format(k))
    return state_dict

def transfer_model(pretrained_file, model, device):
   
    pretrained_dict = torch.load(pretrained_file, map_location=device).get("model_state_dict")
    model_dict = model.state_dict()  # get model dict
    pretrained_dict = transfer_state_dict(pretrained_dict, model_dict)  

    model_dict.update(pretrained_dict)  
    model.load_state_dict(model_dict)
    return model
 
 
def set_freeze_by_names(model, layer_names, freeze=True):
    if not isinstance(layer_names, Iterable):
        layer_names = [layer_names]
    for name, child in model.named_children():
        if name not in layer_names:
            continue
        for param in child.parameters():
            param.requires_grad = not freeze
            
def freeze_by_names(model, layer_names):
    set_freeze_by_names(model, layer_names, True)
 
def unfreeze_by_names(model, layer_names):
    set_freeze_by_names(model, layer_names, False)
 
def set_freeze_by_idxs(model, idxs, freeze=True):
    if not isinstance(idxs, Iterable):
        idxs = [idxs]
    num_child = len(list(model.children()))
    idxs = tuple(map(lambda idx: num_child + idx if idx < 0 else idx, idxs))
    for idx, child in enumerate(model.children()):
        if idx not in idxs:
            continue
        for param in child.parameters():
            param.requires_grad = not freeze
            
def freeze_by_idxs(model, idxs):
    set_freeze_by_idxs(model, idxs, True)
 
def unfreeze_by_idxs(model, idxs):
    set_freeze_by_idxs(model, idxs, False)