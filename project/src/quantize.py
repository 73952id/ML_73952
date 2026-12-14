"""Static INT8 feature/classifier quantization with train-only calibration."""
import copy
import torch
from torch.ao.quantization import QConfigMapping,get_default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx,convert_fx

from .model import NormalizedNetwork


def static_int8(model,calibration_loader):
    if 'fbgemm' not in torch.backends.quantized.supported_engines:
        raise RuntimeError('This deployment targets Intel/AMD CPU with the fbgemm backend.')
    torch.backends.quantized.engine='fbgemm'
    model.eval()
    sample=torch.zeros(1,1,64,216)
    mapping=QConfigMapping().set_global(get_default_qconfig('fbgemm'))
    prepared=prepare_fx(copy.deepcopy(model.network).eval(),mapping,(sample,))
    with torch.inference_mode():
        for batch in calibration_loader:
            x=batch[0] if isinstance(batch,(tuple,list)) else batch
            prepared(model.normalize(x))
    converted=convert_fx(prepared).eval()
    return NormalizedNetwork(converted,model.mean.clone(),model.std.clone()).eval()
