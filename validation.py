import torch,numpy as np,platform
from torch import nn
from main import model,measure

def evaluate():
    torch.set_num_threads(1);m=model()
    q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8)
    runs=[]
    for batch in (1,8,32):
        torch.manual_seed(123+batch);x=torch.randn(batch,64)
        with torch.inference_mode():
            error=float((m(x)-q(x)).abs().max())
        for trial in range(3):
            # Alternate order to reduce systematic first-model timing bias.
            if trial%2: b=measure(q,x,150);a=measure(m,x,150)
            else: a=measure(m,x,150);b=measure(q,x,150)
            runs.append({'batch':batch,'trial':trial,'fp32':a,'int8':b,'max_abs_output_delta':error,'median_speed_ratio':a['median_ms']/b['median_ms']})
    return {'cpu_architecture':platform.machine(),'python':platform.python_version(),'torch':torch.__version__,'quantized_engine':torch.backends.quantized.engine,'threads':1,'warmup_iterations':20,'timed_iterations':150,'runs':runs,'warning':'Host-dependent timing of an untrained MLP; not Raspberry Pi performance or task accuracy.'}

if __name__=='__main__':
    import json
    print(json.dumps(evaluate(),indent=2,allow_nan=False))
