import argparse,io,json,time,torch,numpy as np
from torch import nn

def model():
    torch.manual_seed(42);return nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,4)).eval()
def bytes_of(m):
    b=io.BytesIO();torch.save(m.state_dict(),b);return b.tell()
def measure(m,x,n=200):
    if n<1: raise ValueError('iterations must be positive')
    with torch.inference_mode():
        for _ in range(20):m(x)
        times=[]
        for _ in range(n):
            t=time.perf_counter_ns();m(x);times.append((time.perf_counter_ns()-t)/1e6)
    return {'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),'serialized_state_bytes':bytes_of(m)}
def benchmark(n=200):
    torch.set_num_threads(1);m=model();x=torch.randn(1,64);q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8)
    with torch.inference_mode(): error=float((m(x)-q(x)).abs().max())
    return {'fp32':measure(m,x,n),'int8':measure(q,x,n),'max_abs_output_delta':error,'device':'CPU','threads':1,'batch':1}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--iterations',type=int,default=200);p.add_argument('--export-onnx',action='store_true');a=p.parse_args();print(json.dumps(benchmark(a.iterations),indent=2))
    if a.export_onnx: torch.onnx.export(model(),torch.zeros(1,64),'model.onnx',input_names=['features'],output_names=['scores'],opset_version=17,dynamo=False)
