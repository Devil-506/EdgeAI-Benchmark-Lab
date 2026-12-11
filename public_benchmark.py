import json
import numpy as np,torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from main import measure

def run(epochs=25):
    torch.manual_seed(42);torch.set_num_threads(1)
    x,y=load_digits(return_X_y=True)
    a,b,c,d=train_test_split(x/16.,y,stratify=y,test_size=.25,random_state=42)
    X=torch.tensor(a,dtype=torch.float32);Y=torch.tensor(c,dtype=torch.long);T=torch.tensor(b,dtype=torch.float32)
    m=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    for _ in range(epochs):
        for idx in torch.randperm(len(Y)).split(64):
            opt.zero_grad();l=nn.functional.cross_entropy(m(X[idx]),Y[idx]);l.backward();opt.step()
    m.eval();q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8)
    with torch.inference_mode():
        p=m(T).argmax(1).numpy();z=q(T).argmax(1).numpy()
    return {"dataset":"scikit-learn load_digits (UCI optical handwritten digits subset)","train_n":len(c),"test_n":len(d),"fp32_accuracy":float(accuracy_score(d,p)),"int8_accuracy":float(accuracy_score(d,z)),"prediction_agreement":float(np.mean(p==z)),"fp32_benchmark":measure(m,T[:1],200),"int8_benchmark":measure(q,T[:1],200),"torch":torch.__version__,"engine":torch.backends.quantized.engine,"limitation":"Nonmedical benchmark, random split of bundled UCI subset, CPU host only."}
if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
