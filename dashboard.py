import streamlit as st
from portfolio_ui import intro,evidence_panel
from validation import evaluate as extended_evaluate
import pandas as pd
import platform,json
from main import benchmark
st.set_page_config(page_title="EdgeAI Benchmark Lab",page_icon="⚙️",layout="wide")
st.title("EdgeAI Benchmark Lab")
st.caption("EDGE INFERENCE / CPU BENCHMARK")
st.info("Actual measurements on the host executing this app, not a Raspberry Pi benchmark. Random model; output agreement is not task accuracy.")
intro("Edge inference performance console","Configure iterations → measure FP32 and INT8 → compare trade-offs")
n=st.sidebar.slider("Timed iterations",20,1000,200,20)
st.sidebar.write("Warmup: 20 iterations • Batch: 1 • Threads: 1")
if st.button("Run CPU benchmark",type="primary"):
    with st.spinner("Measuring both model formats"):
        st.session_state["results"]={**benchmark(n),"iterations":n,"host":platform.machine(),"python":platform.python_version()}
if "results" in st.session_state:
    st.header("Results")
    r=st.session_state["results"]
    df=pd.DataFrame({"FP32":r["fp32"],"INT8":r["int8"]}).T
    a,b,c=st.columns(3)
    a.metric("Median latency ratio FP32/INT8",f"{r['fp32']['median_ms']/r['int8']['median_ms']:.2f}×")
    b.metric("Serialized size ratio",f"{r['fp32']['serialized_state_bytes']/r['int8']['serialized_state_bytes']:.2f}×")
    c.metric("Max absolute output delta",f"{r['max_abs_output_delta']:.6f}")
    st.caption(f"Measured on {r['host']} | Python {r['python']} | {r['iterations']} timed iterations")
    ratio=r["fp32"]["median_ms"]/r["int8"]["median_ms"]
    st.write("INT8 was faster in this measurement." if ratio>1 else "INT8 did not reduce median latency in this measurement.")
    st.caption("A smaller serialized state does not guarantee faster inference.")
    st.subheader("Latency (milliseconds)")
    st.bar_chart(df[["median_ms","p95_ms"]])
    st.subheader("Serialized state size (bytes)")
    st.bar_chart(df[["serialized_state_bytes"]])
    st.dataframe(df)
    st.download_button("Export measurement JSON",json.dumps(r,indent=2),"benchmark.json","application/json")

evidence_panel(extended_evaluate)
