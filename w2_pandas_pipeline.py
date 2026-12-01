import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df=pd.DataFrame(
    {
        "frame_id":[101,102,103,104,105,106,107,108],
        "sensor":['camera','camera','camera','camera','lidar','lidar','lidar','lidar'],
        "latency_ms": [100, 150, 999, 250, np.nan, 350, 400,np.nan],
        "temp_c":[30, 32, 31, 29, 28, 27, 26, 25]
    }
)
print(df.dtypes)
df.loc[df['latency_ms'] > 500, 'latency_ms'] = np.nan
group_mean= df.groupby("sensor")["latency_ms"].transform("mean")
df['latency_ms'] = df['latency_ms'].fillna(group_mean)
summary=df.groupby("sensor").agg(
    avg_latency=("latency_ms","mean"),
    max_latency=("latency_ms","max"),
    avg_temp=("temp_c","mean"),
)
X=df[["latency_ms", "temp_c"]].to_numpy()
X=np.ascontiguousarray(X)
assert not np.isnan(X).any(), "X still contains NaN values!"
print(df,summary,X.shape,X.dtype,X.flags["C_CONTIGUOUS"])
fig,ax=plt.subplots(figsize=(6,4))
x=np.arange(len(summary))
width=0.35
ax.bar(x-width/2, summary["avg_latency"],width=width,label="avg_latency")
ax.bar(x+width/2, summary["max_latency"],width=width,label="max_latency")
ax.set_xticks(x)
ax.set_xticklabels(summary.index)
ax.set_ylabel("Latency (ms)")
ax.legend()
fig.savefig("sensor_latency.png",dpi=150,bbox_inches="tight")
plt.close(fig)
