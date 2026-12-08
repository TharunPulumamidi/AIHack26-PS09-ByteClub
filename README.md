# Engine Pulse — PS-09

**Team:** ByteClub  
**Team lead:** [D krishna koushik, 25ATA05286, GPCET]  
**Team members:** [P Tharun Kumar, 25ATA05415, GPCET]
[B.Syam Kumar , 25ATA05404, GPCET]
[S.Jagadish, 25ATA05050, GPCET]
[G.Mouna varshini, 25ATA05004, GPCET]
[P Venkata Jahnavi, 25ATA05214, GPCET]
[Ilaiya sree, 26ATA05l26, GPCET]
[Afifa , 25ATA05052, GPCET]

Engine Pulse uses simulated aircraft engine sensor data to estimate how many
operating cycles each engine has left. The dashboard ranks engines for inspection
and shows sensor trends, estimated ranges, and warnings during a cycle-by-cycle replay.

## How it works

```mermaid
flowchart TD
    A[NASA FD001 sensor data] --> B[Clean and smooth sensor readings]
    B --> C[Predict remaining operating cycles]
    C --> D[Rank engines and flag inspections]
    C --> E[Show estimates and replay in Streamlit]
```

## Dataset

Download [NASA C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
Extract the ZIP and place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt`
directly inside a folder named `data`.

## Run on Windows

Open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\train_model.py
.\.venv\Scripts\python.exe -m streamlit run .\app.py
```

Open the Local URL shown in the terminal.

## Evaluation

See [the test report](docs/TEST_REPORT.md) for FD001 RMSE, NASA scores,
early-warning results, CPU timing, and the sensor stress test.
