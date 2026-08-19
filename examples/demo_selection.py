import numpy as np, urllib.request, csv, io
from pharmode.models.selector import ModelSelector

url = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "master/csv/datasets/Indometh.csv")
raw = urllib.request.urlopen(url).read().decode()
rows = [r for r in csv.DictReader(io.StringIO(raw)) if r["Subject"] == "3"]
t = np.array([float(r["time"]) for r in rows])
c = np.array([float(r["conc"]) for r in rows])

print(ModelSelector(t, c, dose=25.0, route="iv").select().summary())