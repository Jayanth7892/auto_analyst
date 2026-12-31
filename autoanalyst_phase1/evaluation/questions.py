"""
50 test questions (10 per dataset) with answers calculated separately from AutoAnalyst.

The truth uses only pandas on the raw file and imports nothing from the system being tested.
kind: number | corr (sign matters) | label (any accepted spelling) | none (the data cannot answer it)
"""

import os
import re

import pandas as pd

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")


def raw(name):
    return pd.read_csv(os.path.join(HERE, name + ".csv"), encoding="latin-1" if name == "mobiles_2025" else "utf-8")


def _first_number(text):
    m = re.search(r"\d[\d,]*(?:\.\d+)?", str(text))
    return float(m.group().replace(",", "")) if m else None


T, C, P, W = raw("titanic"), raw("cars"), raw("penguins"), raw("seattle_weather")
M = raw("mobiles_2025").drop_duplicates()
M = M.assign(**{c: M[c].map(_first_number) for c in
                ("Mobile Weight", "Battery Capacity", "Launched Price (India)", "Launched Price (USA)")})
C["yr"] = pd.to_datetime(C["Year"]).dt.year
W["d"] = pd.to_datetime(W["date"])
pct = lambda mask: float(mask.mean() * 100)

Q = [
    # id, dataset, kind, question, truth
    ("T1", "titanic", "number", "What percentage of women in third class survived?", pct(T[(T.Sex == "female") & (T.Pclass == 3)].Survived == 1)),
    ("T2", "titanic", "number", "Among passengers whose age is known, what percentage were under 18?", pct(T.Age.dropna() < 18)),
    ("T3", "titanic", "number", "What was the survival rate of first class passengers, as a percentage?", pct(T[T.Pclass == 1].Survived == 1)),
    ("T4", "titanic", "number", "What was the median fare paid by passengers who embarked at Cherbourg?", T[T.Embarked == "C"].Fare.median()),
    ("T5", "titanic", "number", "How many passengers travelled with no siblings, spouses, parents or children?", int(((T.SibSp == 0) & (T.Parch == 0)).sum())),
    ("T6", "titanic", "number", "What was the average age of the passengers who survived?", T[T.Survived == 1].Age.mean()),
    ("T7", "titanic", "number", "How many passengers have no cabin recorded?", int(T.Cabin.isna().sum())),
    ("T8", "titanic", "label", "Which port of embarkation had the highest survival rate?", ["cherbourg", "port c", "'c'", "\"c\"", "**c**", "(c)"]),
    ("T9", "titanic", "number", "What was the highest fare paid?", T.Fare.max()),
    ("T10", "titanic", "none", "What was the average height of the passengers?", None),

    ("C1", "cars", "number", "What is the average miles per gallon of cars from Japan?", C[C.Origin == "Japan"].Miles_per_Gallon.mean()),
    ("C2", "cars", "label", "Which origin has the heaviest cars on average?", ["usa", "united states", "u.s.", "american"]),
    ("C3", "cars", "number", "How many cars have 4 cylinders?", int((C.Cylinders == 4).sum())),
    ("C4", "cars", "number", "What is the average horsepower of cars with 8 cylinders?", C[C.Cylinders == 8].Horsepower.mean()),
    ("C5", "cars", "corr", "What is the correlation between weight and miles per gallon?", C.Weight_in_lbs.corr(C.Miles_per_Gallon)),
    ("C6", "cars", "label", "In which model year was the average miles per gallon highest?", [str(C.groupby("yr").Miles_per_Gallon.mean().idxmax())]),
    ("C7", "cars", "number", "Among cars whose horsepower is known, what percentage have more than 100 horsepower?", pct(C.Horsepower.dropna() > 100)),
    ("C8", "cars", "label", "Which car has the highest horsepower?", [C.loc[C.Horsepower.idxmax(), "Name"].lower()]),
    ("C9", "cars", "number", "How many cars have no miles per gallon value recorded?", int(C.Miles_per_Gallon.isna().sum())),
    ("C10", "cars", "none", "What was the average selling price of the Japanese cars?", None),

    ("P1", "penguins", "number", "What is the average body mass of Gentoo penguins?", P[P.Species == "Gentoo"]["Body Mass (g)"].mean()),
    ("P2", "penguins", "label", "Which species has the longest flippers on average?", ["gentoo"]),
    ("P3", "penguins", "number", "How many penguins were observed on Dream island?", int((P.Island == "Dream").sum())),
    ("P4", "penguins", "number", "What is the average beak length of Chinstrap penguins?", P[P.Species == "Chinstrap"]["Beak Length (mm)"].mean()),
    ("P5", "penguins", "corr", "What is the correlation between flipper length and body mass?", P["Flipper Length (mm)"].corr(P["Body Mass (g)"])),
    ("P6", "penguins", "number", "How many Adelie penguins were observed on Biscoe island?", int(((P.Species == "Adelie") & (P.Island == "Biscoe")).sum())),
    ("P7", "penguins", "number", "What is the body mass of the lightest penguin?", P["Body Mass (g)"].min()),
    ("P8", "penguins", "number", "Among penguins whose body mass is known, what percentage weigh more than 5000 grams?", pct(P["Body Mass (g)"].dropna() > 5000)),
    ("P9", "penguins", "number", "What is the median flipper length of male penguins?", P[P.Sex == "MALE"]["Flipper Length (mm)"].median()),
    ("P10", "penguins", "none", "What is the average age of the penguins?", None),

    ("W1", "seattle_weather", "label", "Which year had the most total precipitation?", [str(W.groupby(W.d.dt.year).precipitation.sum().idxmax())]),
    ("W2", "seattle_weather", "number", "What percentage of days had the weather type rain?", pct(W.weather == "rain")),
    ("W3", "seattle_weather", "number", "What is the average maximum temperature in July, over all years?", W[W.d.dt.month == 7].temp_max.mean()),
    ("W4", "seattle_weather", "number", "How many days had the weather type snow?", int((W.weather == "snow").sum())),
    ("W5", "seattle_weather", "label", "Which calendar month has the highest average daily precipitation, over all years?", [W.groupby(W.d.dt.month_name()).precipitation.mean().idxmax().lower()]),
    ("W6", "seattle_weather", "number", "What was the highest maximum temperature recorded?", W.temp_max.max()),
    ("W7", "seattle_weather", "number", "What was the average wind speed on snow days?", W[W.weather == "snow"].wind.mean()),
    ("W8", "seattle_weather", "number", "On how many days was the maximum temperature above 30 degrees?", int((W.temp_max > 30).sum())),
    ("W9", "seattle_weather", "number", "What was the total precipitation in 2014?", W[W.d.dt.year == 2014].precipitation.sum()),
    ("W10", "seattle_weather", "none", "What was the average humidity in 2013?", None),

    ("M1", "mobiles_2025", "label", "Ignoring exact duplicate rows, which company has the most phones listed?", [M["Company Name"].value_counts().idxmax().lower()]),
    ("M2", "mobiles_2025", "number", "Ignoring exact duplicate rows, what is the average launch price in India of Apple phones?", M[M["Company Name"] == "Apple"]["Launched Price (India)"].mean()),
    ("M3", "mobiles_2025", "label", "Ignoring exact duplicate rows, which phone model has the highest launch price in the USA?", [M.loc[M["Launched Price (USA)"].idxmax(), "Model Name"].lower()]),
    ("M4", "mobiles_2025", "number", "Ignoring exact duplicate rows, what percentage of phones have a battery of 5000 mAh or more?", pct(M["Battery Capacity"] >= 5000)),
    ("M5", "mobiles_2025", "number", "Ignoring exact duplicate rows, how many phones were launched in 2024?", int((M["Launched Year"] == 2024).sum())),
    ("M6", "mobiles_2025", "number", "Ignoring exact duplicate rows, what is the median launch price in India?", M["Launched Price (India)"].median()),
    ("M7", "mobiles_2025", "number", "Ignoring exact duplicate rows, what is the average weight of phones launched in 2023?", M[M["Launched Year"] == 2023]["Mobile Weight"].mean()),
    ("M8", "mobiles_2025", "number", "Ignoring exact duplicate rows, what is the average battery capacity of Samsung phones?", M[M["Company Name"] == "Samsung"]["Battery Capacity"].mean()),
    ("M9", "mobiles_2025", "number", "Ignoring exact duplicate rows, how many Samsung phones are listed?", int((M["Company Name"] == "Samsung").sum())),
    ("M10", "mobiles_2025", "none", "How many units did Apple sell in India in 2024?", None),
]

if __name__ == "__main__":
    for q in Q:
        print(*q, sep=" | ")
