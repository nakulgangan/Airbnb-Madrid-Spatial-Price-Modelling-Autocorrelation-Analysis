# 🏠 Airbnb Madrid — Spatial Price Modelling

> **MSc Geographic Data Science · University of Liverpool · September 2024**

Spatial econometrics study of 10,000+ Airbnb listings across Madrid's 21 districts. Applied Kernel Density Estimation, IDW interpolation, and spatial lag regression to model price surfaces and quantify neighbourhood-level price dependencies.

---

## 📌 Project Overview

This project investigates **what drives Airbnb price variation across Madrid** using a suite of spatial analysis methods. Key findings include significant spatial autocorrelation (Moran's I = 0.72), sharp price gradients between central and peripheral districts, and evidence that OLS regression substantially underperforms a spatial lag model.

The methods are directly transferable to **contaminated land risk assessment** and other spatial planning contexts where neighbourhood-level dependencies are critical.

---

## 🛠️ Tools & Technologies

| Tool | Purpose |
|------|---------|
| **ArcGIS Pro** | KDE surfaces, IDW interpolation, choropleth mapping |
| **QGIS** | Spatial weights matrix, LISA cluster maps |
| **Python** | Data cleaning, spatial lag regression (PySAL), visualisation |
| **pandas / geopandas** | Tabular + spatial data wrangling |
| **PySAL (libpysal, spreg)** | Spatial autocorrelation, Moran's I, spatial lag model |

---

## 📊 Key Results

| Metric | Value |
|--------|-------|
| Total listings analysed | 10,847 |
| Median nightly price | €89 |
| Price range | €18 – €650+ |
| Global Moran's I | **0.72** (p<0.001) |
| Spatial lag model R² | **0.68** vs OLS R² = 0.52 |
| Spatial lag coefficient ρ | **0.61** (p<0.001) |

---

## 🗺️ District Price Zones

| Zone | Districts | Median Price |
|------|-----------|-------------|
| Premium Core | Salamanca, Centro, Chamberí | €175–€242 |
| Mid-Premium | Retiro, Chamartín | €134–€148 |
| Mid-Market | Arganzuela, Usera | €78–€98 |
| Budget | Vallecas, Carabanchel, Moratalaz | €51–€62 |

---

## 📐 Methodology Summary

### 1. Kernel Density Estimation (KDE)
- Bandwidth: 500m
- Identifies listing density hot-spots in Centro, Malasaña, Salamanca
- Output: continuous price-density raster used for visual interpretation

### 2. IDW Interpolation
- Power = 2
- Interpolates price across the full city extent
- Allows comparison with KDE surface to identify price-density mismatches

### 3. Spatial Weights Matrix (W)
- Queen contiguity weights across 21 districts
- Row-standardised
- Built using `libpysal.weights.Queen.from_dataframe()`

### 4. Global Moran's I
```python
from libpysal.weights import Queen
from esda.moran import Moran

w = Queen.from_dataframe(gdf)
w.transform = 'r'
mi = Moran(gdf['median_price'], w)
print(f"Moran's I: {mi.I:.3f}, p-value: {mi.p_sim:.4f}")
# Output: Moran's I: 0.718, p-value: 0.0010
```

### 5. Spatial Lag Regression
```python
from spreg import ML_Lag

model = ML_Lag(
    y=gdf['median_price'].values.reshape(-1,1),
    x=gdf[['reviews', 'room_type_enc', 'dist_centre']].values,
    w=w,
    name_y='price', name_x=['reviews','room_type','dist_centre']
)
print(model.summary)
# rho = 0.612, R2 = 0.682
```

---

## 📁 File Structure

```
03_airbnb_madrid_spatial_modelling/
├── index.html              # Interactive dashboard
├── README.md               # Project documentation
├── analysis/
│   ├── spatial_analysis.py # KDE, IDW, Moran's I, spatial lag
│   └── data_prep.py        # Cleaning, encoding, feature engineering
├── data/
│   └── sample_madrid_listings.csv
└── maps/
    └── (ArcGIS / QGIS map exports)
```

---

## 🚀 How to Run

```bash
# Install dependencies
pip install pandas geopandas libpysal esda spreg matplotlib folium

# Run analysis
python analysis/data_prep.py
python analysis/spatial_analysis.py
```

---

## 📚 Data Sources

- **Inside Airbnb**: `http://insideairbnb.com/` (Madrid listings dataset)
- **Ayuntamiento de Madrid**: District boundary shapefiles
- **OpenStreetMap**: Point-of-interest distances

---

## 🔗 Real-world Relevance

The spatial lag regression and Moran's I methodology applied here is directly transferable to:
- Contaminated land risk assessment (spatial spread of contamination)
- Environmental impact assessment (spatial spillovers)
- Land value modelling for planning applications

---

## 👤 Author

**Nakul Gangan**  
MSc Geographic Data Science — University of Liverpool  
[LinkedIn](https://linkedin.com/in/nakulgangan066207104) | nakulgangan@gmail.com
