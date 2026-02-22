"""
Airbnb Madrid — Spatial Price Modelling
=========================================
Models price distribution across 10,000+ listings using:
  - Kernel Density Estimation (KDE)
  - Inverse Distance Weighting (IDW) interpolation
  - Spatial lag regression
  - Spatial weights matrix (Queen contiguity)
  - Choropleth visualisations

Data: Inside Airbnb — http://insideairbnb.com/get-the-data/
      listings.csv.gz for Madrid
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from scipy.stats import gaussian_kde
from scipy.spatial import cKDTree
import warnings
import os
warnings.filterwarnings("ignore")

try:
    import geopandas as gpd
    from shapely.geometry import Point
    HAS_GEO = True
except ImportError:
    HAS_GEO = False
    print("geopandas not installed. Run: pip install geopandas")

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, mean_absolute_error
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("scikit-learn not installed. Run: pip install scikit-learn")

try:
    import libpysal
    from libpysal.weights import Queen
    import esda
    HAS_PYSAL = True
except ImportError:
    HAS_PYSAL = False
    print("libpysal/esda not installed — spatial lag model unavailable.")
    print("Run: pip install libpysal esda")


# -------------------------------------------------------------------
# 1. DATA LOADING
# -------------------------------------------------------------------

MADRID_BBOX = {"lat_min": 40.31, "lat_max": 40.56,
               "lng_min": -3.84, "lng_max": -3.52}


def load_listings(filepath: str = "data/listings.csv") -> pd.DataFrame:
    """
    Load Airbnb listings. Falls back to synthetic data if file not found.
    Download from: http://insideairbnb.com/get-the-data/  → Madrid → listings.csv.gz
    """
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df):,} listings from file.")
        return df
    elif os.path.exists(filepath + ".gz"):
        df = pd.read_csv(filepath + ".gz", compression="gzip")
        print(f"Loaded {len(df):,} listings from gzip.")
        return df
    else:
        print("No listings file found — generating synthetic demo data.")
        return _generate_synthetic_listings(n=10_500)


def _generate_synthetic_listings(n: int = 10_500) -> pd.DataFrame:
    np.random.seed(7)
    # Cluster listings around Madrid neighbourhoods
    centres = [
        (40.415, -3.700, 3000),  # Centro
        (40.440, -3.680, 2000),  # Retiro
        (40.430, -3.720, 1500),  # Malasaña / Chueca
        (40.455, -3.695, 1000),  # Chamberí
        (40.395, -3.705, 1000),  # Arganzuela
        (40.380, -3.660,  500),  # Vallecas
        (40.470, -3.740,  500),  # Moncloa
    ]
    lats, lngs, prices = [], [], []
    for clat, clng, count in centres:
        lats.extend(clat + np.random.normal(0, 0.015, count))
        lngs.extend(clng + np.random.normal(0, 0.015, count))
        base_price = 80 + abs(clat - 40.415) * 300 + abs(clng + 3.700) * 200
        p = np.random.lognormal(np.log(max(base_price, 40)), 0.5, count)
        prices.extend(np.clip(p, 15, 800))

    lats = lats[:n]
    lngs = lngs[:n]
    prices = prices[:n]

    room_types = np.random.choice(
        ["Entire home/apt", "Private room", "Shared room"],
        size=n, p=[0.55, 0.40, 0.05]
    )
    neighbourhoods = np.random.choice(
        ["Centro", "Retiro", "Salamanca", "Chamberí", "Arganzuela",
         "Malasaña", "Chueca", "Vallecas", "Moncloa", "Carabanchel"],
        size=n
    )
    return pd.DataFrame({
        "id": range(1, n + 1),
        "latitude": lats,
        "longitude": lngs,
        "price": [f"${p:.2f}" for p in prices],
        "neighbourhood_cleansed": neighbourhoods,
        "room_type": room_types,
        "number_of_reviews": np.random.randint(0, 300, n),
        "minimum_nights": np.random.choice([1, 2, 3, 7], n),
        "availability_365": np.random.randint(0, 365, n),
    })


# -------------------------------------------------------------------
# 2. CLEANING
# -------------------------------------------------------------------

def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Parse price string → float
    if df["price"].dtype == object:
        df["price"] = (df["price"].astype(str)
                       .str.replace(r"[$,]", "", regex=True)
                       .str.strip())
        df["price"] = pd.to_numeric(df["price"], errors="coerce")

    df = df.dropna(subset=["latitude", "longitude", "price"])
    df = df[(df["price"] > 5) & (df["price"] < 1000)]

    # Clip to Madrid bounding box
    b = MADRID_BBOX
    df = df[
        (df["latitude"].between(b["lat_min"], b["lat_max"])) &
        (df["longitude"].between(b["lng_min"], b["lng_max"]))
    ]
    df["log_price"] = np.log1p(df["price"])
    print(f"Cleaned listings: {len(df):,} (price range: €{df['price'].min():.0f}–€{df['price'].max():.0f})")
    return df.reset_index(drop=True)


# -------------------------------------------------------------------
# 3. KERNEL DENSITY ESTIMATION
# -------------------------------------------------------------------

def compute_kde(df: pd.DataFrame, grid_size: int = 200):
    """
    Compute price-weighted KDE over a regular grid.
    Returns: xx, yy meshgrids and Z density values.
    """
    lats = df["latitude"].values
    lngs = df["longitude"].values
    weights = df["price"].values / df["price"].sum()

    xy = np.vstack([lngs, lats])
    kde = gaussian_kde(xy, weights=weights, bw_method="scott")

    lng_grid = np.linspace(lngs.min(), lngs.max(), grid_size)
    lat_grid = np.linspace(lats.min(), lats.max(), grid_size)
    xx, yy = np.meshgrid(lng_grid, lat_grid)
    grid_pts = np.vstack([xx.ravel(), yy.ravel()])
    Z = kde(grid_pts).reshape(grid_size, grid_size)
    return xx, yy, Z


def plot_kde(df: pd.DataFrame):
    xx, yy, Z = compute_kde(df)
    fig, ax = plt.subplots(figsize=(10, 8))
    cp = ax.contourf(xx, yy, Z, levels=20, cmap="YlOrRd", alpha=0.85)
    ax.scatter(df["longitude"], df["latitude"], c="navy", s=0.5, alpha=0.15)
    plt.colorbar(cp, ax=ax, label="Price-weighted density")
    ax.set_title("Price-Weighted KDE — Airbnb Madrid Listings", fontsize=13, fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/kde_price_density.png", dpi=150, bbox_inches="tight")
    print("Saved: outputs/kde_price_density.png")
    plt.show()
    plt.close()


# -------------------------------------------------------------------
# 4. IDW INTERPOLATION
# -------------------------------------------------------------------

def idw_interpolation(df: pd.DataFrame, grid_size: int = 150, power: int = 2):
    """
    Inverse Distance Weighting interpolation of listing prices onto a regular grid.
    """
    lats = df["latitude"].values
    lngs = df["longitude"].values
    prices = df["price"].values

    lng_grid = np.linspace(lngs.min(), lngs.max(), grid_size)
    lat_grid = np.linspace(lats.min(), lats.max(), grid_size)
    xx, yy = np.meshgrid(lng_grid, lat_grid)
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
    data_pts = np.column_stack([lngs, lats])

    tree = cKDTree(data_pts)
    k = 10
    distances, indices = tree.query(grid_pts, k=k)
    distances = np.where(distances == 0, 1e-10, distances)
    weights = 1 / distances ** power
    Z = (weights * prices[indices]).sum(axis=1) / weights.sum(axis=1)
    Z = Z.reshape(grid_size, grid_size)
    return xx, yy, Z


def plot_idw(df: pd.DataFrame):
    xx, yy, Z = idw_interpolation(df)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.pcolormesh(xx, yy, Z, cmap="plasma", shading="auto")
    plt.colorbar(im, ax=ax, label="Estimated Price (€)")
    ax.set_title("IDW Price Interpolation — Airbnb Madrid", fontsize=13, fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/idw_price_interpolation.png", dpi=150, bbox_inches="tight")
    print("Saved: outputs/idw_price_interpolation.png")
    plt.show()
    plt.close()


# -------------------------------------------------------------------
# 5. NEIGHBOURHOOD CHOROPLETH
# -------------------------------------------------------------------

def plot_neighbourhood_choropleth(df: pd.DataFrame):
    """Mean price per neighbourhood as choropleth (bar chart fallback if no shapefile)."""
    neigh_price = df.groupby("neighbourhood_cleansed")["price"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    colours = cm.YlOrRd(np.linspace(0.2, 0.9, len(neigh_price)))
    bars = ax.bar(neigh_price.index, neigh_price.values, color=colours, edgecolor="white", linewidth=0.5)
    ax.set_title("Mean Airbnb Price by Neighbourhood — Madrid", fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean Price (€)")
    ax.set_xticklabels(neigh_price.index, rotation=40, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    sm = cm.ScalarMappable(cmap="YlOrRd", norm=mcolors.Normalize(neigh_price.min(), neigh_price.max()))
    plt.colorbar(sm, ax=ax, label="Mean Price (€)")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/neighbourhood_price_choropleth.png", dpi=150, bbox_inches="tight")
    print("Saved: outputs/neighbourhood_price_choropleth.png")
    plt.show()
    plt.close()


# -------------------------------------------------------------------
# 6. SPATIAL AUTOCORRELATION (MORAN'S I)
# -------------------------------------------------------------------

def spatial_autocorrelation(df: pd.DataFrame, sample_n: int = 2000):
    """
    Compute Moran's I to quantify spatial autocorrelation in listing prices.
    Uses a KD-tree distance-band weights matrix (fallback if libpysal absent).
    """
    if not HAS_PYSAL:
        print("libpysal not available — computing manual Moran's I approximation.")
        _manual_morans(df, sample_n)
        return

    sample = df.sample(min(sample_n, len(df)), random_state=42)
    if not HAS_GEO:
        print("geopandas required for libpysal Moran's I — skipping.")
        return

    gdf = gpd.GeoDataFrame(
        sample,
        geometry=gpd.points_from_xy(sample["longitude"], sample["latitude"]),
        crs="EPSG:4326"
    ).to_crs("EPSG:32630")

    w = libpysal.weights.DistanceBand.from_dataframe(gdf, threshold=2000, binary=False)
    w.transform = "r"
    mi = esda.Moran(gdf["price"], w)
    print(f"\nMoran's I = {mi.I:.4f}  (p-value = {mi.p_sim:.4f})")
    if mi.p_sim < 0.05:
        print("→ Significant positive spatial autocorrelation detected.")


def _manual_morans(df: pd.DataFrame, sample_n: int = 2000):
    """Simplified spatial autocorrelation check using neighbourhood mean deviation."""
    sample = df.sample(min(sample_n, len(df)), random_state=42)
    neigh_means = sample.groupby("neighbourhood_cleansed")["price"].transform("mean")
    correlation = np.corrcoef(sample["price"], neigh_means)[0, 1]
    print(f"\nNeighbourhood-level price correlation (proxy for spatial autocorrelation): r = {correlation:.4f}")


# -------------------------------------------------------------------
# 7. SPATIAL LAG REGRESSION
# -------------------------------------------------------------------

def spatial_lag_regression(df: pd.DataFrame, sample_n: int = 5000):
    """
    OLS regression of log(price) on listing features + spatial lag of price.
    """
    if not HAS_SKLEARN:
        print("scikit-learn not available — skipping regression.")
        return

    sample = df.sample(min(sample_n, len(df)), random_state=42).copy()
    sample = sample.dropna(subset=["room_type", "minimum_nights",
                                    "number_of_reviews", "availability_365"])

    # Encode room type
    sample["is_entire_home"] = (sample["room_type"] == "Entire home/apt").astype(int)
    sample["is_private_room"] = (sample["room_type"] == "Private room").astype(int)

    # Compute spatial lag: mean price of k nearest neighbours
    coords = sample[["longitude", "latitude"]].values
    tree = cKDTree(coords)
    _, idx = tree.query(coords, k=6)
    sample["spatial_lag_price"] = sample["price"].values[idx[:, 1:]].mean(axis=1)

    feature_cols = [
        "is_entire_home", "is_private_room",
        "minimum_nights", "number_of_reviews",
        "availability_365", "spatial_lag_price",
        "latitude", "longitude"
    ]
    X = sample[feature_cols].values
    y = sample["log_price"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LinearRegression()
    model.fit(X_scaled, y)
    y_pred = model.predict(X_scaled)

    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(np.expm1(y), np.expm1(y_pred))

    print(f"\nSpatial Lag OLS Regression:")
    print(f"  R²  = {r2:.4f}")
    print(f"  MAE = €{mae:.2f}")

    coef_df = pd.DataFrame({
        "Feature": feature_cols,
        "Coefficient": model.coef_
    }).sort_values("Coefficient", ascending=False)
    print("\nCoefficients (standardised):")
    print(coef_df.to_string(index=False))

    # Plot: actual vs predicted
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(np.expm1(y), np.expm1(y_pred), alpha=0.3, s=8, color="#1565C0")
    lim = max(np.expm1(y).max(), np.expm1(y_pred).max())
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Price (€)")
    ax.set_ylabel("Predicted Price (€)")
    ax.set_title(f"Spatial Lag OLS — Actual vs Predicted  (R²={r2:.3f})",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 500)
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/regression_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    print("Saved: outputs/regression_actual_vs_predicted.png")
    plt.show()
    plt.close()
    return model, r2


# -------------------------------------------------------------------
# 8. SUMMARY STATS
# -------------------------------------------------------------------

def print_summary(df: pd.DataFrame):
    print("\n--- Price Summary Statistics ---")
    print(df["price"].describe().round(2).to_string())
    print(f"\nTop 5 most expensive neighbourhoods:")
    print(df.groupby("neighbourhood_cleansed")["price"].mean()
             .sort_values(ascending=False).head(5).round(2).to_string())


# -------------------------------------------------------------------
# 9. MAIN
# -------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Airbnb Madrid — Spatial Price Modelling Pipeline")
    print("=" * 60)

    df_raw = load_listings()
    df = clean_listings(df_raw)
    print_summary(df)

    # Save cleaned data
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/listings_cleaned.csv", index=False)
    print("Saved: data/listings_cleaned.csv")

    # Visualisations
    plot_kde(df)
    plot_idw(df)
    plot_neighbourhood_choropleth(df)

    # Spatial analysis
    spatial_autocorrelation(df)
    spatial_lag_regression(df)

    print("\nPipeline complete. All outputs saved to outputs/")


if __name__ == "__main__":
    main()
